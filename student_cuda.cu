/*
 * Single-Head Attention Layer
 *
 * GPU version (MPI + CUDA, one or more GPUs): EDIT THIS FILE.
 *
 * The code below is the SEQUENTIAL host implementation, compiled with nvcc.
 * As it is, it does not use the GPU at all, and every MPI rank computes the
 * whole layer (so it passes the tests with any number of ranks, without being
 * any faster). Your job is to move the computation to the GPUs, distribute it
 * over all the ranks (one GPU per rank) and optimise it.
 *
 * Rules (see README.md):
 *   - The driver has called MPI_Init_thread with MPI_THREAD_FUNNELED, has
 *     assigned one GPU to each rank (cudaSetDevice already done, device
 *     initialised) and every rank calls student_attention() with the same
 *     parameters. Do not change the device of a rank.
 *   - The number of ranks is decided by the grader: the code must work with
 *     any number of ranks, on one or more nodes, also with more ranks than rows.
 *   - Rank 0 must return the checksums of the WHOLE output Y.
 *   - Everything happens inside this function (device allocation, kernels,
 *     any copy, communication, deallocation) and the whole call is timed. All
 *     the device work must be finished when the function returns.
 *   - Only MPI, NCCL (add -lnccl to CUDA_LDLIBS in student.mk) and the CUDA
 *     runtime API with the built-in device functions are allowed (no cuBLAS,
 *     cuRAND, Thrust, CUB, ...). MPI is always initialised by the driver, so you
 *     can use it to bootstrap NCCL (ncclGetUniqueId + MPI_Bcast).
 *   - Do not write to the standard output (it belongs to the driver); use the
 *     standard error for diagnostics.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>

#include "student.h"
#include "model.h"

static void *xmalloc( size_t bytes )
{
	void *p = malloc( bytes );
	if ( !p )
	{
		fprintf( stderr, "-- Error: out of memory (%zu bytes)\n", bytes );
		exit( EXIT_FAILURE );
	}
	return p;
}

/* C[m x nn] = A[m x k] * B[k x nn], all row-major */
static void matmul( float *C, const float *A, const float *B, int m, int k, int nn )
{
	for ( int i = 0; i < m; i++ )
		for ( int c = 0; c < nn; c++ )
		{
			float acc = 0.0f;
			for ( int l = 0; l < k; l++ )
				acc += A[(size_t)i * k + l] * B[(size_t)l * nn + c];
			C[(size_t)i * nn + c] = acc;
		}
}

void student_attention( const attention_params_t *params, attention_result_t *result )
{
	const int n = params->n, d = params->d, causal = params->causal;
	const uint64_t seed = params->seed;
	const size_t nd = (size_t)n * d, dd = (size_t)d * d;

	/* Allocation */
	float *X  = (float *) xmalloc( nd * sizeof(float) );
	float *Wq = (float *) xmalloc( dd * sizeof(float) );
	float *Wk = (float *) xmalloc( dd * sizeof(float) );
	float *Wv = (float *) xmalloc( dd * sizeof(float) );
	float *Wo = (float *) xmalloc( dd * sizeof(float) );
	float *Q  = (float *) xmalloc( nd * sizeof(float) );
	float *K  = (float *) xmalloc( nd * sizeof(float) );
	float *V  = (float *) xmalloc( nd * sizeof(float) );
	float *S  = (float *) xmalloc( (size_t)n * n * sizeof(float) );	/* scores / probabilities */
	float *A  = (float *) xmalloc( nd * sizeof(float) );
	float *Y  = (float *) xmalloc( nd * sizeof(float) );

	/* 1. Generate the input and the weights */
	for ( int i = 0; i < n; i++ )
		for ( int j = 0; j < d; j++ )
			X[(size_t)i * d + j] = attn_input( seed, d, i, j );
	for ( int k = 0; k < d; k++ )
		for ( int c = 0; c < d; c++ )
		{
			Wq[(size_t)k * d + c] = attn_weight( seed, ATTN_STREAM_WQ, d, k, c );
			Wk[(size_t)k * d + c] = attn_weight( seed, ATTN_STREAM_WK, d, k, c );
			Wv[(size_t)k * d + c] = attn_weight( seed, ATTN_STREAM_WV, d, k, c );
			Wo[(size_t)k * d + c] = attn_weight( seed, ATTN_STREAM_WO, d, k, c );
		}

	/* 2. Projections: Q = X Wq, K = X Wk, V = X Wv */
	matmul( Q, X, Wq, n, d, d );
	matmul( K, X, Wk, n, d, d );
	matmul( V, X, Wv, n, d, d );

	/* 3. Scores S = Q K^T / sqrt(d), only the visible keys j <= last */
	const float scale = attn_score_scale( d );
	for ( int i = 0; i < n; i++ )
	{
		const int last = causal ? i : n - 1;
		for ( int j = 0; j <= last; j++ )
		{
			float acc = 0.0f;
			for ( int c = 0; c < d; c++ )
				acc += Q[(size_t)i * d + c] * K[(size_t)j * d + c];
			S[(size_t)i * n + j] = acc * scale;
		}
	}

	/* 4. Row-wise softmax (numerically stable) */
	for ( int i = 0; i < n; i++ )
	{
		const int last = causal ? i : n - 1;
		float m = -FLT_MAX;
		for ( int j = 0; j <= last; j++ )
			if ( S[(size_t)i * n + j] > m )
				m = S[(size_t)i * n + j];
		float sum = 0.0f;
		for ( int j = 0; j <= last; j++ )
		{
			float e = expf( S[(size_t)i * n + j] - m );
			S[(size_t)i * n + j] = e;
			sum += e;
		}
		for ( int j = 0; j <= last; j++ )
			S[(size_t)i * n + j] /= sum;
	}

	/* 5. A = P V */
	for ( int i = 0; i < n; i++ )
	{
		const int last = causal ? i : n - 1;
		for ( int c = 0; c < d; c++ )
		{
			float acc = 0.0f;
			for ( int j = 0; j <= last; j++ )
				acc += S[(size_t)i * n + j] * V[(size_t)j * d + c];
			A[(size_t)i * d + c] = acc;
		}
	}

	/* 6. Output projection Y = A Wo */
	matmul( Y, A, Wo, n, d, d );

	/* 7. Checksums */
	double sum = 0.0, sumsq = 0.0, wsum = 0.0, max_abs = 0.0;
	for ( int i = 0; i < n; i++ )
		for ( int j = 0; j < d; j++ )
		{
			double y = Y[(size_t)i * d + j];
			sum += y;
			sumsq += y * y;
			wsum += y * (double) attn_check_weight( seed, d, i, j );
			if ( fabs( y ) > max_abs )
				max_abs = fabs( y );
		}
	result->sum = sum;
	result->sumsq = sumsq;
	result->wsum = wsum;
	result->max_abs = max_abs;

	/* Deallocation */
	free( X ); free( Wq ); free( Wk ); free( Wv ); free( Wo );
	free( Q ); free( K ); free( V ); free( S ); free( A ); free( Y );
}
