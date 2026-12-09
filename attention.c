/*
 * Single-Head Attention Layer
 *
 * SERIAL REFERENCE (the specification of the model)
 *
 * PROTECTED FILE: do not modify.
 *
 * The tensors are generated with the functions of model.h (so they hold
 * exactly the same float values as in the parallel versions); every
 * computation is done in double precision, which makes this program the
 * accurate reference against which the checksums of the other versions are
 * compared (with a tolerance, since the parallel versions use single
 * precision and a different summation order).
 *
 * It is deliberately simple and slow; it is not meant as a starting point to
 * optimise (the student files contain the sequential single-precision code).
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "student.h"
#include "model.h"
#include "driver.h"

/* C[m x nn] = A[m x k] * B[k x nn], all row-major, double precision */
static void matmul_d( double *C, const double *A, const double *B, int m, int k, int nn )
{
	for ( int i = 0; i < m; i++ )
	{
		for ( int c = 0; c < nn; c++ )
			C[(size_t)i * nn + c] = 0.0;
		for ( int l = 0; l < k; l++ )
		{
			double a = A[(size_t)i * k + l];
			for ( int c = 0; c < nn; c++ )
				C[(size_t)i * nn + c] += a * B[(size_t)l * nn + c];
		}
	}
}

static void reference_attention( const attention_params_t *p, attention_result_t *r )
{
	const int n = p->n, d = p->d;
	const size_t nd = (size_t)n * d, dd = (size_t)d * d;

	double *X = (double *) malloc( nd * sizeof(double) );
	double *W[4];
	for ( int w = 0; w < 4; w++ )
		W[w] = (double *) malloc( dd * sizeof(double) );
	double *Q = (double *) malloc( nd * sizeof(double) );
	double *K = (double *) malloc( nd * sizeof(double) );
	double *V = (double *) malloc( nd * sizeof(double) );
	double *A = (double *) malloc( nd * sizeof(double) );
	double *Y = (double *) malloc( nd * sizeof(double) );
	double *s = (double *) malloc( (size_t)n * sizeof(double) );
	if ( !X || !W[0] || !W[1] || !W[2] || !W[3] || !Q || !K || !V || !A || !Y || !s )
	{
		fprintf( stderr, "-- Error: out of memory\n" );
		exit( EXIT_FAILURE );
	}

	/* Input and weights */
	for ( int i = 0; i < n; i++ )
		for ( int j = 0; j < d; j++ )
			X[(size_t)i * d + j] = attn_input( p->seed, d, i, j );
	static const int streams[4] = { ATTN_STREAM_WQ, ATTN_STREAM_WK, ATTN_STREAM_WV, ATTN_STREAM_WO };
	for ( int w = 0; w < 4; w++ )
		for ( int k = 0; k < d; k++ )
			for ( int c = 0; c < d; c++ )
				W[w][(size_t)k * d + c] = attn_weight( p->seed, streams[w], d, k, c );

	/* Projections */
	matmul_d( Q, X, W[0], n, d, d );
	matmul_d( K, X, W[1], n, d, d );
	matmul_d( V, X, W[2], n, d, d );

	/* Attention, one query row at a time */
	const double scale = 1.0 / sqrt( (double)d );
	for ( int i = 0; i < n; i++ )
	{
		const int last = p->causal ? i : n - 1;	/* last visible key */

		double m = -INFINITY;
		for ( int j = 0; j <= last; j++ )
		{
			double dot = 0.0;
			for ( int c = 0; c < d; c++ )
				dot += Q[(size_t)i * d + c] * K[(size_t)j * d + c];
			s[j] = dot * scale;
			if ( s[j] > m )
				m = s[j];
		}

		double l = 0.0;
		for ( int j = 0; j <= last; j++ )
		{
			s[j] = exp( s[j] - m );
			l += s[j];
		}

		for ( int c = 0; c < d; c++ )
			A[(size_t)i * d + c] = 0.0;
		for ( int j = 0; j <= last; j++ )
		{
			double pj = s[j] / l;
			for ( int c = 0; c < d; c++ )
				A[(size_t)i * d + c] += pj * V[(size_t)j * d + c];
		}
	}

	/* Output projection */
	matmul_d( Y, A, W[3], n, d, d );

	/* Checksums */
	double sum = 0.0, sumsq = 0.0, wsum = 0.0, max_abs = 0.0;
	for ( int i = 0; i < n; i++ )
		for ( int j = 0; j < d; j++ )
		{
			double y = Y[(size_t)i * d + j];
			sum += y;
			sumsq += y * y;
			wsum += y * (double) attn_check_weight( p->seed, d, i, j );
			if ( fabs( y ) > max_abs )
				max_abs = fabs( y );
		}
	r->sum = sum;
	r->sumsq = sumsq;
	r->wsum = wsum;
	r->max_abs = max_abs;

	free( X ); for ( int w = 0; w < 4; w++ ) free( W[w] );
	free( Q ); free( K ); free( V ); free( A ); free( Y ); free( s );
}

int main( int argc, char *argv[] )
{
	attention_params_t params;
	attention_result_t result = { 0 };

	if ( attention_parse_args( argc, argv, &params ) != 0 )
	{
		attention_usage( argv[0] );
		return EXIT_FAILURE;
	}

	double ttotal = attention_wtime( );
	reference_attention( &params, &result );
	ttotal = attention_wtime( ) - ttotal;

	attention_print_output( ttotal, &result );
	return EXIT_SUCCESS;
}
