/*
 * Single-Head Attention Layer: model definition
 *
 * PROTECTED FILE: do not modify.
 *
 * Pure scalar functions that define the inputs of the layer and the weights
 * of the output checksums. They are usable from host and device code and give
 * bit-identical values everywhere (integer hashing and exact float
 * conversions only), so every rank / thread / GPU thread can generate any
 * element of any tensor independently, in any order.
 *
 * The layer (see README.md and the reference attention.c):
 *
 *   X  (n x d)  input,       X[i][j]  = attn_input( seed, d, i, j )
 *   Wq, Wk, Wv, Wo  (d x d)  weights, W[k][c] = attn_weight( seed, which, d, k, c )
 *
 *   Q = X Wq    K = X Wk    V = X Wv
 *   S = Q K^T / sqrt(d)            (n x n; if causal, only keys j <= i are visible)
 *   P = softmax(S) row by row
 *   A = P V
 *   Y = A Wo                       (n x d, the output of the layer)
 *
 * All matrices are row-major.
 */
#ifndef MODEL_H
#define MODEL_H

#include <stdint.h>
#include <math.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

/* Independent random streams */
#define ATTN_STREAM_X	0
#define ATTN_STREAM_WQ	1
#define ATTN_STREAM_WK	2
#define ATTN_STREAM_WV	3
#define ATTN_STREAM_WO	4
#define ATTN_STREAM_CHK	5

/* 64-bit mixing function (splitmix64 finaliser) */
static inline HD uint64_t attn_mix64( uint64_t z )
{
	z += 0x9E3779B97F4A7C15ULL;
	z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ULL;
	z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBULL;
	return z ^ ( z >> 31 );
}

/*
 * Element 'index' of random stream 'stream': a float in [-1,1) that is a
 * multiple of 2^-23 (hence exactly representable).
 */
static inline HD float attn_uniform( uint64_t seed, int stream, uint64_t index )
{
	uint64_t key = attn_mix64( seed ^ ( 0xD6E8FEB86659FD93ULL * (uint64_t)( stream + 1 ) ) );
	uint64_t h = attn_mix64( key + index );
	return (float)( h >> 40 ) * ( 1.0f / 8388608.0f ) - 1.0f;
}

/* Element (i,j) of the input X (n x d) */
static inline HD float attn_input( uint64_t seed, int d, int i, int j )
{
	return attn_uniform( seed, ATTN_STREAM_X, (uint64_t)i * (uint64_t)d + (uint64_t)j );
}

/*
 * Element (k,c) of a weight matrix (d x d). 'stream' is ATTN_STREAM_WQ, _WK,
 * _WV or _WO. The amplitude is chosen so that Q and K have unit-order
 * variance (the softmax is neither flat nor a one-hot).
 */
static inline HD float attn_weight( uint64_t seed, int stream, int d, int k, int c )
{
	return attn_uniform( seed, stream, (uint64_t)k * (uint64_t)d + (uint64_t)c )
		* sqrtf( 27.0f / (float)d );
}

/* Weight of element (i,j) of Y in the weighted checksum */
static inline HD float attn_check_weight( uint64_t seed, int d, int i, int j )
{
	return attn_uniform( seed, ATTN_STREAM_CHK, (uint64_t)i * (uint64_t)d + (uint64_t)j );
}

/* Scores are multiplied by 1/sqrt(d) */
static inline HD float attn_score_scale( int d )
{
	return 1.0f / sqrtf( (float)d );
}

/* Is key j visible from query i? (causal: only j <= i) */
static inline HD int attn_key_visible( int causal, int i, int j )
{
	return !causal || j <= i;
}

#endif
