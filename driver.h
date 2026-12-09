/*
 * Single-Head Attention Layer: code shared by all drivers
 * (command line, timing and output)
 *
 * PROTECTED FILE: do not modify.
 *
 * The standard output of every program (serial reference, OpenMP+MPI, CUDA) is
 * exactly two lines:
 *
 *   ATTENTION_TIME_SECONDS <seconds>
 *   ATTENTION_RESULT sum=<double> sumsq=<double> wsum=<double> max_abs=<double>
 *
 * (the RESULT line is a single line, the doubles are printed with %.17g).
 * Diagnostics, if any, go to the standard error.
 */
#ifndef DRIVER_H
#define DRIVER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/time.h>

#include "student.h"

/* Limits of the problem size (keep every n*d array below 1 GiB of floats) */
#define ATTN_MAX_N	1048576
#define ATTN_MAX_D	4096
#define ATTN_MAX_ND	( 1LL << 28 )

/*
 * Wall-clock time in seconds
 */
static inline double attention_wtime( void )
{
	struct timeval tv;
	gettimeofday( &tv, NULL );
	return tv.tv_sec + 1.0e-6 * tv.tv_usec;
}

/*
 * Print program usage information
 */
static inline void attention_usage( const char *prog_name )
{
	fprintf( stderr,
		"\nSingle-Head Attention Layer\n"
		"---------------------------\n"
		"Usage:\n"
		"  %s <n> <d> <causal> <rng_seed>\n\n"

		"Problem parameters:\n"
		"  n			Sequence length (rows of the input X), 1 <= n <= %d\n"
		"  d			Model dimension (columns of X, size of the d x d\n"
		"			weights), 1 <= d <= %d, n*d <= %lld\n"
		"  causal		0: every query attends to every key\n"
		"			1: query i attends only to keys j <= i\n"
		"  rng_seed		Seed of the input and weight generators\n"
		"			(unsigned integer)\n\n"

		"Example:\n"
		"  %s 512 64 1 12345\n\n",

		prog_name, ATTN_MAX_N, ATTN_MAX_D, (long long) ATTN_MAX_ND,
		prog_name
	);
}

/* Parse a whole string as an integer in [lo,hi]; returns 0 on success */
static inline int attention_parse_int( const char *s, long long lo, long long hi, long long *out )
{
	char *end = NULL;
	errno = 0;
	long long v = strtoll( s, &end, 10 );
	if ( errno != 0 || end == s || *end != '\0' || v < lo || v > hi )
		return -1;
	*out = v;
	return 0;
}

/*
 * Read and validate the command line.
 * Returns 0 on success, -1 (after printing a message) on error.
 */
static inline int attention_parse_args( int argc, char *argv[], attention_params_t *p )
{
	if ( argc != 5 )
	{
		fprintf( stderr, "-- Error: Wrong number of arguments\n" );
		return -1;
	}

	long long v;
	if ( attention_parse_int( argv[1], 1, ATTN_MAX_N, &v ) != 0 )
	{
		fprintf( stderr, "-- Error: n must be an integer in [1,%d]\n", ATTN_MAX_N );
		return -1;
	}
	p->n = (int) v;

	if ( attention_parse_int( argv[2], 1, ATTN_MAX_D, &v ) != 0 )
	{
		fprintf( stderr, "-- Error: d must be an integer in [1,%d]\n", ATTN_MAX_D );
		return -1;
	}
	p->d = (int) v;

	if ( (long long) p->n * (long long) p->d > ATTN_MAX_ND )
	{
		fprintf( stderr, "-- Error: n*d must not exceed %lld\n", (long long) ATTN_MAX_ND );
		return -1;
	}

	if ( attention_parse_int( argv[3], 0, 1, &v ) != 0 )
	{
		fprintf( stderr, "-- Error: causal must be 0 or 1\n" );
		return -1;
	}
	p->causal = (int) v;

	char *end = NULL;
	errno = 0;
	unsigned long long seed = strtoull( argv[4], &end, 10 );
	if ( errno != 0 || end == argv[4] || *end != '\0' || argv[4][0] == '-' )
	{
		fprintf( stderr, "-- Error: rng_seed must be an unsigned integer\n" );
		return -1;
	}
	p->seed = (uint64_t) seed;
	return 0;
}

/*
 * Print the elapsed time and the checksums (see top of file)
 */
static inline void attention_print_output( double seconds, const attention_result_t *r )
{
	printf( "ATTENTION_TIME_SECONDS %.6f\n", seconds );
	printf( "ATTENTION_RESULT sum=%.17g sumsq=%.17g wsum=%.17g max_abs=%.17g\n",
		r->sum, r->sumsq, r->wsum, r->max_abs );
	fflush( stdout );
}

#endif
