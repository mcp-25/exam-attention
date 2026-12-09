/*
 * Single-Head Attention Layer
 *
 * CPU driver (single node, OpenMP)
 *
 * PROTECTED FILE: do not modify.
 *
 * Reads the arguments, calls student_attention() once, times the call and
 * prints the output. The number of OpenMP threads is given by the usual
 * OMP_NUM_THREADS environment variable (see student.mk).
 */

#include <stdio.h>
#include <stdlib.h>

#include "student.h"
#include "driver.h"

int main( int argc, char *argv[] )
{
	attention_params_t params;
	attention_result_t result = { 0 };

	if ( attention_parse_args( argc, argv, &params ) != 0 )
	{
		attention_usage( argv[0] );
		return EXIT_FAILURE;
	}

	/* Timed region: only the student function */
	double ttotal = attention_wtime( );

	student_attention( &params, &result );

	ttotal = attention_wtime( ) - ttotal;

	attention_print_output( ttotal, &result );
	return EXIT_SUCCESS;
}
