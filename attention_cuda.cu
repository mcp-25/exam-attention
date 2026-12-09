/*
 * Single-Head Attention Layer
 *
 * GPU driver (MPI + CUDA, one or more GPUs, one or more nodes)
 *
 * PROTECTED FILE: do not modify.
 *
 * Initialises MPI (MPI_THREAD_FUNNELED), reads the arguments on every rank,
 * assigns one GPU to each rank (the GPUs of a node are assigned in order to
 * the ranks that run on it, wrapping around if there are more ranks than
 * GPUs), initialises the device (so that context creation is not timed),
 * calls student_attention() on EVERY rank, times the call (barrier before and
 * after) and prints the output from rank 0.
 */

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include <cuda_runtime.h>

#include "student.h"
#include "driver.h"

static void check_cuda( cudaError_t status, const char *what )
{
	if ( status != cudaSuccess )
	{
		fprintf( stderr, "-- CUDA error in %s: %s\n", what, cudaGetErrorString( status ) );
		MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
	}
}

int main( int argc, char *argv[] )
{
	int provided = 0;
	MPI_Init_thread( &argc, &argv, MPI_THREAD_FUNNELED, &provided );

	int rank;
	MPI_Comm_rank( MPI_COMM_WORLD, &rank );

	if ( provided < MPI_THREAD_FUNNELED )
	{
		if ( rank == 0 )
			fprintf( stderr, "-- Error: MPI_THREAD_FUNNELED is not supported by this MPI library\n" );
		MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
	}

	attention_params_t params;
	attention_result_t result = { 0 };

	if ( attention_parse_args( argc, argv, &params ) != 0 )
	{
		if ( rank == 0 )
			attention_usage( argv[0] );
		MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
	}

	/* One GPU per rank: local rank within the node modulo the number of visible devices */
	MPI_Comm node_comm;
	MPI_Comm_split_type( MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm );
	int local_rank;
	MPI_Comm_rank( node_comm, &local_rank );
	MPI_Comm_free( &node_comm );

	int ndev = 0;
	check_cuda( cudaGetDeviceCount( &ndev ), "cudaGetDeviceCount" );
	if ( ndev < 1 )
	{
		fprintf( stderr, "-- Error: no CUDA device visible\n" );
		MPI_Abort( MPI_COMM_WORLD, EXIT_FAILURE );
	}

	/* Device initialisation, outside the timed region */
	check_cuda( cudaSetDevice( local_rank % ndev ), "cudaSetDevice" );
	check_cuda( cudaFree( 0 ), "device initialisation" );
	check_cuda( cudaDeviceSynchronize( ), "cudaDeviceSynchronize" );

	/* Timed region: only the student function */
	MPI_Barrier( MPI_COMM_WORLD );
	double ttotal = MPI_Wtime( );

	student_attention( &params, &result );

	/* Make sure that all the device work is finished */
	check_cuda( cudaDeviceSynchronize( ), "cudaDeviceSynchronize after student_attention" );
	MPI_Barrier( MPI_COMM_WORLD );
	ttotal = MPI_Wtime( ) - ttotal;

	if ( rank == 0 )
		attention_print_output( ttotal, &result );

	MPI_Finalize( );
	return EXIT_SUCCESS;
}
