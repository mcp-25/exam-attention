/*
 * Single-Head Attention Layer: student interface
 *
 * PROTECTED FILE: do not modify.
 *
 * Both exercises (CPU in student_omp.c, GPU in student_cuda.cu)
 * implement the single function declared here.
 */
#ifndef STUDENT_H
#define STUDENT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Problem parameters, as read from the command line by the driver.
 * They are identical on every MPI rank.
 */
typedef struct {
	int n;			/* Sequence length (rows of X) */
	int d;			/* Model dimension (columns of X, size of the weights) */
	int causal;		/* 0: every query sees every key; 1: query i sees keys j <= i */
	uint64_t seed;		/* Seed of the input and weight generators (see model.h) */
} attention_params_t;

/*
 * Checksums of the output Y (n x d), computed by the student code.
 * Floating-point accumulation order is free: the tests use tolerances.
 */
typedef struct {
	double sum;		/* sum of Y[i][j] */
	double sumsq;		/* sum of Y[i][j]^2 */
	double wsum;		/* sum of Y[i][j] * attn_check_weight( seed, d, i, j ) */
	double max_abs;		/* max of |Y[i][j]| */
} attention_result_t;

/*
 * Run the whole layer and fill 'result'.
 *
 * CPU version (OpenMP, single node): called once, by a single process. The
 * number of threads is the usual OMP_NUM_THREADS.
 *
 * GPU version (MPI + CUDA): the driver has already called MPI_Init_thread with
 * MPI_THREAD_FUNNELED, has assigned one GPU to each rank (the current device
 * of every rank is already set and initialised) and EVERY rank calls this
 * function (collectively, with the same parameters). The number of ranks is
 * decided by the grader (one rank per GPU, on one or more nodes), not by the
 * program: the code must work with any number of ranks (including more ranks
 * than rows). Only the 'result' of rank 0 is used, so it must hold the
 * checksums of the whole Y when the function returns on rank 0. All the
 * device work of a rank must be finished when the function returns.
 *
 * Everything (memory allocation, generation of the input and of the weights,
 * computation, communication, checksums, deallocation) happens inside this
 * call, and the whole call is timed.
 */
void student_attention( const attention_params_t *params, attention_result_t *result );

#ifdef __cplusplus
}
#endif

#endif
