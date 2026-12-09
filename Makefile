#
# Single-Head Attention Layer
#
# PROTECTED FILE: do not modify. Customize the build in student.mk.
#

.DEFAULT_GOAL := help

# Compilers
CC = gcc
MPICXX = mpicxx
NVCC = nvcc

# Default build settings (customizable in student.mk)
CPPFLAGS =
CFLAGS = -O3 -Wall -pedantic
LDFLAGS =
LDLIBS = -lm
CUDA_LDLIBS =
NVCCFLAGS = -O3 -arch=sm_80
OMP_THREADS = 4

include student.mk

# Student sources. They cannot be changed from student.mk; the command line can
# override them, e.g. to test a reference solution:
#   make -B omp OMP_SRC=student_omp_solution.c
OMP_SRC = student_omp.c
CUDA_SRC = student_cuda.cu

# MPI ranks (one per GPU) used by "make test-cuda"; the grader chooses its own
GPU_RANKS = 4

# The serial reference is always built with fixed flags
REF_CFLAGS = -O2 -Wall -pedantic -ffp-contract=off -fno-fast-math

# Headers shared by all programs
HEADERS = student.h model.h driver.h

# The CUDA version is built by default only when nvcc is available
HAVE_NVCC := $(shell command -v $(NVCC) >/dev/null 2>&1 && echo yes)
ALL_TARGETS = attention.out attention_omp.out
ifeq ($(HAVE_NVCC),yes)
ALL_TARGETS += attention_cuda.out
endif

help:
	@echo
	@echo "Single-Head Attention Layer"
	@echo
	@echo "make attention		Build the serial reference (attention.out)"
	@echo "make omp		Build the CPU version, OpenMP (attention_omp.out)"
	@echo "make cuda		Build the GPU version, MPI+CUDA (attention_cuda.out)"
	@echo "make all		Build the serial reference, the CPU version and (if nvcc is found) the GPU version"
	@echo
	@echo "make test		Check the CPU version (FULL=1 for the larger fixtures)"
	@echo "make test-cuda		Check the GPU version with GPU_RANKS MPI ranks (FULL=1 for the larger fixtures)"
	@echo "make print-run-config	Show the OpenMP threads set in student.mk"
	@echo "make clean		Remove compiled programs"
	@echo

all: $(ALL_TARGETS)

# Serial reference
attention.out: attention.c $(HEADERS) Makefile
	$(CC) $(REF_CFLAGS) -o $@ $(filter %.c,$^) -lm

# CPU version (OpenMP)
attention_omp.out: attention_omp.c $(OMP_SRC) $(HEADERS) Makefile student.mk
	$(CC) $(CPPFLAGS) $(CFLAGS) -fopenmp $(LDFLAGS) -o $@ $(filter %.c,$^) $(LDLIBS)

# GPU version (MPI + CUDA): nvcc with the MPI C++ compiler wrapper as host compiler
attention_cuda.out: attention_cuda.cu $(CUDA_SRC) $(HEADERS) Makefile student.mk
	$(NVCC) -ccbin $(MPICXX) $(CPPFLAGS) $(NVCCFLAGS) $(LDFLAGS) -o $@ $(filter %.cu,$^) $(LDLIBS) $(CUDA_LDLIBS)

attention: attention.out

omp: attention_omp.out

cuda: attention_cuda.out

# Show the run configuration chosen in student.mk (one NAME=value per line)
print-run-config:
	@echo "OMP_THREADS=$(OMP_THREADS)"

# FULL=1 enables the larger fixtures.
# MPIEXEC (environment) may override the MPI launcher of the GPU test, by default "mpirun -np $(GPU_RANKS)".
test: attention_omp.out
	FULL="$(FULL)" OMP_THREADS="$(OMP_THREADS)" python3 test_smoke.py omp

test-cuda: attention_cuda.out
	FULL="$(FULL)" MPI_RANKS="$(GPU_RANKS)" python3 test_smoke.py cuda

clean:
	rm -f attention.out attention_omp.out attention_cuda.out

.PHONY: help all attention omp cuda print-run-config test test-cuda clean
