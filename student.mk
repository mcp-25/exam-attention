# Editable build and run settings. Uncomment or add assignments below.
#
# Build settings: CC, MPICXX, NVCC, CPPFLAGS, CFLAGS, LDFLAGS, LDLIBS, NVCCFLAGS,
#   CUDA_LDLIBS (libraries linked only by the GPU version)
#   Use += to extend the defaults, or = to replace them.
#   The defaults are:  CFLAGS = -O3 -Wall -pedantic   NVCCFLAGS = -O3 -arch=sm_80
#   (sm_80 is the A100 of the grader). The Makefile adds -fopenmp for the CPU
#   version and compiles the GPU version with the MPI C++ compiler wrapper.
#   Optimisation flags (-march=native, -ffast-math, --use_fast_math, -arch=...)
#   are allowed, as long as the results stay within the test tolerances.
#
#   CFLAGS += -march=native
#   CFLAGS += -g                 # useful for profilers
#   CPPFLAGS += -DMY_OPTION=1
#   NVCCFLAGS += -maxrregcount=128
#   NVCCFLAGS += -lineinfo       # useful for Nsight Compute
#   CUDA_LDLIBS += -lnccl        # GPU version using NCCL (add -I/-L paths to CPPFLAGS/LDFLAGS if needed)
#
# Only the standard libraries are allowed (C/C++ standard library, MPI, OpenMP,
# CUDA runtime), plus NCCL for the GPU version only: do not link any other
# library through LDFLAGS, LDLIBS or CUDA_LDLIBS.
#
# Command-line assignments take precedence, e.g. make CFLAGS="-O2 -Wall".
#
# CPU version run configuration: number of OpenMP threads used by "make test"
# and by the grader (which reads it with "make print-run-config"). It must fit
# in the cores that the grader allocates for this exercise (one node).
#
# The GPU version has no run configuration: the grader decides how many MPI
# ranks (one per GPU) and nodes it runs on, so the code must work with any number.
OMP_THREADS = 4
