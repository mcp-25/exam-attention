# Single-Head Attention Layer

Attention is the core operation of Transformer models. In this exam you implement, optimise and analyse a **single-head self-attention layer** on the CPUs of one node and on multiple GPUs. You are given a sequential implementation; your job is to make it fast, and to *understand* why it is as fast (or as slow) as it is.

Given an input sequence `X` of `n` vectors of dimension `d` (an `n x d` matrix), the layer computes

```text
Q = X Wq        K = X Wk        V = X Wv           (projections, Wq Wk Wv are d x d)
S = Q K^T / sqrt(d)                                (n x n scores)
P = softmax(S)  row by row                         (n x n, every row sums to 1)
A = P V                                            (n x d)
Y = A Wo                                           (output projection, Wo is d x d)
```

With the *causal* option, query `i` can only see the keys `j <= i` (the entries above the diagonal of `S` are masked out, as in a language model).

## Deliverables

You must deliver, in **one repository**:

1. a **CPU version**, in `student_omp.c`, for **one node** (shared memory, OpenMP threads);
2. a **GPU version**, in `student_cuda.cu`, for **multiple GPUs, possibly on multiple nodes** (CUDA, with MPI or NCCL for the communication, one rank per GPU);
3. a **slide deck** with the performance analysis described in the section [The presentation](#the-presentation), in `slides/` (PDF), that you will present in **at most 15 minutes**.

Both programs must produce the same results as the serial reference `attention.c` (up to the tolerances described below), which is the specification of the model. The leaderboard ranks the execution time of the two programs; the presentation is evaluated separately.

> **Exam rules.** Refer to the rules file published on Google Classroom for the full description of the exam rules, how the grade is computed, and everything else not covered in this document.

## The model

The reference `attention.c` is the definitive description of the model, and `model.h` contains the (protected) functions that generate the data:

- The input `X[i][j]` and the weights `Wq`, `Wk`, `Wv`, `Wo` (`W[k][c]`, input index first) are pseudo-random single-precision values, given by `attn_input()` and `attn_weight()` of `model.h`. They are *pure functions of the indices and of the seed*: any rank, thread or GPU thread can generate any element independently, in any order, so you never have to send the data around.
- All matrices are row-major. `Q`, `K`, `V`, `A`, `Y` are `n x d`.
- The scores are multiplied by `attn_score_scale(d) = 1/sqrt(d)`.
- The softmax is applied to each row of `S` over the visible keys only (all `n` keys, or `j <= i` in the causal case). Use the numerically stable form (subtract the row maximum before the exponential); the scores are large enough for this to matter.
- The reference computes everything in double precision. Your programs must use **single precision (FP32) or higher** for all the arithmetic (see the rules).

## Program arguments

All the programs take the same arguments:

```text
<n> <d> <causal> <rng_seed>
```

- `<n>`: sequence length, `1 <= n <= 1048576`.
- `<d>`: model dimension, `1 <= d <= 4096` (and `n*d <= 268435456`).
- `<causal>`: `0` (every query sees every key) or `1` (query `i` sees the keys `j <= i`).
- `<rng_seed>`: unsigned integer, seed of the generators of `model.h`.

Invalid arguments make the program exit with a non-zero status. For example:

```sh
./attention.out 512 64 1 12345
```

Be careful with the memory: the sequential code (and a straightforward GPU port, on each GPU) stores the `n x n` score matrix, which takes `4 n^2` bytes. Avoiding that storage is one of the optimisations you may consider.

## Program output

Every program prints exactly two lines on the standard output:

```text
ATTENTION_TIME_SECONDS <seconds>
ATTENTION_RESULT sum=<double> sumsq=<double> wsum=<double> max_abs=<double>
```

The result line contains four checksums of the output `Y` (`n x d`), computed by *your* code:

- `sum`: the sum of all the elements `Y[i][j]`;
- `sumsq`: the sum of the squares `Y[i][j]^2`;
- `wsum`: the sum of `Y[i][j] * attn_check_weight(seed, d, i, j)` (`model.h`);
- `max_abs`: the largest `|Y[i][j]|`.

Floating-point sums depend on the order of the operations, so the checksums are compared with tolerances, not exactly. With `F = sqrt(sumsq)` of the reference: `sumsq` and `max_abs` must have a relative error of at most `1e-4`, and `sum` and `wsum` an absolute error of at most `1e-4 * F`. A correct single-precision implementation is typically at around `1e-6`. The time is in seconds.

## Student interface

The grader runs the CPU version on one node of the Leonardo DCGP partition, and the GPU version on nodes of the Leonardo Booster partition (4 NVIDIA A100 GPUs per node).

Both exercises implement the single function declared in `student.h`:

```c
void student_attention( const attention_params_t *params, attention_result_t *result );
```

- **CPU version (OpenMP, one node).** The function is called once, by a single process. The number of OpenMP threads is `OMP_THREADS` of `student.mk` (the driver does not use MPI).
- **GPU version (CUDA, with MPI and/or NCCL).** The driver calls `MPI_Init_thread` with `MPI_THREAD_FUNNELED`, assigns one GPU to every rank (the GPUs of a node are given in order to the ranks running on it), initialises it before the timer starts, and **every rank** calls the function, collectively and with the same parameters. Do not change the device of a rank. The number of ranks (hence of GPUs and of nodes) **is decided by the grader**, not by your program: the code must work with any number of ranks, from 1 up, also with more ranks than rows. Only the `result` of rank 0 is used, so rank 0 must return the checksums of the *whole* `Y`. All the device work of a rank must be finished when the function returns. Only the main thread may call MPI. You are free to use **MPI** (possibly passing device pointers, if the MPI library is CUDA-aware) or **NCCL** for the communication, or both; MPI is always initialised by the driver, so it can be used to bootstrap NCCL (`ncclGetUniqueId` on rank 0, `MPI_Bcast`, `ncclCommInitRank`). Note that NCCL does not allow two ranks to share the same GPU.
- **Everything** (memory allocation, generation of the input and the weights, computation, communication, checksums, deallocation) happens **inside the function, and the whole call is timed**. Reading the arguments and printing the output are not timed.
- Do not write to the standard output (it belongs to the driver). You can print diagnostics, timings and counters to the standard error.
- `model.h` provides the model functions, usable on host and device.

The initial content of both files is the **sequential implementation** (in the GPU file it still runs on the host). As given, in the GPU version every MPI rank computes the whole layer, so it passes the tests with any number of ranks without being any faster.

## Performance considerations

Some questions worth asking yourself (these are hints, not a recipe):

- How much work is there in each phase (projections, `Q K^T`, softmax, `P V`, output projection)? Which phases can be parallelised without communication? What does the causal mask do to the amount of work of each row, and to the load balance?
- GPU version: which data does each rank need, and which data does it already have (remember that the weights and the input can be generated anywhere)? What is the cheapest way to get the missing data, and how does its cost depend on `n`, `d` and the number of GPUs? Is there a way to hide it behind the computation? Does it matter whether two ranks are on the same node or not?
- The `n x n` matrix is much larger than `X`: is it worth materialising it? What is the cost of moving it through the memory hierarchy, compared with the arithmetic?
- On the CPU: caches, vectorisation, register blocking, thread scheduling and affinity, NUMA. On the GPU: memory coalescing, shared memory, occupancy, warp-level primitives, kernel fusion, the cost of kernel launches and of the allocations (which are timed).
- `expf` is not free: how many times is it called?

## The presentation

Instead of a written report you prepare a **slide deck, to be presented in no more than 15 minutes** (put the PDF in `slides/`). Use real measurements of your own programs; the tools are up to you (for example `perf`, `gprof`, `nsys`, `ncu`, or your own timers printed on the standard error). The deck must cover:

1. **Setup and method.** Machine(s), compilers and flags, number of nodes and GPUs, threads, how you measured the time (repetitions, statistics).
2. **Profiling and optimisation.** Where the time goes in the sequential code and in your final versions (phase breakdown). The optimisations you applied, in order, and the speedup of each one on the same input. What did not work.
3. **Roofline.** For the CPU (one node) and for the GPU: the peak FP32 performance and the memory bandwidth you used (measured with your own microbenchmarks, or from the vendor specification with a justification), the arithmetic intensity of each phase or kernel (derive the number of floating-point operations and of bytes moved analytically, and verify it with the counters if you can), and the points of the baseline and of the optimised versions on the plot. State, for each phase, whether it is memory-bound or compute-bound, how far it is from the roof, and why.
4. **Communication model (GPU version).** Measure the point-to-point latency `alpha` and the inverse bandwidth `beta` between two GPUs, with the communication library you use (MPI or NCCL), with a ping-pong microbenchmark (within a node and, if the allocation allows it, between nodes), and fit the `alpha-beta` model `T(m) = alpha + beta * m`. Use it to model the communication of *your* decomposition (which collectives or messages, how many bytes, how many steps), predict its time for the problem sizes you tested, and compare with the measured time. Compare at least one alternative decomposition or algorithm (for example a different way of distributing the data, or a ring instead of a collective) with the model, without necessarily implementing it.
5. **Compute-bound or communication-bound?** Using the model and the measurements, for the GPU version: how do the compute time and the communication time scale with `n`, `d` and the number of GPUs? For which values (if any) does communication dominate? Show the strong scaling over the GPUs you could use and explain it. For the CPU version, discuss which resource limits the performance of each phase (see the roofline).
6. **Conclusions.** What limits the final performance of each version, and what you would do next.

Every number in the slides must be reproducible with the code in the repository: put any additional microbenchmark or script you used under `slides/` (these files are not built by the Makefile and are not run by the grader). Fifteen minutes are very short: be selective, and prefer one clear plot to a table of numbers.

## Editable files

You can modify:

- `student_omp.c`: the CPU version;
- `student_cuda.cu`: the GPU version;
- `student.mk`: build settings and the number of OpenMP threads of the CPU version;
- the content of `slides/`.

All the other files are **protected** (`attention.c`, `attention_omp.c`, `attention_cuda.cu`, `driver.h`, `student.h`, `model.h`, `Makefile`, `test_smoke.py`, `fixtures.json`, `LICENSE`): do not modify them. The protected files are not restored by the grader: **if any of them is modified, the exam is failed**.

## Rules and prohibited practices

Your solution must compute the layer itself, inside the student function, using only the code you submit. In particular, the following is **not allowed** (the list is illustrative, not exhaustive):

- Replacing or bypassing the program at runtime, or running any other program, from your code: calling `execve` or any other function of the `exec` family (`execv`, `execl`, `execvp`, `fexecve`, ...), `system`, `popen`, `posix_spawn`, `fork` followed by an exec, `MPI_Comm_spawn`, or similar, including launching the serial reference, a previously compiled binary, or a script.
- Using any library other than the standard ones: the C (and C++ for CUDA) standard library, MPI and NCCL (GPU version only), the OpenMP runtime (CPU version only), and the CUDA runtime API with its built-in device functions. Passing device pointers to MPI is allowed if the MPI library supports it (CUDA-aware MPI). Third-party or vendor libraries (for example cuBLAS, cuBLASLt, cuDNN, cuSPARSE, cuRAND, cuFFT, Thrust, CUB, BLAS or LAPACK libraries such as MKL or OpenBLAS, or any attention library) must not be used, and `student.mk` must not link them.
- Loading external code at runtime to do the work (for example, `dlopen` of a library that is not part of the build).
- Hard-coding or caching results, reading the expected values from `fixtures.json` or any other file, or detecting the test inputs to return stored answers.
- Computing an approximation of the layer: all the arithmetic must be done in FP32 or higher precision (no TF32, FP16, BF16 or integer arithmetic, no tensor-core instructions on reduced-precision formats), and every score of every visible key must contribute to the result (no sparsification, truncation, low-rank approximation or skipping of "small" terms).
- Modifying, replacing or shadowing the protected files or functions (the drivers, the timer, the output code, the headers, the Makefile, the choice of the GPU of each rank), for example from `student.mk`, with `#define`s or by redefining library functions.
- Interfering with the time measurement, or reading and writing files other than the ones the program already uses.

Submissions that do not follow these rules are not valid, whatever their results or performance.

## Build, run and test

You need a C compiler with OpenMP, an MPI library, and the CUDA toolkit (`nvcc`). Build the serial reference, the CPU version and (if `nvcc` is found) the GPU version:

```sh
make all
```

or one at a time:

```sh
make attention
make omp
make cuda
```

Run the programs. The GPU version needs an MPI launcher, with one rank per GPU (on the cluster, use the launcher of the batch system, for example `srun`):

```sh
./attention.out 512 64 1 12345
OMP_NUM_THREADS=4 ./attention_omp.out 512 64 1 12345
mpirun -np 4 ./attention_cuda.out 512 64 1 12345
```

Check the correctness on the public fixtures of `fixtures.json` (generated with the serial reference):

```sh
make test
make test-cuda
```

`make test-cuda` uses `GPU_RANKS` (default 4) ranks; if you have fewer GPUs the ranks share them, which is fine for checking correctness with MPI (NCCL, instead, needs one GPU per rank). `FULL=1` also runs the larger fixtures, `MPIEXEC` overrides the MPI launcher of the GPU test (by default `mpirun -np $GPU_RANKS`), `TEST_TIMEOUT` sets the timeout of each run in seconds. For example, `FULL=1 MPIEXEC="mpirun --oversubscribe -np 8" make test-cuda`. Passing the fixtures is a smoke test: the grader uses different, larger inputs and different numbers of GPUs.

`make print-run-config` prints the number of OpenMP threads that the grader will use for the CPU version.

## Custom build settings

`student.mk` contains the build and run settings you can customise:

- `CC`, `MPICXX`, `NVCC`, `CPPFLAGS`, `CFLAGS`, `LDFLAGS`, `LDLIBS`, `NVCCFLAGS`, and `CUDA_LDLIBS` (libraries linked only by the GPU version, for example `CUDA_LDLIBS += -lnccl`). The defaults are `CFLAGS = -O3 -Wall -pedantic` and `NVCCFLAGS = -O3 -arch=sm_80` (the A100 GPUs of the grader); use `+=` to extend them. `-fopenmp` is added automatically to the CPU build, and the GPU version is compiled by `nvcc` with the MPI C++ compiler wrapper (`mpicxx`) as host compiler. Optimisation flags such as `-march=native`, `-ffast-math`, `--use_fast_math` are allowed as long as the results stay within the tolerances.
- `OMP_THREADS`: number of OpenMP threads of the CPU version, used by `make test` and by the grader (which reads it with `make print-run-config`). It must fit in the cores of the node that the grader allocates for this exercise. The GPU version has no such setting: the grader decides the number of ranks.
- **Only standard libraries are allowed** (C/C++ standard library, MPI, OpenMP runtime, CUDA runtime, and NCCL for the GPU version only): do not add any other library through `LDFLAGS`, `LDLIBS` or `CUDA_LDLIBS`.

## Compilation

Use `-O3` (the default). The serial reference is always built with fixed flags and does not depend on `student.mk`.
