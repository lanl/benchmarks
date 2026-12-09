/*
  STREAM benchmark implementation in CUDA (double precision).

    COPY:       c(i) = a(i)
    SCALE:      b(i) = q*c(i)
    ADD:        c(i) = a(i) + b(i)
    TRIAD:      a(i) = b(i) + q*c(i)

  It measures sustainable memory bandwidth of the GPU's device memory.

  Based on the CUDA STREAM by Massimiliano Fatica (NVIDIA Corporation), which
  is itself based on the code developed by John D. McCalpin
  http://www.cs.virginia.edu/stream/FTP/Code/stream.c

  Differences from the original:
    - double precision, like the CPU stream.c
    - array length and repetition count come from -DSTREAM_ARRAY_SIZE and
      -DNTIMES, like the CPU stream.c
    - 64-bit indexing (arrays may exceed 2^31 elements)
    - results are validated on the device (stream.c's checkSTREAMresults) and
      "Solution Validates:" is printed on success
    - output uses the same layout as stream.c so the same Pavilion result
      parsers work for both.

  The program uses the first visible GPU (device 0). Launch one process per GPU
  and restrict each process to its GPU (e.g. srun --gpus-per-task=1).
*/

#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#ifndef STREAM_ARRAY_SIZE
#define STREAM_ARRAY_SIZE 100000000
#endif

#ifndef NTIMES
#define NTIMES 10
#endif

#ifndef THREADS_PER_BLOCK
#define THREADS_PER_BLOCK 256
#endif

#ifndef MIN
#define MIN(x,y) ((x)<(y)?(x):(y))
#endif
#ifndef MAX
#define MAX(x,y) ((x)>(y)?(x):(y))
#endif

#define HLINE "-------------------------------------------------------------\n"

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err_));                                \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

typedef double STREAM_TYPE;

static const size_t N = (size_t) STREAM_ARRAY_SIZE;

static double avgtime[4] = {0}, maxtime[4] = {0},
              mintime[4] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};

static const char *label[4] = {"Copy:      ", "Scale:     ",
                               "Add:       ", "Triad:     "};

static double bytes[4] = {
    2 * sizeof(STREAM_TYPE) * (double) STREAM_ARRAY_SIZE,
    2 * sizeof(STREAM_TYPE) * (double) STREAM_ARRAY_SIZE,
    3 * sizeof(STREAM_TYPE) * (double) STREAM_ARRAY_SIZE,
    3 * sizeof(STREAM_TYPE) * (double) STREAM_ARRAY_SIZE
};

/* Wall clock timer. */
static double mysecond()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return (double) tp.tv_sec + (double) tp.tv_usec * 1.e-6;
}

__global__ void set_array(STREAM_TYPE *a, STREAM_TYPE value, size_t len)
{
    size_t stride = (size_t) blockDim.x * gridDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride)
        a[i] = value;
}

__global__ void STREAM_Copy(const STREAM_TYPE *a, STREAM_TYPE *c, size_t len)
{
    size_t stride = (size_t) blockDim.x * gridDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride)
        c[i] = a[i];
}

__global__ void STREAM_Scale(STREAM_TYPE *b, const STREAM_TYPE *c, STREAM_TYPE scalar, size_t len)
{
    size_t stride = (size_t) blockDim.x * gridDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride)
        b[i] = scalar * c[i];
}

__global__ void STREAM_Add(const STREAM_TYPE *a, const STREAM_TYPE *b, STREAM_TYPE *c, size_t len)
{
    size_t stride = (size_t) blockDim.x * gridDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride)
        c[i] = a[i] + b[i];
}

__global__ void STREAM_Triad(STREAM_TYPE *a, const STREAM_TYPE *b, const STREAM_TYPE *c,
                             STREAM_TYPE scalar, size_t len)
{
    size_t stride = (size_t) blockDim.x * gridDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride)
        a[i] = b[i] + scalar * c[i];
}

/* Accumulate sum(|x[i] - expected|) into *err. Block size must be a power of 2. */
__global__ void sum_abs_err(const STREAM_TYPE *x, STREAM_TYPE expected, size_t len,
                            double *err)
{
    __shared__ double partial[THREADS_PER_BLOCK];
    size_t stride = (size_t) blockDim.x * gridDim.x;
    double sum = 0.0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < len; i += stride)
        sum += fabs((double) x[i] - (double) expected);
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(err, partial[0]);
}

/* Returns the number of failing arrays (0 means the solution validates). */
static int check_results(const STREAM_TYPE *d_a, const STREAM_TYPE *d_b,
                         const STREAM_TYPE *d_c, STREAM_TYPE scalar, int nblocks)
{
    /* Reproduce the operations on scalars. The arrays start as a=1, b=2, c=0
       and a is doubled before the timed loop, so it starts at 2 here. */
    double aj = 2.0, bj = 2.0, cj = 0.0;
    for (int k = 0; k < NTIMES; k++) {
        cj = aj;
        bj = scalar * cj;
        cj = aj + bj;
        aj = bj + scalar * cj;
    }

    const STREAM_TYPE *arrays[3] = {d_a, d_b, d_c};
    const char *names[3] = {"a", "b", "c"};
    double expected[3] = {aj, bj, cj};
    double epsilon = 1.e-13; /* double precision */
    int failures = 0;

    double *d_err;
    CUDA_CHECK(cudaMalloc((void **) &d_err, sizeof(double)));

    for (int i = 0; i < 3; i++) {
        double err = 0.0;
        CUDA_CHECK(cudaMemcpy(d_err, &err, sizeof(double), cudaMemcpyHostToDevice));
        sum_abs_err<<<nblocks, THREADS_PER_BLOCK>>>(arrays[i], expected[i], N, d_err);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(&err, d_err, sizeof(double), cudaMemcpyDeviceToHost));

        double avg_err = err / (double) N;
        double rel_err = fabs(avg_err / expected[i]);
        if (rel_err > epsilon) {
            failures++;
            printf("Failed Validation on array %s[], AvgRelAbsErr > epsilon (%e)\n",
                   names[i], epsilon);
            printf("     Expected Value: %e, AvgAbsErr: %e, AvgRelAbsErr: %e\n",
                   expected[i], avg_err, rel_err);
        }
    }
    CUDA_CHECK(cudaFree(d_err));

    if (failures == 0)
        printf("Solution Validates: avg error less than %e on all three arrays\n", epsilon);
    return failures;
}

int main()
{
    STREAM_TYPE *d_a, *d_b, *d_c;
    STREAM_TYPE scalar = 3.0;
    static double times[4][NTIMES];

    int dev = 0, ndev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        fprintf(stderr, "No CUDA devices visible\n");
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    printf(HLINE);
    printf("STREAM benchmark implementation in CUDA\n");
    printf(HLINE);
    printf("Device = %s (compute capability %d.%d), %d visible, %.1f MiB memory\n",
           prop.name, prop.major, prop.minor, ndev,
           (double) prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("This system uses %d bytes per array element.\n", (int) sizeof(STREAM_TYPE));
    printf(HLINE);
    printf("Array size = %llu (elements)\n", (unsigned long long) N);
    printf("Memory per array = %.1f MiB (= %.1f GiB).\n",
           sizeof(STREAM_TYPE) * ((double) N / 1024.0 / 1024.0),
           sizeof(STREAM_TYPE) * ((double) N / 1024.0 / 1024.0 / 1024.0));
    printf("Total memory required = %.1f MiB (= %.1f GiB).\n",
           (3.0 * sizeof(STREAM_TYPE)) * ((double) N / 1024.0 / 1024.0),
           (3.0 * sizeof(STREAM_TYPE)) * ((double) N / 1024.0 / 1024.0 / 1024.0));
    printf("Each kernel will be executed %d times.\n", NTIMES);
    printf(" The *best* time for each kernel (excluding the first iteration)\n");
    printf(" will be used to compute the reported bandwidth.\n");
    printf(HLINE);

    if (3.0 * sizeof(STREAM_TYPE) * (double) N > (double) prop.totalGlobalMem) {
        fprintf(stderr, "STREAM_ARRAY_SIZE is too large for this device's memory\n");
        return 1;
    }

    CUDA_CHECK(cudaMalloc((void **) &d_a, sizeof(STREAM_TYPE) * N));
    CUDA_CHECK(cudaMalloc((void **) &d_b, sizeof(STREAM_TYPE) * N));
    CUDA_CHECK(cudaMalloc((void **) &d_c, sizeof(STREAM_TYPE) * N));

    /* Grid-stride loops: cap the grid at a few waves per SM. */
    size_t want = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    size_t cap = (size_t) prop.multiProcessorCount * 32;
    int nblocks = (int) MIN(want, cap);

    /* Initialize like stream.c (a=1, b=2, c=0), then double a. */
    set_array<<<nblocks, THREADS_PER_BLOCK>>>(d_a, 2.0, N);
    set_array<<<nblocks, THREADS_PER_BLOCK>>>(d_b, 2.0, N);
    set_array<<<nblocks, THREADS_PER_BLOCK>>>(d_c, 0.0, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* --- MAIN LOOP --- repeat test cases NTIMES times --- */
    for (int k = 0; k < NTIMES; k++) {
        times[0][k] = mysecond();
        STREAM_Copy<<<nblocks, THREADS_PER_BLOCK>>>(d_a, d_c, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        times[0][k] = mysecond() - times[0][k];

        times[1][k] = mysecond();
        STREAM_Scale<<<nblocks, THREADS_PER_BLOCK>>>(d_b, d_c, scalar, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        times[1][k] = mysecond() - times[1][k];

        times[2][k] = mysecond();
        STREAM_Add<<<nblocks, THREADS_PER_BLOCK>>>(d_a, d_b, d_c, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        times[2][k] = mysecond() - times[2][k];

        times[3][k] = mysecond();
        STREAM_Triad<<<nblocks, THREADS_PER_BLOCK>>>(d_a, d_b, d_c, scalar, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        times[3][k] = mysecond() - times[3][k];
    }

    /* --- SUMMARY --- */
    for (int k = 1; k < NTIMES; k++) { /* note -- skip first iteration */
        for (int j = 0; j < 4; j++) {
            avgtime[j] = avgtime[j] + times[j][k];
            mintime[j] = MIN(mintime[j], times[j][k]);
            maxtime[j] = MAX(maxtime[j], times[j][k]);
        }
    }

    printf("Function    Best Rate MB/s  Avg time     Min time     Max time\n");
    for (int j = 0; j < 4; j++) {
        avgtime[j] = avgtime[j] / (double) (NTIMES - 1);
        printf("%s%12.1f  %11.6f  %11.6f  %11.6f\n", label[j],
               1.0E-06 * bytes[j] / mintime[j],
               avgtime[j], mintime[j], maxtime[j]);
    }
    printf(HLINE);

    /* --- Check Results --- */
    int failures = check_results(d_a, d_b, d_c, scalar, nblocks);
    printf(HLINE);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    return failures ? 1 : 0;
}
