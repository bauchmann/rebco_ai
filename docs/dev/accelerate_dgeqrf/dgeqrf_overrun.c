/* Apple Accelerate, dgeqrf: writes outside its buffers for some shapes. Nothing but Accelerate is involved.

       cc -O1 -o dgeqrf_overrun dgeqrf_overrun.c -framework Accelerate
       MALLOC_ALLOW_LARGE_REQUESTS=1 DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib ./dgeqrf_overrun 599 348
       ./dgeqrf_overrun 599 348 348        (third argument: lwork; n is the unblocked minimum, 0 the routine's own answer)

   Prints "ok" when the call returned. Under the guarded allocator (libgmalloc) an overrun is a segmentation fault
   instead, in a store of a streaming-mode vector (st1d) inside libLAPACK; without it the program usually ends
   normally, and the damage is to whatever lies behind the buffer.

   Measured 2026-11-29, macOS 26.5.2 (25F84), Apple M5 Pro: 599 x 348, 599 x 300, 600 x 348, 599 x 400, 602 x 562,
   802 x 710, 1062 x 769 overrun, 21 of 80 random shapes up to 1500 rows with the routine's own lwork, 15 of 80 with
   lwork between 8 n and 32 n, none with lwork = n; the same with VECLIB_MAXIMUM_THREADS=1; the same through the
   64-bit-integer interface (-DACCELERATE_LAPACK_ILP64). dgeqp3, dorgqr, dgesdd, dgetrf/dgetri and dgemm: none on
   the same shapes. What rebco_ai does about it: linalg/hodlr.py, _qr. Run this again after a system update. */
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) { printf("usage: dgeqrf_overrun m n [lwork]\n"); return 2; }
    __LAPACK_int m = atoi(argv[1]), n = atoi(argv[2]), lda = m, info = 0, lwork = -1;
    double wq = 0.0;
    double *A = malloc(sizeof(double) * m * n), *tau = malloc(sizeof(double) * n);
    srand(1);
    for (long i = 0; i < (long)m * n; i++) A[i] = (double)rand() / RAND_MAX - 0.5;
    dgeqrf_(&m, &n, A, &lda, tau, &wq, &lwork, &info);
    lwork = (__LAPACK_int)wq;
    if (argc > 3 && atoi(argv[3]) > 0) lwork = atoi(argv[3]);
    double *work = malloc(sizeof(double) * lwork);
    dgeqrf_(&m, &n, A, &lda, tau, work, &lwork, &info);
    printf("ok\n");
    return 0;
}
