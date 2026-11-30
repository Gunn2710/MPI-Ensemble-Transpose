// Toolchain check for hybrid MPI + OpenMP:
//   make build/hello && OMP_NUM_THREADS=2 mpirun -np 4 build/hello

#include <mpi.h>
#include <omp.h>

#include <iostream>

int main(int argc, char** argv) {
    // FUNNELED: threads exist, but only the main thread calls MPI.
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0;
    int nranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);

    int nthreads = 0;
#pragma omp parallel
    {
#pragma omp single
        nthreads = omp_get_num_threads();
    }

    std::cout << "hello from rank " << rank << " of " << nranks << ", " << nthreads
              << " threads, thread support "
              << (provided >= MPI_THREAD_FUNNELED ? "ok" : "TOO LOW") << "\n";

    MPI_Finalize();
    return 0;
}
