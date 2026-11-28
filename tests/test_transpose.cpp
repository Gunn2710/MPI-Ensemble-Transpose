// Correctness tests for the transpose strategies.
//   make test       (runs at several rank counts x OMP_NUM_THREADS values)
//
// For each problem: fill member-major, transpose to state-major and check it,
// then transpose back into a fresh buffer and check that too. Problems cover
// even splits, uneven splits, N < P and S < P.

#include <mpi.h>
#include <omp.h>

#include <iostream>
#include <string>
#include <vector>

#include "data.hpp"
#include "transpose.hpp"

namespace {

// One strategy = a forward and a backward function with the same signature.
using TransposeFn = void (*)(const et::Problem&, std::span<const double>, std::span<double>,
                             std::vector<double>&, MPI_Comm, et::PhaseTimes&);

struct Strategy {
    const char* name;
    TransposeFn to_state_major;
    TransposeFn to_member_major;
};

const Strategy strategies[] = {
    {"A-alltoallv", et::alltoallv_to_state_major, et::alltoallv_to_member_major},
};

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0;
    int nranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) std::cerr << "MPI does not support MPI_THREAD_FUNNELED\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int failures = 0;
    auto check = [&](bool ok, const std::string& what) {
        if (!ok) {
            ++failures;
            std::cerr << "rank " << rank << " FAIL: " << what << "\n";
        }
    };

    const et::Problem problems[] = {
        {4, 16}, {5, 17}, {1, 3}, {3, 1}, {20, 1000}, {80, 10007},
    };

    for (const auto& strat : strategies) {
        // One work buffer per strategy, reused across problems (as a benchmark would).
        std::vector<double> work;
        et::PhaseTimes times;

        for (const auto& prob : problems) {
            const std::string label = std::string(strat.name) +
                                      " N=" + std::to_string(prob.n_members) +
                                      " S=" + std::to_string(prob.state_size);

            const auto mm = et::make_member_major(prob, nranks, rank);

            // NaN fill so an entry the transpose never writes can't pass by accident.
            std::vector<double> sm(et::state_major_size(prob, nranks, rank), 0.0 / 0.0);
            strat.to_state_major(prob, mm, sm, work, MPI_COMM_WORLD, times);
            check(et::count_state_major_errors(prob, nranks, rank, sm) == 0,
                  "to state-major, " + label);

            std::vector<double> back(mm.size(), 0.0 / 0.0);
            strat.to_member_major(prob, sm, back, work, MPI_COMM_WORLD, times);
            check(et::count_member_major_errors(prob, nranks, rank, back) == 0,
                  "round trip to member-major, " + label);
        }
    }

    int total_failures = 0;
    MPI_Allreduce(&failures, &total_failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) {
        std::cout << (total_failures == 0 ? "PASS" : "FAIL") << " test_transpose (np="
                  << nranks << ", threads=" << omp_get_max_threads()
                  << ", failures=" << total_failures << ")\n";
    }

    MPI_Finalize();
    return total_failures == 0 ? 0 : 1;
}
