#include "exchange.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "data.hpp"

namespace et::detail {

int to_mpi_int(std::size_t n) {
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("MPI count/displacement " + std::to_string(n) +
                                  " exceeds INT_MAX");
    }
    return static_cast<int>(n);
}

int comm_rank(MPI_Comm comm) {
    int r = 0;
    MPI_Comm_rank(comm, &r);
    return r;
}

int comm_size(MPI_Comm comm) {
    int n = 0;
    MPI_Comm_size(comm, &n);
    return n;
}

namespace {

void require_size(std::size_t actual, std::size_t expected, const char* what) {
    if (actual != expected) {
        throw std::invalid_argument(std::string(what) + ": size " + std::to_string(actual) +
                                    ", expected " + std::to_string(expected));
    }
}

// Shared skeleton: one side is "packed by peer slice", the other is "rows of
// the peer's members in state-major".
Exchange plan(const Problem& prob, int nranks, int rank, bool to_state_major) {
    Exchange ex;
    ex.my_members = block_range(prob.n_members, nranks, rank);
    ex.my_slice = block_range(prob.state_size, nranks, rank);
    ex.slices.resize(nranks);
    std::vector<int> packed_counts(nranks), packed_displs(nranks);
    std::vector<int> rows_counts(nranks), rows_displs(nranks);

    std::size_t offset = 0;
    for (int p = 0; p < nranks; ++p) {
        ex.slices[p] = block_range(prob.state_size, nranks, p);
        const std::size_t n = ex.my_members.count * ex.slices[p].count;
        packed_counts[p] = to_mpi_int(n);
        packed_displs[p] = to_mpi_int(offset);
        offset += n;

        const Block theirs = block_range(prob.n_members, nranks, p);
        rows_counts[p] = to_mpi_int(theirs.count * ex.my_slice.count);
        rows_displs[p] = to_mpi_int(theirs.start * ex.my_slice.count);
    }

    if (to_state_major) {
        ex.scounts = std::move(packed_counts);
        ex.sdispls = std::move(packed_displs);
        ex.rcounts = std::move(rows_counts);
        ex.rdispls = std::move(rows_displs);
    } else {
        ex.scounts = std::move(rows_counts);
        ex.sdispls = std::move(rows_displs);
        ex.rcounts = std::move(packed_counts);
        ex.rdispls = std::move(packed_displs);
    }
    return ex;
}

}  // namespace

void require_sizes(const Problem& prob, int nranks, int rank, std::size_t mm_size,
                   std::size_t sm_size) {
    require_size(mm_size, member_major_size(prob, nranks, rank), "member_major");
    require_size(sm_size, state_major_size(prob, nranks, rank), "state_major");
}

Exchange plan_to_state_major(const Problem& prob, int nranks, int rank) {
    return plan(prob, nranks, rank, true);
}

Exchange plan_to_member_major(const Problem& prob, int nranks, int rank) {
    return plan(prob, nranks, rank, false);
}

void pack_slices(const Problem& prob, const Exchange& ex, std::span<const double> member_major,
                 double* packed) {
    const std::size_t S = prob.state_size;
    const std::size_t nm = ex.my_members.count;
    const int nranks = static_cast<int>(ex.slices.size());
    const double* src = member_major.data();
    // collapse(2) spreads (member, destination) pairs over threads, which
    // keeps threads busy even when a rank owns only one or two members.
#pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t m = 0; m < nm; ++m) {
        for (int d = 0; d < nranks; ++d) {
            const Block sl = ex.slices[d];
            std::copy_n(src + m * S + sl.start, sl.count,
                        packed + static_cast<std::size_t>(ex.sdispls[d]) + m * sl.count);
        }
    }
}

void unpack_slices(const Problem& prob, const Exchange& ex, const double* received,
                   std::span<double> member_major) {
    const std::size_t S = prob.state_size;
    const std::size_t nm = ex.my_members.count;
    const int nranks = static_cast<int>(ex.slices.size());
    double* dst = member_major.data();
#pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t m = 0; m < nm; ++m) {
        for (int s = 0; s < nranks; ++s) {
            const Block sl = ex.slices[s];
            std::copy_n(received + static_cast<std::size_t>(ex.rdispls[s]) + m * sl.count,
                        sl.count, dst + m * S + sl.start);
        }
    }
}

}  // namespace et::detail
