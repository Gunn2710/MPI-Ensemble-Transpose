#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

#include "data.hpp"
#include "transpose.hpp"

namespace et {
namespace {

// MPI_Alltoallv takes int counts and displacements (in elements). Fail loudly
// rather than overflow silently on very large problems.
int to_mpi_int(std::size_t n) {
    if (n > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("MPI count/displacement " + std::to_string(n) +
                                  " exceeds INT_MAX");
    }
    return static_cast<int>(n);
}

void require_size(std::size_t actual, std::size_t expected, const char* what) {
    if (actual != expected) {
        throw std::invalid_argument(std::string(what) + ": size " + std::to_string(actual) +
                                    ", expected " + std::to_string(expected));
    }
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

}  // namespace

void alltoallv_to_state_major(const Problem& prob, std::span<const double> member_major,
                              std::span<double> state_major, std::vector<double>& work,
                              MPI_Comm comm, PhaseTimes& times) {
    const int rank = comm_rank(comm);
    const int nranks = comm_size(comm);
    const std::size_t S = prob.state_size;
    const Block my_members = block_range(prob.n_members, nranks, rank);
    const Block my_slice = block_range(S, nranks, rank);
    require_size(member_major.size(), member_major_size(prob, nranks, rank), "member_major in");
    require_size(state_major.size(), state_major_size(prob, nranks, rank), "state_major out");

    std::vector<Block> slices(nranks);
    std::vector<int> scounts(nranks), sdispls(nranks), rcounts(nranks), rdispls(nranks);

    // Send to d: my members' slice I_d, packed as [m_local][i in I_d].
    std::size_t offset = 0;
    for (int d = 0; d < nranks; ++d) {
        slices[d] = block_range(S, nranks, d);
        const std::size_t n = my_members.count * slices[d].count;
        scounts[d] = to_mpi_int(n);
        sdispls[d] = to_mpi_int(offset);
        offset += n;
    }
    // Receive from s: s's members' slice of my_slice, at row s.start.
    for (int s = 0; s < nranks; ++s) {
        const Block theirs = block_range(prob.n_members, nranks, s);
        rcounts[s] = to_mpi_int(theirs.count * my_slice.count);
        rdispls[s] = to_mpi_int(theirs.start * my_slice.count);
    }

    work.resize(member_major.size());
    const double* src = member_major.data();
    double* packed = work.data();

    const double t0 = MPI_Wtime();
    // collapse(2) spreads (member, destination) pairs over threads, which
    // keeps threads busy even when a rank owns only one or two members.
#pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t m = 0; m < my_members.count; ++m) {
        for (int d = 0; d < nranks; ++d) {
            const Block sl = slices[d];
            std::copy_n(src + m * S + sl.start, sl.count,
                        packed + static_cast<std::size_t>(sdispls[d]) + m * sl.count);
        }
    }
    const double t1 = MPI_Wtime();
    MPI_Alltoallv(packed, scounts.data(), sdispls.data(), MPI_DOUBLE, state_major.data(),
                  rcounts.data(), rdispls.data(), MPI_DOUBLE, comm);
    const double t2 = MPI_Wtime();

    times.pack += t1 - t0;
    times.comm += t2 - t1;
}

void alltoallv_to_member_major(const Problem& prob, std::span<const double> state_major,
                               std::span<double> member_major, std::vector<double>& work,
                               MPI_Comm comm, PhaseTimes& times) {
    const int rank = comm_rank(comm);
    const int nranks = comm_size(comm);
    const std::size_t S = prob.state_size;
    const Block my_members = block_range(prob.n_members, nranks, rank);
    const Block my_slice = block_range(S, nranks, rank);
    require_size(state_major.size(), state_major_size(prob, nranks, rank), "state_major in");
    require_size(member_major.size(), member_major_size(prob, nranks, rank), "member_major out");

    std::vector<Block> slices(nranks);
    std::vector<int> scounts(nranks), sdispls(nranks), rcounts(nranks), rdispls(nranks);

    // Send to d: rows for d's members, already contiguous in state-major.
    for (int d = 0; d < nranks; ++d) {
        const Block theirs = block_range(prob.n_members, nranks, d);
        scounts[d] = to_mpi_int(theirs.count * my_slice.count);
        sdispls[d] = to_mpi_int(theirs.start * my_slice.count);
    }
    // Receive from s: my members' slice I_s, as [m_local][i in I_s].
    std::size_t offset = 0;
    for (int s = 0; s < nranks; ++s) {
        slices[s] = block_range(S, nranks, s);
        const std::size_t n = my_members.count * slices[s].count;
        rcounts[s] = to_mpi_int(n);
        rdispls[s] = to_mpi_int(offset);
        offset += n;
    }

    work.resize(member_major.size());
    double* received = work.data();
    double* dst = member_major.data();

    const double t0 = MPI_Wtime();
    MPI_Alltoallv(state_major.data(), scounts.data(), sdispls.data(), MPI_DOUBLE, received,
                  rcounts.data(), rdispls.data(), MPI_DOUBLE, comm);
    const double t1 = MPI_Wtime();
#pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t m = 0; m < my_members.count; ++m) {
        for (int s = 0; s < nranks; ++s) {
            const Block sl = slices[s];
            std::copy_n(received + static_cast<std::size_t>(rdispls[s]) + m * sl.count,
                        sl.count, dst + m * S + sl.start);
        }
    }
    const double t2 = MPI_Wtime();

    times.comm += t1 - t0;
    times.unpack += t2 - t1;
}

}  // namespace et
