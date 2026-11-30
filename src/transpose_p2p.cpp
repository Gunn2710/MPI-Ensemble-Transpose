// Strategy B: point-to-point. The same plan, pack and unpack as strategy A,
// but the exchange is one MPI_Irecv + MPI_Isend per peer and a single
// MPI_Waitall, instead of one collective.
//
// Differences from MPI_Alltoallv that the benchmark can show:
//   - zero-length messages are skipped entirely (N < P, S < P);
//   - peers are visited in a staggered order (rank+k, rank-k), so all ranks
//     don't send to rank 0 first;
//   - the library can't pick a collective algorithm. Every message goes
//     directly from sender to receiver.
// The rank's own block is sent to itself like any other peer, so pack and
// unpack work is identical to A.

#include <vector>

#include "exchange.hpp"
#include "transpose.hpp"

namespace et {
namespace {

constexpr int tag = 0;  // one message per peer pair per call; ordering does the rest

void exchange_p2p(const double* send, double* recv, const detail::Exchange& ex, MPI_Comm comm,
                  int rank, int nranks) {
    std::vector<MPI_Request> reqs;
    reqs.reserve(2 * static_cast<std::size_t>(nranks));

    // Post every receive before any send, so arriving data has a destination.
    for (int k = 0; k < nranks; ++k) {
        const int src = (rank - k + nranks) % nranks;
        if (ex.rcounts[src] == 0) continue;
        reqs.emplace_back();
        MPI_Irecv(recv + ex.rdispls[src], ex.rcounts[src], MPI_DOUBLE, src, tag, comm,
                  &reqs.back());
    }
    for (int k = 0; k < nranks; ++k) {
        const int dst = (rank + k) % nranks;
        if (ex.scounts[dst] == 0) continue;
        reqs.emplace_back();
        MPI_Isend(send + ex.sdispls[dst], ex.scounts[dst], MPI_DOUBLE, dst, tag, comm,
                  &reqs.back());
    }
    MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
}

}  // namespace

void p2p_to_state_major(const Problem& prob, std::span<const double> member_major,
                        std::span<double> state_major, std::vector<double>& work, MPI_Comm comm,
                        PhaseTimes& times) {
    const int rank = detail::comm_rank(comm);
    const int nranks = detail::comm_size(comm);
    detail::require_sizes(prob, nranks, rank, member_major.size(), state_major.size());

    const double ts = MPI_Wtime();
    const detail::Exchange ex = detail::plan_to_state_major(prob, nranks, rank);
    work.resize(member_major.size());
    const double t0 = MPI_Wtime();
    detail::pack_slices(prob, ex, member_major, work.data());
    const double t1 = MPI_Wtime();
    exchange_p2p(work.data(), state_major.data(), ex, comm, rank, nranks);
    const double t2 = MPI_Wtime();

    times.setup += t0 - ts;
    times.pack += t1 - t0;
    times.comm += t2 - t1;
}

void p2p_to_member_major(const Problem& prob, std::span<const double> state_major,
                         std::span<double> member_major, std::vector<double>& work, MPI_Comm comm,
                         PhaseTimes& times) {
    const int rank = detail::comm_rank(comm);
    const int nranks = detail::comm_size(comm);
    detail::require_sizes(prob, nranks, rank, member_major.size(), state_major.size());

    const double ts = MPI_Wtime();
    const detail::Exchange ex = detail::plan_to_member_major(prob, nranks, rank);
    work.resize(member_major.size());
    const double t0 = MPI_Wtime();
    exchange_p2p(state_major.data(), work.data(), ex, comm, rank, nranks);
    const double t1 = MPI_Wtime();
    detail::unpack_slices(prob, ex, work.data(), member_major);
    const double t2 = MPI_Wtime();

    times.setup += t0 - ts;
    times.comm += t1 - t0;
    times.unpack += t2 - t1;
}

}  // namespace et
