// Strategy A: one MPI_Alltoallv per direction. Plan, pack and unpack live in
// exchange.cpp and are shared with strategy B.

#include "exchange.hpp"
#include "transpose.hpp"

namespace et {

void alltoallv_to_state_major(const Problem& prob, std::span<const double> member_major,
                              std::span<double> state_major, std::vector<double>& work,
                              MPI_Comm comm, PhaseTimes& times) {
    const int rank = detail::comm_rank(comm);
    const int nranks = detail::comm_size(comm);
    detail::require_sizes(prob, nranks, rank, member_major.size(), state_major.size());

    const double ts = MPI_Wtime();
    const detail::Exchange ex = detail::plan_to_state_major(prob, nranks, rank);
    work.resize(member_major.size());
    const double t0 = MPI_Wtime();
    detail::pack_slices(prob, ex, member_major, work.data());
    const double t1 = MPI_Wtime();
    MPI_Alltoallv(work.data(), ex.scounts.data(), ex.sdispls.data(), MPI_DOUBLE,
                  state_major.data(), ex.rcounts.data(), ex.rdispls.data(), MPI_DOUBLE, comm);
    const double t2 = MPI_Wtime();

    times.setup += t0 - ts;
    times.pack += t1 - t0;
    times.comm += t2 - t1;
}

void alltoallv_to_member_major(const Problem& prob, std::span<const double> state_major,
                               std::span<double> member_major, std::vector<double>& work,
                               MPI_Comm comm, PhaseTimes& times) {
    const int rank = detail::comm_rank(comm);
    const int nranks = detail::comm_size(comm);
    detail::require_sizes(prob, nranks, rank, member_major.size(), state_major.size());

    const double ts = MPI_Wtime();
    const detail::Exchange ex = detail::plan_to_member_major(prob, nranks, rank);
    work.resize(member_major.size());
    const double t0 = MPI_Wtime();
    MPI_Alltoallv(state_major.data(), ex.scounts.data(), ex.sdispls.data(), MPI_DOUBLE,
                  work.data(), ex.rcounts.data(), ex.rdispls.data(), MPI_DOUBLE, comm);
    const double t1 = MPI_Wtime();
    detail::unpack_slices(prob, ex, work.data(), member_major);
    const double t2 = MPI_Wtime();

    times.setup += t0 - ts;
    times.comm += t1 - t0;
    times.unpack += t2 - t1;
}

}  // namespace et
