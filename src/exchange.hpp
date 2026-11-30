// Internal helpers shared by the strategies that pack into a contiguous
// buffer (A and B). They differ only in how the packed blocks are exchanged.
//
// An Exchange is the per-peer message plan for one direction, as element
// counts and offsets:
//   to state-major:  send = [my members][slice d], packed by destination d
//                    recv = straight into state-major, at row (s's first member)
//   to member-major: send = straight from state-major, rows of d's members
//                    recv = [my members][slice s], packed by source s
// Counts are int because MPI takes int counts. to_mpi_int throws on overflow.

#pragma once

#include <mpi.h>

#include <cstddef>
#include <span>
#include <vector>

#include "layout.hpp"

namespace et::detail {

struct Exchange {
    Block my_members;
    Block my_slice;
    std::vector<Block> slices;  // state slice owned by each rank
    std::vector<int> scounts, sdispls, rcounts, rdispls;
};

int to_mpi_int(std::size_t n);
int comm_rank(MPI_Comm comm);
int comm_size(MPI_Comm comm);

// Throws std::invalid_argument if the buffers don't match the layouts.
void require_sizes(const Problem& prob, int nranks, int rank, std::size_t mm_size,
                   std::size_t sm_size);

Exchange plan_to_state_major(const Problem& prob, int nranks, int rank);
Exchange plan_to_member_major(const Problem& prob, int nranks, int rank);

// member-major -> [my members][slice d] blocks at sdispls[d]. OpenMP-threaded.
void pack_slices(const Problem& prob, const Exchange& ex, std::span<const double> member_major,
                 double* packed);

// [my members][slice s] blocks at rdispls[s] -> member-major. OpenMP-threaded.
void unpack_slices(const Problem& prob, const Exchange& ex, const double* received,
                   std::span<double> member_major);

}  // namespace et::detail
