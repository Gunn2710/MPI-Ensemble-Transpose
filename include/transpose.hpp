// Transpose strategies: member-major <-> state-major (layouts in data.hpp).
//
// Every strategy has the same shape:
//   - `in` / `out` are this rank's buffers. Their sizes must match the
//     layouts, and std::invalid_argument is thrown if they don't.
//   - `work` is scratch space that grows as needed. Reuse it across calls so
//     allocation stays out of timings.
//   - `times` accumulates wall time per phase on this rank.
// Pack/unpack loops (A, B) use OpenMP threads; MPI is only called from the
// calling thread (MPI_THREAD_FUNNELED is enough).

#pragma once

#include <mpi.h>

#include <span>
#include <vector>

#include "layout.hpp"

namespace et {

// Seconds spent in each phase, accumulated across calls.
// setup = building the per-peer plan (A, B) or MPI datatypes (C).
struct PhaseTimes {
    double setup = 0.0;
    double pack = 0.0;
    double comm = 0.0;
    double unpack = 0.0;
};

// --- Strategy A: MPI_Alltoallv ---------------------------------------------
//
// To state-major: rank r must send destination d the slice I_d of each
// member r owns. Those slices are strided in the member-major buffer, so they
// are packed into `work` grouped by destination. On the receive side, source
// s's block is [s's members][my slice]. Sources own consecutive member blocks
// in rank order, so placing each block at offset (s's first member) * slice
// already gives the state-major layout: no unpack step.
//
// To member-major is the mirror image. Destination d's members are one
// contiguous run of rows in the state-major buffer (no pack), and the
// received [my members][s's slice] blocks are unpacked into place.
void alltoallv_to_state_major(const Problem& prob, std::span<const double> member_major,
                              std::span<double> state_major, std::vector<double>& work,
                              MPI_Comm comm, PhaseTimes& times);

void alltoallv_to_member_major(const Problem& prob, std::span<const double> state_major,
                               std::span<double> member_major, std::vector<double>& work,
                               MPI_Comm comm, PhaseTimes& times);

// --- Strategy B: MPI_Isend / MPI_Irecv -------------------------------------
//
// Same buffers, pack and unpack as A. The exchange is one Irecv + Isend per
// peer with nonzero data, then MPI_Waitall.
void p2p_to_state_major(const Problem& prob, std::span<const double> member_major,
                        std::span<double> state_major, std::vector<double>& work, MPI_Comm comm,
                        PhaseTimes& times);

void p2p_to_member_major(const Problem& prob, std::span<const double> state_major,
                         std::span<double> member_major, std::vector<double>& work, MPI_Comm comm,
                         PhaseTimes& times);

// --- Strategy C: derived datatypes + MPI_Alltoallw ------------------------
//
// Each peer's piece is an MPI_Type_create_subarray view of the 2-D buffer,
// so there is no manual pack/unpack and `work` is unused. Building the types
// is timed as `setup`.
void datatypes_to_state_major(const Problem& prob, std::span<const double> member_major,
                              std::span<double> state_major, std::vector<double>& work,
                              MPI_Comm comm, PhaseTimes& times);

void datatypes_to_member_major(const Problem& prob, std::span<const double> state_major,
                               std::span<double> member_major, std::vector<double>& work,
                               MPI_Comm comm, PhaseTimes& times);

}  // namespace et
