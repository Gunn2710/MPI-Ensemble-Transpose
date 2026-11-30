// Strategy C: MPI derived datatypes + MPI_Alltoallw. No manual pack/unpack.
//
// Both local buffers are row-major 2-D arrays of doubles:
//   member-major  [my members][S]      piece for peer p = all my rows, columns I_p
//   state-major   [N][my slice]        piece for peer p = rows M_p, all my columns
// Each piece is described with MPI_Type_create_subarray. The type holds the
// piece's offset, so every displacement is 0 and every count is 1 (or 0 for an
// empty piece). MPI then reads the strided source and writes the destination
// directly. Whether it packs internally is up to the library, and that is
// what the benchmark measures.
//
// The two directions use the same two families of types, swapped. Types are
// built on every call and the cost is reported as `setup`. A real code that
// repeats the transpose would build them once.
//
// `work` is unused: MPI owns any buffering.

#include <cstddef>
#include <utility>
#include <vector>

#include "exchange.hpp"
#include "transpose.hpp"

namespace et {
namespace {

// Owns one committed MPI_Datatype and frees it on destruction. Move-only, so
// a type can't be freed twice.
class Datatype {
public:
    Datatype() = default;
    explicit Datatype(MPI_Datatype t) : t_(t) {}
    ~Datatype() { reset(); }

    Datatype(const Datatype&) = delete;
    Datatype& operator=(const Datatype&) = delete;
    Datatype(Datatype&& other) noexcept : t_(std::exchange(other.t_, MPI_DATATYPE_NULL)) {}
    Datatype& operator=(Datatype&& other) noexcept {
        if (this != &other) {
            reset();
            t_ = std::exchange(other.t_, MPI_DATATYPE_NULL);
        }
        return *this;
    }

    MPI_Datatype get() const { return t_; }

private:
    void reset() {
        if (t_ != MPI_DATATYPE_NULL) MPI_Type_free(&t_);
    }
    MPI_Datatype t_ = MPI_DATATYPE_NULL;
};

// Per-peer arguments for one side of MPI_Alltoallw.
struct PeerTypes {
    std::vector<Datatype> owned;      // keeps the committed types alive
    std::vector<MPI_Datatype> types;  // raw handles, as MPI wants them
    std::vector<int> counts;
    std::vector<int> displs;          // bytes; always 0 (the offset is in the type)

    explicit PeerTypes(int nranks) {
        owned.reserve(nranks);
        types.reserve(nranks);
        counts.reserve(nranks);
        displs.assign(nranks, 0);
    }

    // Piece = rows x cols of a (nrows x ncols) row-major array of doubles.
    void add(std::size_t nrows, std::size_t ncols, Block rows, Block cols) {
        if (rows.count == 0 || cols.count == 0) {
            // Subarray dimensions must be >= 1, so empty pieces send nothing.
            owned.emplace_back();
            types.push_back(MPI_DOUBLE);
            counts.push_back(0);
            return;
        }
        const int sizes[2] = {detail::to_mpi_int(nrows), detail::to_mpi_int(ncols)};
        const int subsizes[2] = {detail::to_mpi_int(rows.count), detail::to_mpi_int(cols.count)};
        const int starts[2] = {detail::to_mpi_int(rows.start), detail::to_mpi_int(cols.start)};
        MPI_Datatype t;
        MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &t);
        MPI_Type_commit(&t);
        owned.emplace_back(t);
        types.push_back(t);
        counts.push_back(1);
    }
};

PeerTypes member_major_pieces(const Problem& prob, int nranks, int rank) {
    const Block mine = block_range(prob.n_members, nranks, rank);
    PeerTypes pt(nranks);
    for (int p = 0; p < nranks; ++p) {
        pt.add(mine.count, prob.state_size, Block{0, mine.count},
               block_range(prob.state_size, nranks, p));
    }
    return pt;
}

PeerTypes state_major_pieces(const Problem& prob, int nranks, int rank) {
    const Block my_slice = block_range(prob.state_size, nranks, rank);
    PeerTypes pt(nranks);
    for (int p = 0; p < nranks; ++p) {
        pt.add(prob.n_members, my_slice.count, block_range(prob.n_members, nranks, p),
               Block{0, my_slice.count});
    }
    return pt;
}

}  // namespace

void datatypes_to_state_major(const Problem& prob, std::span<const double> member_major,
                              std::span<double> state_major, std::vector<double>& /*work*/,
                              MPI_Comm comm, PhaseTimes& times) {
    const int rank = detail::comm_rank(comm);
    const int nranks = detail::comm_size(comm);
    detail::require_sizes(prob, nranks, rank, member_major.size(), state_major.size());

    const double t0 = MPI_Wtime();
    const PeerTypes send = member_major_pieces(prob, nranks, rank);
    const PeerTypes recv = state_major_pieces(prob, nranks, rank);
    const double t1 = MPI_Wtime();
    MPI_Alltoallw(member_major.data(), send.counts.data(), send.displs.data(), send.types.data(),
                  state_major.data(), recv.counts.data(), recv.displs.data(), recv.types.data(),
                  comm);
    const double t2 = MPI_Wtime();

    times.setup += t1 - t0;
    times.comm += t2 - t1;
}

void datatypes_to_member_major(const Problem& prob, std::span<const double> state_major,
                               std::span<double> member_major, std::vector<double>& /*work*/,
                               MPI_Comm comm, PhaseTimes& times) {
    const int rank = detail::comm_rank(comm);
    const int nranks = detail::comm_size(comm);
    detail::require_sizes(prob, nranks, rank, member_major.size(), state_major.size());

    const double t0 = MPI_Wtime();
    const PeerTypes send = state_major_pieces(prob, nranks, rank);
    const PeerTypes recv = member_major_pieces(prob, nranks, rank);
    const double t1 = MPI_Wtime();
    MPI_Alltoallw(state_major.data(), send.counts.data(), send.displs.data(), send.types.data(),
                  member_major.data(), recv.counts.data(), recv.displs.data(), recv.types.data(),
                  comm);
    const double t2 = MPI_Wtime();

    times.setup += t1 - t0;
    times.comm += t2 - t1;
}

}  // namespace et
