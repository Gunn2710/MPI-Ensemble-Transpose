#include "strategies.hpp"

namespace et {

namespace {

const Strategy registry[] = {
    {"A", "alltoallv", alltoallv_to_state_major, alltoallv_to_member_major},
    {"B", "isend-irecv", p2p_to_state_major, p2p_to_member_major},
    {"C", "subarray-alltoallw", datatypes_to_state_major, datatypes_to_member_major},
};

}  // namespace

std::span<const Strategy> all_strategies() { return registry; }

const Strategy* find_strategy(std::string_view id) {
    for (const auto& s : registry) {
        if (s.id == id) return &s;
    }
    return nullptr;
}

}  // namespace et
