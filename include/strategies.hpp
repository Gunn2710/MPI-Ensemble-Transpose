// Registry of transpose strategies, shared by the tests and the benchmark.
// Adding a strategy = implement its two functions (transpose.hpp) and add one
// row in src/strategies.cpp.

#pragma once

#include <span>
#include <string_view>

#include "transpose.hpp"

namespace et {

using TransposeFn = void (*)(const Problem&, std::span<const double> in, std::span<double> out,
                             std::vector<double>& work, MPI_Comm comm, PhaseTimes& times);

struct Strategy {
    std::string_view id;    // short id used on the command line and in CSVs: "A"
    std::string_view name;  // descriptive: "alltoallv"
    TransposeFn to_state_major;
    TransposeFn to_member_major;
};

std::span<const Strategy> all_strategies();

// nullptr if no strategy has this id.
const Strategy* find_strategy(std::string_view id);

}  // namespace et
