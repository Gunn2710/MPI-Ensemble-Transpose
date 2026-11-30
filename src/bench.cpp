// Benchmark driver: times each strategy in both directions and writes one CSV
// row per timed repetition.
//
//   OMP_NUM_THREADS=2 mpirun -np 4 build/bench --strategy A --N 20,40 --S 1e4,1e6 \
//       --reps 10 --warmup 2 --out results/raw/local.csv
//
// Each repetition is barrier -> transpose -> per-rank times. Rank 0 records the
// MAX across ranks of the total and of each phase, since the slowest rank sets
// the wall time. (Per-phase maxima can come from different ranks, so
// setup + pack + comm + unpack need not add up to total.)
//
// The first warmup repetition of every config is checked for correctness, and
// the run aborts if it is wrong. Benchmarking a broken transpose is useless.
//
// --out appends to the file and writes the header only if the file is new or
// empty, so separate mpirun calls (different -np) can share one CSV.

#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "data.hpp"
#include "strategies.hpp"

namespace {

struct Options {
    std::vector<const et::Strategy*> strategies;  // empty = all
    std::vector<std::size_t> n_members{20};
    std::vector<std::size_t> state_sizes{100000};
    int reps = 10;
    int warmup = 2;
    std::string out;  // empty = stdout
};

const char* const usage =
    "usage: bench [--strategy A,B] [--N 20,40] [--S 1e4,1e6] [--reps 10]\n"
    "             [--warmup 2] [--out file.csv]\n"
    "Lists are comma-separated; sizes accept integers or 1e6-style values.\n";

std::vector<std::string_view> split_commas(std::string_view s) {
    std::vector<std::string_view> parts;
    while (true) {
        const auto comma = s.find(',');
        parts.push_back(s.substr(0, comma));
        if (comma == std::string_view::npos) break;
        s.remove_prefix(comma + 1);
    }
    return parts;
}

// Accepts "1000", "1e6", "2.5e5". Rejects negatives and non-integers.
std::optional<std::size_t> parse_size(std::string_view s) {
    // strtod rather than std::from_chars: Apple's libc++ lacks the double overload.
    const std::string str(s);
    char* end = nullptr;
    const double v = std::strtod(str.c_str(), &end);
    if (str.empty() || end != str.c_str() + str.size()) return std::nullopt;
    if (v < 1.0 || v != std::floor(v) || v > 1e15) return std::nullopt;
    return static_cast<std::size_t>(v);
}

std::optional<int> parse_int(std::string_view s, int min_value) {
    int v = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || end != s.data() + s.size() || v < min_value) return std::nullopt;
    return v;
}

// Every rank parses the same argv, so every rank reaches the same verdict.
std::optional<Options> parse_args(int argc, char** argv, std::string& error) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            error = "";
            return std::nullopt;
        }
        if (i + 1 >= argc) {
            error = "missing value for " + std::string(flag);
            return std::nullopt;
        }
        const std::string_view value = argv[++i];

        if (flag == "--strategy") {
            for (auto id : split_commas(value)) {
                const et::Strategy* s = et::find_strategy(id);
                if (!s) {
                    error = "unknown strategy '" + std::string(id) + "'";
                    return std::nullopt;
                }
                opt.strategies.push_back(s);
            }
        } else if (flag == "--N" || flag == "--S") {
            auto& list = (flag == "--N") ? opt.n_members : opt.state_sizes;
            list.clear();
            for (auto part : split_commas(value)) {
                const auto v = parse_size(part);
                if (!v) {
                    error = "bad size '" + std::string(part) + "' for " + std::string(flag);
                    return std::nullopt;
                }
                list.push_back(*v);
            }
        } else if (flag == "--reps" || flag == "--warmup") {
            const auto v = parse_int(value, 1);  // warmup >= 1: the first one is verified
            if (!v) {
                error = "bad value for " + std::string(flag) + " (must be >= 1)";
                return std::nullopt;
            }
            (flag == "--reps" ? opt.reps : opt.warmup) = *v;
        } else if (flag == "--out") {
            opt.out = value;
        } else {
            error = "unknown flag " + std::string(flag);
            return std::nullopt;
        }
    }
    if (opt.strategies.empty()) {
        for (const auto& s : et::all_strategies()) opt.strategies.push_back(&s);
    }
    return opt;
}

// Number of distinct nodes (shared-memory domains) in the job.
int count_nodes(MPI_Comm comm) {
    MPI_Comm node_comm;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    int local_rank = 0;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);
    int is_leader = (local_rank == 0) ? 1 : 0;
    int nodes = 0;
    MPI_Allreduce(&is_leader, &nodes, 1, MPI_INT, MPI_SUM, comm);
    return nodes;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

const char* const csv_header =
    "strategy,direction,nodes,ranks,threads,N,S,rep,"
    "total_s,setup_s,pack_s,comm_s,unpack_s,bytes,gbps\n";

}  // namespace

int main(int argc, char** argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    const MPI_Comm comm = MPI_COMM_WORLD;
    int rank = 0;
    int nranks = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nranks);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) std::cerr << "MPI does not support MPI_THREAD_FUNNELED\n";
        MPI_Abort(comm, 1);
    }

    std::string error;
    const auto parsed = parse_args(argc, argv, error);
    if (!parsed) {
        if (rank == 0) {
            if (!error.empty()) std::cerr << "bench: " << error << "\n";
            std::cerr << usage;
        }
        MPI_Finalize();
        return error.empty() ? 0 : 2;
    }
    const Options& opt = *parsed;

    const int nodes = count_nodes(comm);
    const int nthreads = omp_get_max_threads();

    // Only rank 0 writes. Rows are buffered per config and flushed together.
    std::ofstream file;
    std::ostream* out = &std::cout;
    if (rank == 0) {
        bool need_header = true;
        if (!opt.out.empty()) {
            std::error_code ec;
            need_header = !std::filesystem::exists(opt.out, ec) ||
                          std::filesystem::file_size(opt.out, ec) == 0;
            file.open(opt.out, std::ios::app);
            if (!file) {
                std::cerr << "bench: cannot open " << opt.out << "\n";
                MPI_Abort(comm, 1);
            }
            out = &file;
        }
        if (need_header) *out << csv_header;
    }

    for (const et::Strategy* strat : opt.strategies) {
        for (const std::size_t N : opt.n_members) {
            for (const std::size_t S : opt.state_sizes) {
                const et::Problem prob{N, S};
                const auto mm = et::make_member_major(prob, nranks, rank);
                std::vector<double> sm(et::state_major_size(prob, nranks, rank));
                std::vector<double> back(mm.size());
                std::vector<double> work;

                const double bytes = static_cast<double>(N) * static_cast<double>(S) * 8.0;
                std::ostringstream rows;
                std::vector<double> totals[2];

                for (int rep = -opt.warmup; rep < opt.reps; ++rep) {
                    for (int dir = 0; dir < 2; ++dir) {
                        const bool forward = (dir == 0);
                        et::PhaseTimes t;
                        MPI_Barrier(comm);
                        const double t0 = MPI_Wtime();
                        if (forward) {
                            strat->to_state_major(prob, mm, sm, work, comm, t);
                        } else {
                            strat->to_member_major(prob, sm, back, work, comm, t);
                        }
                        const double total = MPI_Wtime() - t0;

                        if (rep == -opt.warmup) {
                            const std::size_t local_err =
                                forward ? et::count_state_major_errors(prob, nranks, rank, sm)
                                        : et::count_member_major_errors(prob, nranks, rank, back);
                            unsigned long long err = local_err, all_err = 0;
                            MPI_Allreduce(&err, &all_err, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm);
                            if (all_err != 0) {
                                if (rank == 0) {
                                    std::cerr << "bench: " << strat->id << " "
                                              << (forward ? "to_state" : "to_member")
                                              << " N=" << N << " S=" << S << " gave " << all_err
                                              << " wrong entries\n";
                                }
                                MPI_Abort(comm, 3);
                            }
                        }
                        if (rep < 0) continue;

                        const double local[5] = {total, t.setup, t.pack, t.comm, t.unpack};
                        double mx[5] = {};
                        MPI_Reduce(local, mx, 5, MPI_DOUBLE, MPI_MAX, 0, comm);
                        if (rank == 0) {
                            totals[dir].push_back(mx[0]);
                            rows << strat->id << ',' << (forward ? "to_state" : "to_member")
                                 << ',' << nodes << ',' << nranks << ',' << nthreads << ','
                                 << N << ',' << S << ',' << rep << std::setprecision(6)
                                 << std::scientific << ',' << mx[0] << ',' << mx[1] << ','
                                 << mx[2] << ',' << mx[3] << ',' << mx[4] << std::defaultfloat
                                 << std::setprecision(12) << ',' << bytes
                                 << std::setprecision(6) << ',' << bytes / mx[0] / 1e9 << '\n';
                        }
                    }
                }

                if (rank == 0) {
                    *out << rows.str() << std::flush;
                    std::cerr << strat->id << " N=" << N << " S=" << S << " ranks=" << nranks
                              << " threads=" << nthreads << "  median to_state "
                              << median(totals[0]) * 1e3 << " ms, to_member "
                              << median(totals[1]) * 1e3 << " ms\n";
                }
            }
        }
    }

    MPI_Finalize();
    return 0;
}
