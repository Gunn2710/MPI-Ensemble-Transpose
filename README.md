# MPI Ensemble Transpose Benchmark

A small hybrid C++/MPI + OpenMP benchmark that reproduces the "transpose" at the heart of ensemble data assimilation (as in NSF NCAR's DART): switching a set of ensemble members between two distributed layouts, and measuring which communication strategy scales best.

> Status: all three strategies, the timing harness and the plotting scripts work locally. Cluster runs are next.

## Background

An ensemble of N model states (each a vector of S doubles) is spread across P MPI ranks, and the layout switches between:

- **Member-major:** each rank holds complete copies of a few ensemble members.
- **State-major:** each rank holds a slice of the state vector across every member.

Switching layouts is an all-to-all exchange. This project builds it several ways and compares them.

## Language and parallel model

Written in modern C++ (C++20), built with `mpicxx`. MPI has no maintained C++ bindings (they were removed in MPI-3), so the code calls the standard C API and wraps it in small C++ helpers: RAII types that free communicators and datatypes automatically, `std::vector` for buffers instead of `malloc`, and `std::span` to pass views of them around.

It's a hybrid design: MPI ranks across nodes, and OpenMP threads inside each rank for the pack/unpack loops. MPI starts with `MPI_THREAD_FUNNELED`, so only the main thread makes MPI calls.

## Strategies

| ID | Approach | MPI calls |
| --- | --- | --- |
| A | Collective | `MPI_Alltoallv` + OpenMP pack/unpack |
| B | Point-to-point | `MPI_Isend` / `MPI_Irecv` + `MPI_Waitall`, same OpenMP pack/unpack as A |
| C | Derived datatypes | `MPI_Type_create_subarray` + `MPI_Alltoallw`; no manual pack/unpack (MPI does the layout work) |
| Stretch | Parallel IO | `MPI_File_read_all` vs `MPI_File_iread` overlapped with compute |

## Planned experiments

1. Strong scaling over P (single node and multi-node)
2. Message size sweep (S from ~1e4 to ~1e7 doubles)
3. Ensemble size sweep (N = 20, 40, 80)
4. Ranks x threads on a fixed core count (e.g. 128x1, 32x4, 8x16 per node)

Metrics: wall time (median of 10+ runs, max across ranks), effective bandwidth, pack/unpack vs communication time.

Bandwidth is `N * S * 8 bytes / total time`: the whole ensemble divided by the transpose time. It includes the part each rank keeps for itself, so it's a figure for comparing strategies, not a network measurement.

## Layout

```
src/        transpose implementations and benchmark driver (.cpp)
include/    shared headers (.hpp)
tests/      correctness tests (uneven N, S, P included)
scripts/    experiment sweeps (run_node.sh: one node, no scheduler)
analysis/   summarize.py (medians) and plot.py (figures) for bench CSVs
results/    summarized CSVs and plots
docs/       project scope and notes
```

## Build and run

Needs an MPI implementation and OpenMP. On macOS: `brew install open-mpi libomp`.

```
make                                    # build with mpicxx (C++20, OpenMP)
make test                               # tests at np = 1 3 4, threads = 1 3
make test TEST_NP="2 8" TEST_THREADS=4  # other rank/thread counts
OMP_NUM_THREADS=2 mpirun -np 4 build/hello
```

### Benchmark

```
OMP_NUM_THREADS=1 mpirun -np 4 build/bench --strategy A --N 20,40 --S 1e4,1e6 \
    --reps 10 --warmup 2 --out results/raw/local.csv
python3 analysis/summarize.py results/raw/local.csv
```

- `bench` writes one CSV row per timed repetition and direction (`to_state`, `to_member`). Each time is the max across ranks. Columns: `strategy,direction,nodes,ranks,threads,N,S,rep,total_s,setup_s,pack_s,comm_s,unpack_s,bytes,gbps`. `setup` is plan construction (A, B) or datatype creation (C).
- `--out` appends and writes the header only for a new file, so runs at different `-np` or thread counts can share one CSV. Without `--out` it writes to stdout.
- The first warmup of each config is checked for correctness, and the run aborts if the result is wrong.
- `summarize.py` prints the median per config (`--out` also saves it as CSV). It uses only the Python standard library.
- Plots (needs `matplotlib`). Each kind takes filters; if one is ambiguous, the script lists the values present:
  ```
  python3 analysis/plot.py scaling results/raw/*.csv --N 40 --S 1e6 --threads 1
  python3 analysis/plot.py size    results/raw/*.csv --N 40 --ranks 4 --threads 1
  python3 analysis/plot.py hybrid  results/raw/*.csv --N 40 --S 1e6 --cores 48
  python3 analysis/plot.py phases  results/raw/*.csv --N 40 --S 1e6 --ranks 4 --threads 1
  ```
  Figures go to `results/<kind>.png` unless you pass `--out`. Each strategy keeps the same color in every figure.
- `MPI_Wtime` has about 1 µs resolution on macOS, so configs that finish in tens of µs are noisy. Use S >= 1e5 for meaningful numbers.

### Single-node sweep

On one Linux node with Open MPI and no scheduler:

```
scripts/run_node.sh            # scaling, size and hybrid; or name one
CORES=32 S=1e6 scripts/run_node.sh hybrid
```

It writes `results/raw/<host>-<experiment>.csv` and pins each rank to its own block of whole cores, with ranks dealt round-robin across sockets (`--map-by socket:PE=<threads> --bind-to core`, `OMP_PLACES=cores`). It doesn't change kernel settings. For low-noise numbers, first turn off NUMA balancing (`sudo sysctl -w kernel.numa_balancing=0`) and set the `performance` CPU governor; on the CloudLab node this cut the spread between repetitions from about 60% to 5%. Multi-node Slurm scripts are not written yet.

## Roadmap

- [x] Data model + deterministic fill + correctness check
- [x] Strategy A (Alltoallv) + OpenMP pack/unpack
- [x] Strategy B (Isend/Irecv)
- [x] Strategy C (derived datatypes)
- [x] Timing harness and CSV output
- [x] Single-node sweep script (CloudLab)
- [ ] Multi-node Slurm scripts, cluster runs
- [x] Plotting scripts
- [ ] Findings from cluster runs
- [ ] Stretch: MPI-IO comparison

## Future work

Parked ideas go here (GPU layouts, AMReX grids, real DART integration).
