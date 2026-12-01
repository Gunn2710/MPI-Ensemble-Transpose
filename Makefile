CXXFLAGS ?= -O2 -std=c++20 -Wall -Wextra -Wpedantic -Iinclude
BUILD    := build
MPIRUN   ?= mpirun
TEST_NP  ?= 1 3 4
TEST_THREADS ?= 1 3

# Default to the MPI wrapper. `make CXX=...` still overrides it; a plain `?=`
# would not, because make already defines CXX as the system c++.
ifeq ($(origin CXX),default)
CXX := mpicxx
endif

# OpenMP. Apple clang has no built-in -fopenmp, so on macOS use Homebrew's
# libomp (brew install libomp). Elsewhere (GCC, Cray, Intel) -fopenmp works.
ifeq ($(shell uname -s),Darwin)
LIBOMP      ?= $(shell brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)
OMP_CXXFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include
OMP_LDLIBS   := -L$(LIBOMP)/lib -lomp
else
OMP_CXXFLAGS := -fopenmp
OMP_LDLIBS   := -fopenmp
endif

# Keep the deprecated MPI C++ bindings out of the build (they warn under -Wextra).
MPI_CXXFLAGS := -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX
ALL_CXXFLAGS := $(CXXFLAGS) $(MPI_CXXFLAGS) $(OMP_CXXFLAGS)
LDLIBS       += $(OMP_LDLIBS)

# Shared code that every program links against.
LIB_SRCS := src/layout.cpp src/data.cpp src/strategies.cpp src/exchange.cpp \
            src/transpose_alltoallv.cpp src/transpose_p2p.cpp src/transpose_datatypes.cpp
LIB_OBJS := $(LIB_SRCS:src/%.cpp=$(BUILD)/%.o)
TESTS    := $(BUILD)/test_layout $(BUILD)/test_transpose

.PHONY: all clean test
all: $(BUILD)/hello $(BUILD)/bench $(TESTS)

# -MMD -MP writes .d files so editing a header rebuilds whatever includes it.
$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(ALL_CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/hello: src/hello.cpp | $(BUILD)
	$(CXX) $(ALL_CXXFLAGS) -MMD -MP $< -o $@ $(LDLIBS)

$(BUILD)/bench: src/bench.cpp $(LIB_OBJS) | $(BUILD)
	$(CXX) $(ALL_CXXFLAGS) -MMD -MP $(filter %.cpp %.o,$^) -o $@ $(LDLIBS)

$(BUILD)/test_%: tests/test_%.cpp $(LIB_OBJS) | $(BUILD)
	$(CXX) $(ALL_CXXFLAGS) -MMD -MP $(filter %.cpp %.o,$^) -o $@ $(LDLIBS)

$(BUILD):
	mkdir -p $@

# Run every test at each rank count x thread count; stop at the first failure.
test: $(TESTS)
	@for t in $(TESTS); do for np in $(TEST_NP); do for nt in $(TEST_THREADS); do \
		OMP_NUM_THREADS=$$nt $(MPIRUN) -np $$np $$t || exit 1; \
	done; done; done

clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/*.d)
