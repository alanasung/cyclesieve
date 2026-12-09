CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -pthread -Wall -Wextra -Wpedantic
SANITIZE_FLAGS := -std=c++17 -O1 -g -pthread -Wall -Wextra -Wpedantic

BUILD := build
PYTHON := .venv/bin/python
LIB_SOURCES := cpp/src/graph.cpp cpp/src/motifs.cpp cpp/src/naive.cpp
APP_SOURCES := $(LIB_SOURCES) cpp/src/binary_io.cpp cpp/src/main.cpp
TEST_SOURCES := $(LIB_SOURCES) cpp/tests/test_motifs.cpp
AGG_SOURCES := cpp/src/aggregate.cpp
AGG_TEST_SOURCES := $(AGG_SOURCES) cpp/tests/test_aggregate.cpp
HEADERS := $(wildcard cpp/src/*.hpp)
SHLIB_EXT := $(if $(filter Darwin,$(shell uname -s)),dylib,so)
AGG_LIB := $(BUILD)/libcsaggregate.$(SHLIB_EXT)

.PHONY: all venv test test-cpp test-py smoke reproduce elliptic aggregation-benchmark clean

all: $(BUILD)/cyclesieve $(AGG_LIB)

venv: .venv/.installed

.venv/.installed: requirements.txt
	python3 -m venv .venv
	.venv/bin/pip install --quiet --no-cache-dir --no-compile --disable-pip-version-check -r requirements.txt
	touch $@

$(BUILD)/cyclesieve: $(APP_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Icpp/src $(APP_SOURCES) -o $@

$(AGG_LIB): $(AGG_SOURCES) cpp/src/aggregate_capi.cpp $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -fPIC -shared -Icpp/src $(AGG_SOURCES) cpp/src/aggregate_capi.cpp -o $@

$(BUILD)/test_aggregate: $(AGG_TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -UNDEBUG -Icpp/src $(AGG_TEST_SOURCES) -o $@

$(BUILD)/test_aggregate_tsan: $(AGG_TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(SANITIZE_FLAGS) -fsanitize=thread -Icpp/src $(AGG_TEST_SOURCES) -o $@

$(BUILD)/test_aggregate_asan: $(AGG_TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(SANITIZE_FLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -Icpp/src $(AGG_TEST_SOURCES) -o $@

$(BUILD)/test_motifs: $(TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -UNDEBUG -Icpp/src $(TEST_SOURCES) -o $@

$(BUILD)/test_motifs_tsan: $(TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(SANITIZE_FLAGS) -fsanitize=thread -Icpp/src $(TEST_SOURCES) -o $@

$(BUILD)/test_motifs_asan: $(TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(SANITIZE_FLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -Icpp/src $(TEST_SOURCES) -o $@

test-cpp: $(BUILD)/test_motifs $(BUILD)/test_motifs_tsan $(BUILD)/test_motifs_asan \
          $(BUILD)/test_aggregate $(BUILD)/test_aggregate_tsan $(BUILD)/test_aggregate_asan
	$(BUILD)/test_motifs
	$(BUILD)/test_motifs_asan
	TSAN_OPTIONS=halt_on_error=1 $(BUILD)/test_motifs_tsan
	$(BUILD)/test_aggregate
	$(BUILD)/test_aggregate_asan
	TSAN_OPTIONS=halt_on_error=1 $(BUILD)/test_aggregate_tsan

test-py: venv $(BUILD)/cyclesieve $(AGG_LIB)
	$(PYTHON) -m unittest discover -s tests -v

test: test-cpp test-py

smoke: venv $(BUILD)/cyclesieve
	$(PYTHON) -m cyclesieve.pipeline --mode smoke

reproduce: test
	$(PYTHON) -m cyclesieve.pipeline --mode full

elliptic: venv $(AGG_LIB)
	$(PYTHON) -m cyclesieve.elliptic
	$(PYTHON) -m cyclesieve.report

aggregation-benchmark: venv $(AGG_LIB)
	$(PYTHON) -m cyclesieve.aggregation_benchmark
	$(PYTHON) -m cyclesieve.report

clean:
	rm -rf $(BUILD) .venv results/smoke
