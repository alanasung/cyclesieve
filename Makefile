CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O3 -DNDEBUG -pthread -Wall -Wextra -Wpedantic
SANITIZE_FLAGS := -std=c++17 -O1 -g -pthread -Wall -Wextra -Wpedantic

BUILD := build
PYTHON := .venv/bin/python
LIB_SOURCES := cpp/src/graph.cpp cpp/src/motifs.cpp cpp/src/naive.cpp
APP_SOURCES := $(LIB_SOURCES) cpp/src/binary_io.cpp cpp/src/main.cpp
TEST_SOURCES := $(LIB_SOURCES) cpp/tests/test_motifs.cpp
HEADERS := $(wildcard cpp/src/*.hpp)

.PHONY: all venv test test-cpp test-py smoke reproduce clean

all: $(BUILD)/cyclesieve

venv: .venv/.installed

.venv/.installed: requirements.txt
	python3 -m venv .venv
	.venv/bin/pip install --quiet --no-cache-dir --no-compile --disable-pip-version-check -r requirements.txt
	touch $@

$(BUILD)/cyclesieve: $(APP_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Icpp/src $(APP_SOURCES) -o $@

$(BUILD)/test_motifs: $(TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -UNDEBUG -Icpp/src $(TEST_SOURCES) -o $@

$(BUILD)/test_motifs_tsan: $(TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(SANITIZE_FLAGS) -fsanitize=thread -Icpp/src $(TEST_SOURCES) -o $@

$(BUILD)/test_motifs_asan: $(TEST_SOURCES) $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(SANITIZE_FLAGS) -fsanitize=address,undefined -fno-sanitize-recover=all -Icpp/src $(TEST_SOURCES) -o $@

test-cpp: $(BUILD)/test_motifs $(BUILD)/test_motifs_tsan $(BUILD)/test_motifs_asan
	$(BUILD)/test_motifs
	$(BUILD)/test_motifs_asan
	TSAN_OPTIONS=halt_on_error=1 $(BUILD)/test_motifs_tsan

test-py: venv $(BUILD)/cyclesieve
	$(PYTHON) -m unittest discover -s tests -v

test: test-cpp test-py

smoke: venv $(BUILD)/cyclesieve
	$(PYTHON) -m cyclesieve.pipeline --mode smoke

reproduce: test
	$(PYTHON) -m cyclesieve.pipeline --mode full

clean:
	rm -rf $(BUILD) .venv results/smoke
