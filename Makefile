NVCC ?= nvcc
ARCH ?= sm_80
OPT ?= -O2

CPP_STD := -std=c++14
NVCC_FLAGS := -arch=$(ARCH) $(CPP_STD) $(OPT) -Xcompiler "-Wno-unused-result"
INCLUDES := -Isrc

BUILD_DIR := build
TARGET := $(BUILD_DIR)/verilora-zk-training
GUARD_TARGET := $(BUILD_DIR)/test-random-vec-guard
BINDING_TARGET := $(BUILD_DIR)/test-transcript-binding
FORGERY_TARGET := $(BUILD_DIR)/test-sumcheck-forgery
TENSOR_BINDING_TARGET := $(BUILD_DIR)/test-tensor-binding
OPENING_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-opening
OPENING_FIXTURE_TARGET := $(BUILD_DIR)/write-opening-fixture
OPENING_FILE_OBJ := $(BUILD_DIR)/opening-file.o
LINEAR_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-linear
LINEAR_FIXTURE_TARGET := $(BUILD_DIR)/write-linear-fixture
HADAMARD_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-hadamard
HADAMARD_FIXTURE_TARGET := $(BUILD_DIR)/write-hadamard-fixture
HADAMARD_FILE_OBJ := $(BUILD_DIR)/hadamard-file.o
TRACE_REPLAY_TARGET := $(BUILD_DIR)/verilora-replay-transcript
TRACE_FIXTURE_TARGET := $(BUILD_DIR)/write-transcript-trace
LOOKUP_TERMINAL_TARGET := $(BUILD_DIR)/test-lookup-terminal
G1_COMMIT_TARGET := $(BUILD_DIR)/test-g1-commit
G1_COMMIT_OBJ := $(BUILD_DIR)/test-g1-commit.o
LOOKUP_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-lookup
LOOKUP_FIXTURE_TARGET := $(BUILD_DIR)/write-lookup-fixture
LOOKUP_FILE_OBJ := $(BUILD_DIR)/lookup-file.o
OPENING_TRACE_OBJ := $(BUILD_DIR)/opening-trace.o
.DEFAULT_GOAL := all

COMMON_NAMES := bls12-381 ioutils commitment fr-tensor g1-tensor proof \
                polynomial zkfc tlookup rescaling zk-relations verify-timing \
                proof-transcript multilinear-opening
COMMON_OBJS := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(COMMON_NAMES)))
TRAIN_OBJ := $(BUILD_DIR)/verilora-zk-training.o

$(TRAIN_OBJ): src/tlookup.cuh src/zk-relations.cuh
$(BUILD_DIR)/tlookup.o: src/tlookup.cuh
$(BUILD_DIR)/proof-transcript.o: src/sha256.hpp

$(OPENING_FILE_OBJ) $(HADAMARD_FILE_OBJ) $(LOOKUP_FILE_OBJ): src/proof-file-validation.cuh

.PHONY: all clean test check

all: $(TARGET)

$(TARGET): $(TRAIN_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(GUARD_TARGET): scripts/test-random-vec-guard.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(BINDING_TARGET): scripts/test-transcript-binding.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(FORGERY_TARGET): scripts/test-sumcheck-forgery.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(TENSOR_BINDING_TARGET): scripts/test-tensor-binding.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(OPENING_VERIFY_TARGET): src/verilora-verify-opening.cu $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(OPENING_FIXTURE_TARGET): scripts/write-opening-fixture.cu $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(LINEAR_VERIFY_TARGET): src/verilora-verify-linear.cu $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(LINEAR_FIXTURE_TARGET): scripts/write-linear-fixture.cu $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(HADAMARD_VERIFY_TARGET): src/verilora-verify-hadamard.cu $(HADAMARD_FILE_OBJ) $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(HADAMARD_FIXTURE_TARGET): scripts/write-hadamard-fixture.cu $(HADAMARD_FILE_OBJ) $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(TRACE_REPLAY_TARGET): src/verilora-replay-transcript.cu $(OPENING_TRACE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(TRACE_FIXTURE_TARGET): scripts/write-transcript-trace.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(LOOKUP_TERMINAL_TARGET): scripts/test-lookup-terminal.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(G1_COMMIT_OBJ): scripts/test-g1-commit.cu
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -dc $< -o $@

$(G1_COMMIT_TARGET): $(G1_COMMIT_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(LOOKUP_VERIFY_TARGET): src/verilora-verify-lookup.cu $(LOOKUP_FILE_OBJ) $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(LOOKUP_FIXTURE_TARGET): scripts/write-lookup-fixture.cu $(LOOKUP_FILE_OBJ) $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(BUILD_DIR)/%.o: src/%.cu
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -dc $< -o $@

test: $(TARGET)
	$(TARGET) 1 64

.PHONY: test-fs-guard
test-fs-guard: $(GUARD_TARGET)
	$(GUARD_TARGET)

.PHONY: test-fs-binding
test-fs-binding: $(BINDING_TARGET)
	$(BINDING_TARGET)

.PHONY: test-fs-forgery
test-fs-forgery: $(FORGERY_TARGET)
	$(FORGERY_TARGET)

.PHONY: test-fs-tensor-binding
test-fs-tensor-binding: $(TENSOR_BINDING_TARGET)
	$(TENSOR_BINDING_TARGET)

.PHONY: test-opening-file
test-opening-file: $(OPENING_VERIFY_TARGET) $(OPENING_FIXTURE_TARGET)
	python3 scripts/test-opening-file.py

.PHONY: test-linear-file
test-linear-file: $(LINEAR_VERIFY_TARGET) $(LINEAR_FIXTURE_TARGET)
	python3 scripts/test-linear-file.py

.PHONY: test-hadamard-file
test-hadamard-file: $(HADAMARD_VERIFY_TARGET) $(HADAMARD_FIXTURE_TARGET)
	python3 scripts/test-hadamard-file.py

.PHONY: test-transcript-trace
test-transcript-trace: $(TRACE_REPLAY_TARGET) $(TRACE_FIXTURE_TARGET)
	python3 scripts/test-transcript-trace.py

.PHONY: test-lookup-terminal
test-lookup-terminal: $(LOOKUP_TERMINAL_TARGET)
	$(LOOKUP_TERMINAL_TARGET)

.PHONY: test-g1-commit
test-g1-commit: $(G1_COMMIT_TARGET)
	$(G1_COMMIT_TARGET)

.PHONY: test-lookup-file
test-lookup-file: $(LOOKUP_VERIFY_TARGET) $(LOOKUP_FIXTURE_TARGET)
	python3 scripts/test-lookup-file.py

.PHONY: test-training-openings
test-training-openings: $(TRACE_REPLAY_TARGET)
	python3 scripts/test-training-opening-trace.py results/training-b1.trace

.PHONY: test-training-update
TRAINING_UPDATE_TRACE ?= results/training-b1-update.trace
test-training-update: $(TRACE_REPLAY_TARGET)
	python3 scripts/test-training-update-trace.py $(TRAINING_UPDATE_TRACE)

check:
	scripts/check-release.sh

clean:
	rm -rf $(BUILD_DIR)
