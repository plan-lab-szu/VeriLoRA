NVCC ?= nvcc
CXX ?= g++
ARCH ?= sm_80
OPT ?= -O2

CPP_STD := -std=c++14
CPU_FLAGS := $(CPP_STD) $(OPT) -Wall -Wextra -pthread
NVCC_FLAGS := -arch=$(ARCH) $(CPP_STD) $(OPT) -Xcompiler "-Wno-unused-result -pthread"
INCLUDES := -Isrc

BUILD_DIR := build
TARGET := $(BUILD_DIR)/verilora-zk-training
GUARD_TARGET := $(BUILD_DIR)/test-random-vec-guard
BINDING_TARGET := $(BUILD_DIR)/test-transcript-binding
FORGERY_TARGET := $(BUILD_DIR)/test-sumcheck-forgery
TENSOR_BINDING_TARGET := $(BUILD_DIR)/test-tensor-binding
OPENING_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-opening
OPENING_VERIFY_OBJ := $(BUILD_DIR)/verilora-verify-opening.o
OPENING_FIXTURE_TARGET := $(BUILD_DIR)/write-opening-fixture
OPENING_FILE_OBJ := $(BUILD_DIR)/opening-file.o
LEGACY_CPU_OBJ := $(BUILD_DIR)/legacy-opening-cpu.o
LINEAR_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-linear
LINEAR_VERIFY_OBJ := $(BUILD_DIR)/verilora-verify-linear.o
LINEAR_FIXTURE_TARGET := $(BUILD_DIR)/write-linear-fixture
HADAMARD_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-hadamard
HADAMARD_VERIFY_OBJ := $(BUILD_DIR)/verilora-verify-hadamard.o
HADAMARD_FIXTURE_TARGET := $(BUILD_DIR)/write-hadamard-fixture
HADAMARD_FILE_OBJ := $(BUILD_DIR)/hadamard-file.o
TRACE_REPLAY_TARGET := $(BUILD_DIR)/verilora-replay-transcript
TRACE_REPLAY_OBJ := $(BUILD_DIR)/verilora-replay-transcript.o
TRACE_FIXTURE_TARGET := $(BUILD_DIR)/write-transcript-trace
LOOKUP_TERMINAL_TARGET := $(BUILD_DIR)/test-lookup-terminal
G1_COMMIT_TARGET := $(BUILD_DIR)/test-g1-commit
G1_COMMIT_OBJ := $(BUILD_DIR)/test-g1-commit.o
LOOKUP_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-lookup
LOOKUP_VERIFY_OBJ := $(BUILD_DIR)/verilora-verify-lookup.o
LOOKUP_FIXTURE_TARGET := $(BUILD_DIR)/write-lookup-fixture
LOOKUP_FILE_OBJ := $(BUILD_DIR)/lookup-file.o
OPENING_TRACE_OBJ := $(BUILD_DIR)/opening-trace.o
UNIT_CRYPTO_CPU_TARGET := $(BUILD_DIR)/test-unit-crypto-cpu
UNIT_ZK_CPU_TARGET := $(BUILD_DIR)/test-unit-zk-cpu
UNIT_FORMAT_CPU_TARGET := $(BUILD_DIR)/test-unit-format-cpu
UNIT_S2_CPU_TARGET := $(BUILD_DIR)/test-unit-s2-cpu
UNIT_IPA_GPU_TARGET := $(BUILD_DIR)/test-unit-ipa-gpu
UNIT_IPA_GPU_OBJ := $(BUILD_DIR)/test-unit-ipa-gpu.o
UNIT_REGISTRY_GPU_TARGET := $(BUILD_DIR)/test-unit-registry-gpu
UNIT_REGISTRY_GPU_OBJ := $(BUILD_DIR)/test-unit-registry-gpu.o
UNIT_RELATIONS_GPU_TARGET := $(BUILD_DIR)/test-unit-relations-gpu
UNIT_RELATIONS_GPU_OBJ := $(BUILD_DIR)/test-unit-relations-gpu.o
UNIT_PROVE_TARGET := $(BUILD_DIR)/verilora-prove-unit
UNIT_PROVE_OBJ := $(BUILD_DIR)/verilora-prove-unit.o
UNIT_COMMIT_BASE_TARGET := $(BUILD_DIR)/verilora-commit-base
UNIT_COMMIT_BASE_OBJ := $(BUILD_DIR)/verilora-commit-base.o
UNIT_VERIFY_TARGET := $(BUILD_DIR)/verilora-verify-unit
UNIT_COMMIT_EXT_TARGET := $(BUILD_DIR)/verilora-commit-ext
.DEFAULT_GOAL := all

UNIT_CPU_NAMES := unit-bls12-381 unit-transcript unit-prf unit-ipa unit-zk-primitives unit-format unit-ext-commit unit-lora-commit unit-schedule unit-s2-schedule unit-verifier-core unit-verifier-v13
UNIT_CPU_OBJS := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(UNIT_CPU_NAMES)))

COMMON_NAMES := bls12-381 ioutils commitment fr-tensor g1-tensor proof \
                polynomial zkfc tlookup rescaling zk-relations verify-timing \
                proof-transcript multilinear-opening safe-generators unit-ipa-gpu \
                unit-prover-registry unit-layer-driver unit-relation-prover \
                unit-s2-driver
COMMON_OBJS := $(addprefix $(BUILD_DIR)/,$(addsuffix .o,$(COMMON_NAMES))) $(LEGACY_CPU_OBJ) $(UNIT_CPU_OBJS)
TRAIN_OBJ := $(BUILD_DIR)/verilora-zk-training.o

$(TRAIN_OBJ): src/tlookup.cuh src/zk-relations.cuh
$(BUILD_DIR)/tlookup.o: src/tlookup.cuh src/unit-bls12-381.hpp
$(BUILD_DIR)/proof-transcript.o: src/sha256.hpp
$(BUILD_DIR)/fr-tensor.o $(UNIT_PROVE_OBJ) $(UNIT_IPA_GPU_OBJ): src/fr-tensor.cuh
$(BUILD_DIR)/unit-bls12-381.o $(BUILD_DIR)/unit-prf.o: src/unit-parallel.hpp
$(BUILD_DIR)/unit-bls12-381.o: src/unit-bls12-381.cpp src/unit-bls12-381.hpp src/sha256.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPP_STD) -O3 -funroll-loops -Wall -Wextra -pthread $(INCLUDES) -c src/unit-bls12-381.cpp -o $@
$(BUILD_DIR)/unit-transcript.o: src/unit-transcript.hpp src/unit-bls12-381.hpp src/sha256.hpp
$(BUILD_DIR)/unit-prf.o: src/unit-prf.hpp src/unit-bls12-381.hpp src/sha256.hpp
$(BUILD_DIR)/unit-ipa.o: src/unit-ipa.hpp src/unit-prf.hpp src/unit-transcript.hpp src/unit-bls12-381.hpp src/sha256.hpp
$(BUILD_DIR)/unit-zk-primitives.o: src/unit-zk-primitives.hpp src/unit-prf.hpp src/unit-transcript.hpp src/unit-bls12-381.hpp src/sha256.hpp
$(BUILD_DIR)/unit-format.o: src/unit-format.hpp src/unit-ipa.hpp src/unit-bls12-381.hpp src/sha256.hpp
$(BUILD_DIR)/unit-ext-commit.o: src/unit-ext-commit.hpp src/unit-format.hpp src/unit-prf.hpp src/unit-ipa.hpp src/unit-bls12-381.hpp src/sha256.hpp
$(BUILD_DIR)/unit-lora-commit.o: src/unit-lora-commit.hpp src/unit-format.hpp src/unit-prf.hpp src/unit-ipa.hpp src/unit-bls12-381.hpp
$(BUILD_DIR)/unit-schedule.o: src/unit-schedule.hpp src/unit-format.hpp src/unit-ipa.hpp src/unit-bls12-381.hpp
$(BUILD_DIR)/unit-s2-schedule.o: src/unit-schedule.hpp src/unit-format.hpp src/unit-ipa.hpp src/unit-bls12-381.hpp
$(BUILD_DIR)/unit-verifier-core.o: src/unit-verifier-core.hpp src/unit-zk-primitives.hpp src/unit-ext-commit.hpp src/unit-schedule.hpp src/unit-format.hpp src/unit-ipa.hpp src/unit-transcript.hpp src/unit-bls12-381.hpp
$(BUILD_DIR)/unit-verifier-v13.o: src/unit-verifier-v13.cpp src/unit-verifier-core.hpp src/unit-zk-primitives.hpp src/unit-ext-commit.hpp src/unit-schedule.hpp src/unit-format.hpp src/unit-ipa.hpp src/unit-transcript.hpp src/unit-bls12-381.hpp
$(LEGACY_CPU_OBJ): src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp src/unit-ipa.hpp src/sha256.hpp
$(BUILD_DIR)/safe-generators.o: src/safe-generators.cuh src/unit-bls12-381.hpp
$(BUILD_DIR)/unit-ipa-gpu.o: src/unit-ipa-gpu.cuh src/safe-generators.cuh src/unit-ipa.hpp
$(BUILD_DIR)/unit-prover-registry.o: src/unit-prover-registry.cuh src/unit-format.hpp src/unit-schedule.hpp src/unit-transcript.hpp src/unit-ipa-gpu.cuh src/safe-generators.cuh
$(BUILD_DIR)/unit-layer-driver.o: src/unit-layer-driver.cuh src/unit-prover-registry.cuh src/unit-format.hpp src/unit-schedule.hpp src/unit-transcript.hpp src/safe-generators.cuh
$(BUILD_DIR)/unit-relation-prover.o: src/unit-relation-prover.cuh src/unit-zk-primitives.hpp src/unit-timing.hpp src/unit-layer-driver.cuh src/unit-prover-registry.cuh src/unit-format.hpp src/unit-schedule.hpp src/unit-transcript.hpp src/unit-ipa-gpu.cuh src/safe-generators.cuh
$(BUILD_DIR)/unit-s2-driver.o: src/unit-s2-driver.cuh src/unit-zk-primitives.hpp src/unit-timing.hpp src/unit-ext-commit.hpp src/unit-prf.hpp src/unit-relation-prover.cuh src/unit-prover-registry.cuh src/unit-format.hpp src/unit-schedule.hpp src/unit-transcript.hpp src/unit-ipa-gpu.cuh src/safe-generators.cuh
$(UNIT_PROVE_OBJ): src/unit-s2-driver.cuh src/unit-timing.hpp src/unit-ext-commit.hpp src/unit-prf.hpp src/unit-relation-prover.cuh src/unit-layer-driver.cuh src/unit-prover-registry.cuh src/unit-format.hpp src/unit-schedule.hpp src/unit-transcript.hpp src/unit-ipa-gpu.cuh src/safe-generators.cuh
$(UNIT_COMMIT_BASE_OBJ): src/verilora-commit-base.cu src/unit-s2-driver.cuh src/unit-ext-commit.hpp src/unit-prf.hpp src/unit-prover-registry.cuh src/unit-format.hpp
$(BUILD_DIR)/commitment.o: src/commitment.cuh src/safe-generators.cuh
$(BUILD_DIR)/g1-tensor.o: src/g1-tensor.cuh src/proof-file-validation.cuh src/unit-bls12-381.hpp
$(BUILD_DIR)/multilinear-opening.o: src/multilinear-opening.cuh src/legacy-opening-cpu.hpp src/proof-file-validation.cuh src/unit-bls12-381.hpp
$(OPENING_TRACE_OBJ): src/opening-trace.cu src/opening-trace.cuh src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -x c++ -c src/opening-trace.cu -o $@
$(OPENING_VERIFY_OBJ): src/verilora-verify-opening.cu src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -x c++ -c src/verilora-verify-opening.cu -o $@
$(LINEAR_VERIFY_OBJ): src/verilora-verify-linear.cu src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -x c++ -c src/verilora-verify-linear.cu -o $@
$(HADAMARD_VERIFY_OBJ): src/verilora-verify-hadamard.cu src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -x c++ -c src/verilora-verify-hadamard.cu -o $@
$(LOOKUP_VERIFY_OBJ): src/verilora-verify-lookup.cu src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp src/unit-ipa.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -x c++ -c src/verilora-verify-lookup.cu -o $@
$(TRACE_REPLAY_OBJ): src/verilora-replay-transcript.cu src/opening-trace.cuh src/legacy-opening-cpu.hpp src/unit-bls12-381.hpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -x c++ -c src/verilora-replay-transcript.cu -o $@
$(OPENING_FILE_OBJ) $(HADAMARD_FILE_OBJ) $(LOOKUP_FILE_OBJ): src/proof-file-validation.cuh src/unit-bls12-381.hpp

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

$(OPENING_VERIFY_TARGET): $(OPENING_VERIFY_OBJ) $(LEGACY_CPU_OBJ) $(UNIT_CPU_OBJS)
	$(CXX) $(CPU_FLAGS) $^ -o $@

$(OPENING_FIXTURE_TARGET): scripts/write-opening-fixture.cu $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(LINEAR_VERIFY_TARGET): $(LINEAR_VERIFY_OBJ) $(LEGACY_CPU_OBJ) $(UNIT_CPU_OBJS)
	$(CXX) $(CPU_FLAGS) $^ -o $@

$(LINEAR_FIXTURE_TARGET): scripts/write-linear-fixture.cu $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(HADAMARD_VERIFY_TARGET): $(HADAMARD_VERIFY_OBJ) $(LEGACY_CPU_OBJ) $(UNIT_CPU_OBJS)
	$(CXX) $(CPU_FLAGS) $^ -o $@

$(HADAMARD_FIXTURE_TARGET): scripts/write-hadamard-fixture.cu $(HADAMARD_FILE_OBJ) $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(TRACE_REPLAY_TARGET): $(TRACE_REPLAY_OBJ) $(OPENING_TRACE_OBJ) $(LEGACY_CPU_OBJ) $(UNIT_CPU_OBJS)
	$(CXX) $(CPU_FLAGS) $^ -o $@

$(TRACE_FIXTURE_TARGET): scripts/write-transcript-trace.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(LOOKUP_TERMINAL_TARGET): scripts/test-lookup-terminal.cu $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(G1_COMMIT_OBJ): scripts/test-g1-commit.cu
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -dc $< -o $@

$(G1_COMMIT_TARGET): $(G1_COMMIT_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(LOOKUP_VERIFY_TARGET): $(LOOKUP_VERIFY_OBJ) $(LEGACY_CPU_OBJ) $(UNIT_CPU_OBJS)
	$(CXX) $(CPU_FLAGS) $^ -o $@

$(LOOKUP_FIXTURE_TARGET): scripts/write-lookup-fixture.cu $(LOOKUP_FILE_OBJ) $(OPENING_FILE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) $^ -o $@

$(UNIT_CRYPTO_CPU_TARGET): scripts/test-unit-crypto-cpu.cpp $(UNIT_CPU_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) $^ -o $@

$(UNIT_ZK_CPU_TARGET): scripts/test-unit-zk-cpu.cpp $(UNIT_CPU_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) $^ -o $@

$(UNIT_FORMAT_CPU_TARGET): scripts/test-unit-format-cpu.cpp $(UNIT_CPU_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) $^ -o $@

$(UNIT_S2_CPU_TARGET): scripts/test-unit-s2-cpu.cpp $(UNIT_CPU_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) $^ -o $@

$(UNIT_IPA_GPU_OBJ): scripts/test-unit-ipa-gpu.cu src/unit-s2-driver.cuh src/unit-prf.hpp src/safe-generators.cuh src/unit-ipa-gpu.cuh src/unit-ipa.hpp src/proof-file-validation.cuh src/multilinear-opening.cuh
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -dc $< -o $@

$(UNIT_IPA_GPU_TARGET): $(UNIT_IPA_GPU_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(UNIT_REGISTRY_GPU_OBJ): scripts/test-unit-registry-gpu.cu src/unit-layer-driver.cuh src/unit-prover-registry.cuh src/unit-schedule.hpp src/unit-format.hpp src/unit-ipa-gpu.cuh src/safe-generators.cuh
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -dc $< -o $@

$(UNIT_REGISTRY_GPU_TARGET): $(UNIT_REGISTRY_GPU_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(UNIT_RELATIONS_GPU_OBJ): scripts/test-unit-relations-gpu.cu src/unit-relation-prover.cuh src/unit-verifier-core.hpp src/unit-layer-driver.cuh src/unit-prover-registry.cuh src/unit-schedule.hpp src/unit-format.hpp src/unit-ipa-gpu.cuh src/safe-generators.cuh
	@mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(INCLUDES) -dc $< -o $@

$(UNIT_RELATIONS_GPU_TARGET): $(UNIT_RELATIONS_GPU_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(UNIT_PROVE_TARGET): $(UNIT_PROVE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(UNIT_COMMIT_BASE_TARGET): $(UNIT_COMMIT_BASE_OBJ) $(COMMON_OBJS)
	$(NVCC) $(NVCC_FLAGS) $^ -o $@

$(UNIT_VERIFY_TARGET): src/verilora-verify-unit.cpp src/unit-verifier-core.hpp src/unit-format.hpp src/unit-bls12-381.hpp $(UNIT_CPU_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) src/verilora-verify-unit.cpp $(UNIT_CPU_OBJS) -o $@

$(UNIT_COMMIT_EXT_TARGET): src/verilora-commit-ext.cpp src/unit-lora-commit.hpp src/unit-ext-commit.hpp src/unit-format.hpp src/unit-prf.hpp src/unit-bls12-381.hpp $(UNIT_CPU_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) src/verilora-commit-ext.cpp $(UNIT_CPU_OBJS) -o $@

$(BUILD_DIR)/%.o: src/%.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CPU_FLAGS) $(INCLUDES) -c $< -o $@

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

.PHONY: test-unit-crypto-cpu
test-unit-crypto-cpu: $(UNIT_CRYPTO_CPU_TARGET)
	$(UNIT_CRYPTO_CPU_TARGET)

.PHONY: test-unit-format-cpu
test-unit-format-cpu: $(UNIT_FORMAT_CPU_TARGET)
	$(UNIT_FORMAT_CPU_TARGET)

.PHONY: test-unit-s2-cpu
test-unit-s2-cpu: $(UNIT_S2_CPU_TARGET)
	$(UNIT_S2_CPU_TARGET)

.PHONY: test-unit-zk-cpu
test-unit-zk-cpu: $(UNIT_ZK_CPU_TARGET)
	$(UNIT_ZK_CPU_TARGET)

.PHONY: test-unit-ext-e2e
test-unit-ext-e2e: $(UNIT_PROVE_TARGET) $(UNIT_VERIFY_TARGET) $(UNIT_COMMIT_BASE_TARGET) $(UNIT_COMMIT_EXT_TARGET)
	python3 scripts/test-unit-ext-e2e.py --work-dir $(BUILD_DIR)/unit-ext-e2e --build-dir $(BUILD_DIR)

.PHONY: test-unit-state-rescale-e2e
test-unit-state-rescale-e2e: $(UNIT_PROVE_TARGET) $(UNIT_VERIFY_TARGET) $(UNIT_COMMIT_BASE_TARGET) $(UNIT_COMMIT_EXT_TARGET)
	python3 scripts/test-unit-ext-e2e.py --work-dir $(BUILD_DIR)/unit-state-rescale-e2e --build-dir $(BUILD_DIR) --state-shift 16

.PHONY: test-unit-ipa-gpu
test-unit-ipa-gpu: $(UNIT_IPA_GPU_TARGET)
	$(UNIT_IPA_GPU_TARGET)

.PHONY: test-unit-relations-gpu
test-unit-relations-gpu: $(UNIT_RELATIONS_GPU_TARGET)
	$(UNIT_RELATIONS_GPU_TARGET)

.PHONY: test-unit-registry-gpu
test-unit-registry-gpu: $(UNIT_REGISTRY_GPU_TARGET)
	$(UNIT_REGISTRY_GPU_TARGET)

.PHONY: test-unit-verify-cli
UNIT_VERIFY_STMT ?= results/unit-b1.vlustm
UNIT_VERIFY_PROOF ?= results/unit-b1.vluprf
test-unit-verify-cli: $(UNIT_VERIFY_TARGET)
	CUDA_VISIBLE_DEVICES="" python3 scripts/test-unit-verify-cli.py --verifier $(UNIT_VERIFY_TARGET) --statement $(UNIT_VERIFY_STMT) --proof $(UNIT_VERIFY_PROOF)

.PHONY: test-unit-proof-tamper
test-unit-proof-tamper: $(UNIT_VERIFY_TARGET)
	CUDA_VISIBLE_DEVICES="" python3 scripts/test-unit-proof-tamper.py --verifier $(UNIT_VERIFY_TARGET) --statement $(UNIT_VERIFY_STMT) --proof $(UNIT_VERIFY_PROOF)

check:
	scripts/check-release.sh

clean:
	rm -rf $(BUILD_DIR)
