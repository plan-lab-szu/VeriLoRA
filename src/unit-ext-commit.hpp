#ifndef VERILORA_UNIT_EXT_COMMIT_HPP
#define VERILORA_UNIT_EXT_COMMIT_HPP

#include "unit-bls12-381.hpp"
#include "unit-format.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

// Magic headers for Stage S3 / S4 external commitment files.
extern const std::array<std::uint8_t, 8> kUnitBaseArchiveMagic;     // "VLUBASE\x01"
extern const std::array<std::uint8_t, 8> kUnitDatasetCommitMagic;   // "VLUDATA\x01"
extern const std::array<std::uint8_t, 8> kUnitDatasetCommitMagicV2; // "VLUDATA\x02"
extern const std::array<std::uint8_t, 8> kUnitAuditBundleMagic;     // "VLUBND\x01\x00"

// T3.4: One-time frozen base weight commitment archive (9*L + 3 tensors).
struct UnitBaseCommitArchive {
    bool witness_bound_blinders = false;
    std::uint32_t flags = kUnitFlagBlindedCommitments;
    std::uint16_t generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    std::uint32_t num_layers = 0;
    std::uint32_t hidden_dim = 0;
    std::uint32_t ffn_dim = 0;
    std::uint32_t num_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t vocab_size = 0;
    std::array<std::uint8_t, 32> model_digest{};
    std::string model_revision;
    // Order: [W_EMBED, W_GAMMA_FINAL, W_LM_HEAD,
    //         per-layer l=0..L-1: W_GAMMA1, W_GAMMA2, W_Q, W_K, W_V, W_O, W_UP, W_GATE, W_DOWN].
    std::vector<UnitTensorDecl> tensors;

    void validate(bool verify_points = true) const;
    std::vector<std::uint8_t> serialize() const;
    static UnitBaseCommitArchive deserialize(const std::uint8_t* data, std::size_t len);
    static UnitBaseCommitArchive deserialize_file(
        const std::string& path,
        std::array<std::uint8_t, 32>* sha256_out = nullptr);

    // Check that all 9*L + 3 frozen base weight commitments in `stmt` match this
    // archive point-for-point (throws ERR_EXT_BASE_MISMATCH on any mismatch).
    void verify_matches_statement(const UnitStatementV11& stmt,
                                  const std::array<std::uint8_t, 32>& archive_sha256) const;
};

// Expected metadata list of the 9*L + 3 base weight tensors for a model config.
std::vector<UnitTensorMeta> unit_expected_base_archive_metas(const UnitS2Config& cfg);

// T3.3 / S4: Public dataset commitment C_D (each row packs [tokens[0..S-1], targets[0..S-1]]).
// v1 ("VLUDATA\x01"): dataset_digest is unsalted canonical SHA-256.
// v2 ("VLUDATA\x02"): dataset_digest is keyed HMAC-SHA256(data_key, "VeriLoRA-DatasetId-v2|" || canonical).
struct UnitDatasetCommit {
    bool is_v2 = false;
    std::uint32_t flags = kUnitFlagBlindedCommitments;
    std::uint16_t generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    std::uint32_t num_samples = 0;
    std::uint32_t phys_rows = 0;
    std::uint32_t seq_len = 0;
    std::uint32_t vocab_size = 0;
    std::array<std::uint8_t, 32> dataset_digest{};
    std::vector<UnitG1Affine> row_commitments;

    void validate(bool verify_points = true) const;
    std::vector<std::uint8_t> serialize() const;
    static UnitDatasetCommit deserialize(const std::uint8_t* data, std::size_t len);
    static UnitDatasetCommit deserialize_file(
        const std::string& path,
        std::array<std::uint8_t, 32>* sha256_out = nullptr);
};

// Pure-CPU dataset commitment generator (v1 unblinded/blinded, and v2 keyed third-party hiding).
UnitDatasetCommit unit_commit_dataset_cpu(
    std::uint32_t num_samples,
    std::uint32_t seq_len,
    std::uint32_t vocab_size,
    const std::vector<std::uint32_t>& sample_tokens,
    const std::vector<std::uint32_t>& sample_targets,
    const std::string& blinding_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind);

UnitDatasetCommit unit_commit_dataset_v2_cpu(
    std::uint32_t num_samples,
    std::uint32_t seq_len,
    std::uint32_t vocab_size,
    const std::vector<std::uint32_t>& sample_tokens,
    const std::vector<std::uint32_t>& sample_targets,
    const std::string& data_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind);

// Keyed v2 dataset identifier: HMAC-SHA256(data_key, "VeriLoRA-DatasetId-v2|" || canonical_digest).
std::array<std::uint8_t, 32> unit_compute_dataset_id_v2(
    const std::string& data_key,
    const std::array<std::uint8_t, 32>& canonical_digest);

// Compute canonical dataset_digest = SHA256("VeriLoRA-Dataset-v1|" || u32(N) || u32(S) ||
// u32(V) || u32_le(tokens) || u32_le(targets)).
std::array<std::uint8_t, 32> unit_compute_dataset_digest(
    std::uint32_t num_samples,
    std::uint32_t seq_len,
    std::uint32_t vocab_size,
    const std::vector<std::uint32_t>& sample_tokens,
    const std::vector<std::uint32_t>& sample_targets);

// T3.2: Public per-unit commitment bundle published by the training side.
struct UnitAuditBundle {
    std::uint16_t generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    std::uint32_t num_layers = 0;
    std::uint32_t lora_rows_per_mat = 1;
    std::uint64_t step_id = 1;
    std::uint32_t unit_id = 0;
    std::uint64_t kappa = 1;
    std::array<std::uint8_t, 32> sigma_id{};
    std::array<std::uint8_t, 32> seal_chain_root{};
    std::vector<std::uint32_t> sample_indices;
    // Per-layer flattened arrays of length `num_layers * lora_rows_per_mat`.
    std::vector<UnitG1Affine> state_A;
    std::vector<UnitG1Affine> state_B;
    std::vector<UnitG1Affine> scaled_grad_A;
    std::vector<UnitG1Affine> scaled_grad_B;

    void validate(bool verify_points = true) const;
    std::vector<std::uint8_t> serialize() const;
    static UnitAuditBundle deserialize(const std::uint8_t* data, std::size_t len);
    static UnitAuditBundle deserialize_file(const std::string& path);

    // Enforce exact binding against `stmt`:
    // - metadata & sample_indices -> ERR_EXT_STATE_MISMATCH / ERR_EXT_DATA_MISMATCH
    // - stmt.LORA_A/B == state_A/B -> ERR_EXT_STATE_MISMATCH
    // - [kappa] stmt.LORA_DA/DB == scaled_grad_A/B -> ERR_EXT_GRAD_MISMATCH
    void verify_matches_statement(const UnitStatementV11& stmt) const;
};

// Optional external inputs passed to pure-CPU `verilora-verify-unit` when
// verifying a VLUNIT v1.2 proof with `kUnitFlagExternalBindings` set.
struct UnitExternalVerifyInputs {
    bool has_base = false;
    UnitBaseCommitArchive base_archive{};
    std::array<std::uint8_t, 32> base_archive_sha256{};

    bool has_dataset = false;
    UnitDatasetCommit dataset_commit{};
    std::array<std::uint8_t, 32> dataset_commit_sha256{};

    bool has_bundle = false;
    UnitAuditBundle audit_bundle{};

    void verify_all_against_statement(const UnitStatementV11& stmt) const;
};

}  // namespace verilora_unit

#endif
