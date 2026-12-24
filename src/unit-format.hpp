#ifndef VERILORA_UNIT_FORMAT_HPP
#define VERILORA_UNIT_FORMAT_HPP

#include "unit-bls12-381.hpp"
#include "unit-ipa.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace verilora_unit {

// Frozen VLUNIT v1.0 binary magic headers (docs/UNIT_PROOF_FORMAT.md Sections 4 & 6).
extern const std::array<std::uint8_t, 8> kUnitStatementMagic;  // "VLUSTM\x01\x00"
extern const std::array<std::uint8_t, 8> kUnitProofMagic;      // "VLUPRF\x01\x00"
extern const std::array<std::uint8_t, 8> kUnitEofMagic;        // "VLUEOF\x01\x00"

// VLUNIT v1.1 binary magic headers (docs/UNIT_PROOF_FORMAT_V1_1.md Sections 1 & 2).
extern const std::array<std::uint8_t, 8> kUnitStatementMagicV11;  // "VLUSTM\x01\x01"
extern const std::array<std::uint8_t, 8> kUnitProofMagicV11;      // "VLUPRF\x01\x01"
extern const std::array<std::uint8_t, 8> kUnitEofMagicV11;        // "VLUEOF\x01\x01"

// VLUNIT v1.2 binary magic headers (docs/UNIT_PROOF_FORMAT_V1_2.md Section 1).
extern const std::array<std::uint8_t, 8> kUnitStatementMagicV12;  // "VLUSTM\x01\x02"
extern const std::array<std::uint8_t, 8> kUnitProofMagicV12;      // "VLUPRF\x01\x02"
extern const std::array<std::uint8_t, 8> kUnitEofMagicV12;        // "VLUEOF\x01\x02"

// VLUNIT v1.3 binary magic headers (docs/UNIT_PROOF_FORMAT_V1_3.md Section 1).
extern const std::array<std::uint8_t, 8> kUnitStatementMagicV13;  // "VLUSTM\x01\x03"
extern const std::array<std::uint8_t, 8> kUnitProofMagicV13;      // "VLUPRF\x01\x03"
extern const std::array<std::uint8_t, 8> kUnitEofMagicV13;        // "VLUEOF\x01\x03"

// Frozen S1 parameter constants (Section 4.1) & v1.2 / v1.3 capability flags.
constexpr std::uint32_t kUnitFlagsV1 = 0U;
constexpr std::uint32_t kUnitFlagBlindedCommitments = 0x00000001U;
constexpr std::uint32_t kUnitFlagExternalBindings = 0x00000002U;
constexpr std::uint32_t kUnitFlagZkMasked = 0x00000004U;
constexpr std::uint32_t kUnitFlagVocabSharded2 = 0x00000008U;
// v1.3 only: boundary LORA_A/LORA_B hold the Q(16+e) state S; the circuit uses
// centered_div(S, 2^e) (statement carries u32 state_shift e in [1,16]).
constexpr std::uint32_t kUnitFlagStateRescale = 0x00000010U;
constexpr std::uint32_t kUnitMaxStateShift = 16U;
constexpr std::uint32_t kUnitVocabShard0Rows = 16384U;
constexpr std::uint16_t kUnitScopeSingleLayer = 1U;
constexpr std::uint16_t kUnitScopeMultiLayer = 2U;
constexpr std::uint16_t kUnitLayerGlobal = 0xFFFFU;
constexpr std::uint32_t kUnitScopeFlagSynthWeights = 1U;
constexpr std::uint32_t kUnitS1NumLayers = 1U;
constexpr std::uint32_t kUnitS1SeqLen = 64U;
constexpr std::uint32_t kUnitS1HiddenDim = 4096U;
constexpr std::uint32_t kUnitS1FfnDim = 11008U;
constexpr std::uint32_t kUnitS1NumHeads = 32U;
constexpr std::uint32_t kUnitS1HeadDim = 128U;
constexpr std::uint32_t kUnitS1LoraRank = 8U;
constexpr std::uint32_t kUnitS1VocabSize = 0U;
constexpr std::uint32_t kUnitS1NumericSpecVersion = 0U;
constexpr std::uint32_t kUnitS2NumericSpecVersion = 1U;
constexpr std::uint32_t kUnitS1FixedPointQ = 65536U;
constexpr std::uint32_t kUnitS2ProbScaleP = 1048576U;
constexpr std::uint32_t kUnitS2RopeThetaNum = 10000U;
constexpr std::uint32_t kUnitS2MaxLayers = 64U;
constexpr std::uint64_t kUnitS1RmsEpsDenRaw = 175921860ULL;
constexpr std::uint32_t kUnitS1AttnScale = 5793U;
constexpr std::uint32_t kUnitS1BoundaryCount = 17U;
constexpr std::uint32_t kUnitMaxModelRevisionLen = 128U;
constexpr std::uint32_t kUnitMaxRecordCount = 1048576U;

// Frozen boundary role IDs (Section 4.3).
enum UnitRoleId : std::uint16_t {
    kRoleWGamma1 = 0x0001U,
    kRoleWGamma2 = 0x0002U,
    kRoleWQ = 0x0003U,
    kRoleWK = 0x0004U,
    kRoleWV = 0x0005U,
    kRoleWO = 0x0006U,
    kRoleWUp = 0x0007U,
    kRoleWGate = 0x0008U,
    kRoleWDown = 0x0009U,
    kRoleLoraA = 0x0010U,
    kRoleLoraB = 0x0011U,
    kRoleLayerInputX = 0x0020U,
    kRoleLayerOutputY = 0x0021U,
    kRoleUpstreamGradDY = 0x0022U,
    kRoleDownstreamGradDX = 0x0023U,
    kRoleLoraDA = 0x0030U,
    kRoleLoraDB = 0x0031U,

    // VLUNIT v1.1 multi-layer boundary role IDs (docs/UNIT_PROOF_FORMAT_V1_1.md Section 2.1).
    kRoleWEmbed = 0x0040U,
    kRoleWGammaFinal = 0x0041U,
    kRoleWLmHead = 0x0042U,
    kRoleBoundaryH = 0x0043U,
    kRoleBoundaryGH = 0x0044U,
    kRoleLossMean = 0x0045U,

    // VLUNIT v1.3 ZK private index & 2-shard vocab boundary role IDs.
    kRoleOneHotTokens = 0x0046U,
    kRoleOneHotTargets = 0x0047U,
    kRoleWEmbedShard1 = 0x0048U,
    kRoleWLmHeadShard1 = 0x0049U,

    // Intermediate role IDs (Section 8.1).
    kRoleRaw = 0x1001U,
    kRoleAct = 0x1002U,
    kRoleRem = 0x1003U,
    kRoleLimbs = 0x1004U,
    kRoleMult = 0x1005U,
    kRoleRmsAux = 0x1006U,
    kRoleRopeAux = 0x1007U,
    kRoleSoftmaxAux = 0x1008U,
    kRoleGradAux = 0x1009U,
};

// Boundary tensor IDs 0..16 (Section 4.3).
enum UnitBoundaryTid : std::uint32_t {
    kTidWGamma1 = 0U,
    kTidWGamma2 = 1U,
    kTidWQ = 2U,
    kTidWK = 3U,
    kTidWV = 4U,
    kTidWO = 5U,
    kTidWUp = 6U,
    kTidWGate = 7U,
    kTidWDown = 8U,
    kTidLoraA = 9U,
    kTidLoraB = 10U,
    kTidLayerInputX = 11U,
    kTidLayerOutputY = 12U,
    kTidUpstreamGradDY = 13U,
    kTidDownstreamGradDX = 14U,
    kTidLoraDA = 15U,
    kTidLoraDB = 16U,
};

// Public local-MLE sentinel tensor IDs (Section 5.1).
constexpr std::uint32_t kPublicSentinelMin = 0xFFFF0000U;
enum UnitPublicSentinel : std::uint32_t {
    kPubZero = 0xFFFF0001U,
    kPubOnes = 0xFFFF0002U,
    kPubOnesS = 0xFFFF0003U,
    kPubCausalMask = 0xFFFF0004U,
    kPubRopeCos = 0xFFFF0005U,
    kPubRopeSinFwd = 0xFFFF0006U,
    kPubRopeSinInv = 0xFFFF0007U,
    kPubRmsTarget = 0xFFFF0008U,

    // VLUNIT v1.1 public sentinels (docs/UNIT_PROOF_FORMAT_V1_1.md Section 3.3).
    kPubOneHotTargets = 0xFFFF0009U,
    kPubOnesV = 0xFFFF000AU,
    kPubOnesT = 0xFFFF000BU,
    kPubVocabMask = 0xFFFF000CU,
    kPubOneCol0 = 0xFFFF000DU,
    kPubOnesTCol0 = 0xFFFF000EU,
    // VLUNIT v1.3 public column-index vector [0, 1, ..., V-1] (0-padded to V_p).
    kPubColIndexV = 0xFFFF000FU,
};

// TensorView modes & flags (Section 5.1 + v1.3 Section 2.4).
enum UnitViewMode : std::uint8_t {
    kViewDirect = 0U,
    kViewRowBroadcast = 1U,
    kViewColBroadcast = 2U,
    kViewConstPad = 3U,
    kViewHeadSlice = 4U,
    kViewBhsSlice = 5U,
    kViewRowSelect = 6U,
    kViewColSelect = 7U,
};
constexpr std::uint8_t kViewFlagTranspose = 0x01U;

// Frozen public nonlinear table IDs (v1.0 Section 5.2 + v1.1 NUMERIC_SPEC Section 2).
enum UnitPublicTableId : std::uint16_t {
    kTableExp = 1U,
    kTableSilu = 2U,
    kTableSiluGrad = 3U,

    // Stage S2 (VLUNIT v1.1) public lookup tables (table_id = 4..12, all table_low = 0).
    kTableExpLo4096 = 4U,
    kTableExpHi4096 = 5U,
    kTableExpHi16384 = 6U,
    kTableSiluMid128 = 7U,
    kTableSiluGradMid128 = 8U,
    kTableSiluHessMid128 = 9U,
    kTableLogExp16 = 10U,
    kTableLogMantMid32768 = 11U,
    kTablePow2_16 = 12U,
};

// Record types (v1.0 Section 6.3 + v1.1 Section 3).
enum UnitRecordType : std::uint16_t {
    kRecCommitTensor = 0x01U,
    kRecOpening = 0x02U,
    kRecAffineEqual = 0x03U,
    kRecTranspose = 0x04U,
    kRecRopePairPerm = 0x05U,
    kRecHadamard = 0x06U,
    kRecMatmul = 0x07U,
    kRecLookupRange = 0x08U,
    kRecLookupMapping = 0x09U,
    kRecRescale = 0x0AU,
    kRecLayerBoundary = 0x0BU,
    kRecMaskZero = 0x0CU,
    kRecEmbedRowSelect = 0x0DU,
    kRecDatasetRowSelect = 0x0EU,
};

// Low-level little-endian binary writer/reader with fail-closed error codes.
class UnitByteWriter {
   public:
    std::vector<std::uint8_t> buf;

    void write_bytes(const void* data, std::size_t len);
    void write_u8(std::uint8_t v);
    void write_u16(std::uint16_t v);
    void write_u32(std::uint32_t v);
    void write_i32(std::int32_t v);
    void write_u64(std::uint64_t v);
    void write_i64(std::int64_t v);
    void write_len_bytes(const std::vector<std::uint8_t>& bytes, std::uint32_t max_len);
    void write_len_string(const std::string& text, std::uint32_t max_len);
    void write_fr(const UnitFr& v);
    void write_g1(const UnitG1Affine& pt);
    void write_g1_batch(const std::vector<UnitG1Affine>& points);
};

class UnitByteReader {
   public:
    UnitByteReader(const std::uint8_t* data, std::size_t len) noexcept
        : data_(data), len_(len), pos_(0) {}

    std::size_t pos() const noexcept { return pos_; }
    std::size_t remaining() const noexcept { return len_ - pos_; }
    bool eof() const noexcept { return pos_ == len_; }

    void read_bytes(std::uint8_t* out, std::size_t n,
                    const char* err_code = "ERR_RECORD_FRAMING");
    std::uint8_t read_u8(const char* err_code = "ERR_RECORD_FRAMING");
    std::uint16_t read_u16(const char* err_code = "ERR_RECORD_FRAMING");
    std::uint32_t read_u32(const char* err_code = "ERR_RECORD_FRAMING");
    std::int32_t read_i32(const char* err_code = "ERR_RECORD_FRAMING");
    std::uint64_t read_u64(const char* err_code = "ERR_RECORD_FRAMING");
    std::int64_t read_i64(const char* err_code = "ERR_RECORD_FRAMING");
    std::vector<std::uint8_t> read_len_bytes(std::uint32_t max_len,
                                             const char* framing_err = "ERR_RECORD_FRAMING");
    std::string read_len_string(std::uint32_t max_len,
                                const char* framing_err = "ERR_RECORD_FRAMING");
    UnitFr read_fr();
    UnitG1Affine read_g1();
    std::vector<UnitG1Affine> read_g1_batch(std::size_t count);
    void expect_eof() const;

   private:
    const std::uint8_t* data_;
    std::size_t len_;
    std::size_t pos_;
};

// Pure-CPU physical layout calculator & validator (Section 4.2).
bool unit_is_pow2(std::uint64_t v) noexcept;
std::uint32_t unit_next_pow2_u32(std::uint32_t v);
std::uint32_t unit_log2_pow2(std::uint64_t v);

void unit_compute_phys_shape(UnitLayoutKind layout_kind,
                             std::uint32_t logical_rows,
                             std::uint32_t logical_cols,
                             std::uint32_t& phys_rows_out,
                             std::uint32_t& phys_cols_out);

// TensorDecl metadata (without row commitments) and full declaration (Section 4.2).
struct UnitTensorMeta {
    std::uint32_t tensor_id = 0;
    std::uint16_t role_id = 0;
    std::uint16_t layer_idx = 0;
    std::uint8_t layout_kind = 0;
    std::uint32_t logical_rows = 0;
    std::uint32_t logical_cols = 0;
    std::uint32_t phys_rows = 0;
    std::uint32_t phys_cols = 0;

    bool operator==(const UnitTensorMeta& o) const noexcept {
        return tensor_id == o.tensor_id && role_id == o.role_id &&
               layer_idx == o.layer_idx && layout_kind == o.layout_kind &&
               logical_rows == o.logical_rows && logical_cols == o.logical_cols &&
               phys_rows == o.phys_rows && phys_cols == o.phys_cols;
    }
    bool operator!=(const UnitTensorMeta& o) const noexcept { return !(*this == o); }
};

struct UnitTensorDecl {
    UnitTensorMeta meta{};
    std::vector<UnitG1Affine> row_commitments;

    void validate(std::uint32_t expected_layer_start,
                  bool verify_points = true) const;
    void serialize(UnitByteWriter& w) const;
    static UnitTensorDecl deserialize(UnitByteReader& r,
                                      std::uint32_t expected_layer_start);
};

// Public Statement VLUSTM\x01\x00 (Section 4.1 - 4.3).
struct UnitStatement {
    std::uint32_t flags = kUnitFlagsV1;
    std::uint16_t scope_kind = kUnitScopeSingleLayer;
    std::uint16_t generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    std::uint32_t scope_flags = 0;

    std::uint32_t num_layers = kUnitS1NumLayers;
    std::uint32_t layer_start = 0;
    std::uint32_t batch_size = 1;
    std::uint32_t seq_len = kUnitS1SeqLen;
    std::uint32_t hidden_dim = kUnitS1HiddenDim;
    std::uint32_t ffn_dim = kUnitS1FfnDim;
    std::uint32_t num_heads = kUnitS1NumHeads;
    std::uint32_t head_dim = kUnitS1HeadDim;
    std::uint32_t lora_rank = kUnitS1LoraRank;
    std::uint32_t vocab_size = kUnitS1VocabSize;
    std::uint32_t numeric_spec_version = kUnitS1NumericSpecVersion;
    std::uint32_t fixed_point_q = kUnitS1FixedPointQ;
    std::uint64_t rms_eps_den_raw = kUnitS1RmsEpsDenRaw;

    std::array<std::uint8_t, 32> model_digest{};
    std::string model_revision;
    std::vector<std::uint8_t> external_ext;
    std::vector<UnitTensorDecl> boundaries;

    void validate(bool verify_points = true) const;
    std::vector<std::uint8_t> serialize() const;
    static UnitStatement deserialize(const std::uint8_t* data, std::size_t len);
    static UnitStatement deserialize_file(const std::string& path,
                                          std::array<std::uint8_t, 32>* sha256_out = nullptr);
};

// Expected 17 boundary TensorMeta entries for S1 (Section 4.3).
std::vector<UnitTensorMeta> unit_expected_s1_boundaries(std::uint32_t batch_size,
                                                        std::uint32_t layer_start = 0);

// VLUNIT v1.1 multi-layer configuration & boundary schema (UNIT_PROOF_FORMAT_V1_1.md).
struct UnitS2Config {
    std::uint32_t num_layers = 24U;
    std::uint32_t layer_start = 0U;
    std::uint32_t batch_size = 1U;
    std::uint32_t seq_len = 64U;
    std::uint32_t hidden_dim = 2048U;
    std::uint32_t ffn_dim = 5504U;
    std::uint32_t num_heads = 16U;
    std::uint32_t head_dim = 128U;
    std::uint32_t lora_rank = 8U;
    std::uint32_t vocab_size = 32000U;
    std::uint32_t numeric_spec_version = kUnitS2NumericSpecVersion;
    std::uint32_t fixed_point_q = kUnitS1FixedPointQ;
    std::uint32_t prob_scale_p = kUnitS2ProbScaleP;
    std::uint64_t rms_eps_den_raw = 87960930ULL;
    std::uint32_t attn_scale_q = 5793U;
    std::uint32_t rope_theta_num = kUnitS2RopeThetaNum;
    bool is_v13 = false;
    std::uint32_t state_shift = 0U;  // e; 0 = legacy (no state rescale)

    void validate_bounds() const;

    bool vocab_sharded2() const noexcept {
        if (!is_v13 || vocab_size <= kUnitVocabShard0Rows) return false;
        std::uint64_t vp = 1ULL;
        while (vp < static_cast<std::uint64_t>(vocab_size)) vp <<= 1;
        return vp * static_cast<std::uint64_t>(hidden_dim) > kUnitMaxPhysElems;
    }
    std::uint32_t vocab_shard0_rows() const noexcept {
        return vocab_sharded2() ? kUnitVocabShard0Rows : vocab_size;
    }
    std::uint32_t vocab_shard1_rows() const noexcept {
        return vocab_sharded2() ? (vocab_size - kUnitVocabShard0Rows) : 0U;
    }

    std::uint32_t total_tokens() const noexcept { return batch_size * seq_len; }
    std::uint32_t boundary_count() const noexcept {
        const std::uint32_t extra_v13 = is_v13 ? (vocab_sharded2() ? 4U : 2U) : 0U;
        return 15U * num_layers + 6U + extra_v13;
    }
    std::uint32_t tid_w_embed() const noexcept { return 0U; }
    std::uint32_t tid_w_embed_s1() const noexcept { return 1U; }
    std::uint32_t tid_w_gamma_final() const noexcept { return vocab_sharded2() ? 2U : 1U; }
    std::uint32_t tid_w_lm_head() const noexcept { return vocab_sharded2() ? 3U : 2U; }
    std::uint32_t tid_w_lm_head_s1() const noexcept { return 4U; }
    std::uint32_t tid_h(std::uint32_t l) const noexcept {
        return (vocab_sharded2() ? 5U : 3U) + l;
    }
    std::uint32_t tid_gh(std::uint32_t l) const noexcept {
        return (vocab_sharded2() ? 6U : 4U) + num_layers + l;
    }
    std::uint32_t tid_loss_mean() const noexcept {
        return (vocab_sharded2() ? 7U : 5U) + 2U * num_layers;
    }
    std::uint32_t tid_onehot_tokens() const noexcept {
        return (vocab_sharded2() ? 8U : 6U) + 2U * num_layers;
    }
    std::uint32_t tid_onehot_targets() const noexcept {
        return (vocab_sharded2() ? 9U : 7U) + 2U * num_layers;
    }
    std::uint32_t layer_base_tid(std::uint32_t l) const noexcept {
        const std::uint32_t base0 = is_v13 ? (vocab_sharded2() ? 10U : 8U) : 6U;
        return base0 + 2U * num_layers + 13U * l;
    }

    static std::uint32_t expected_attn_scale_q(std::uint32_t head_dim);
    static std::uint64_t default_rms_eps_den_raw(std::uint32_t hidden_dim);
};

// Fixed 15*L + 6 boundary TensorMeta entries for VLUNIT v1.1 (Section 2.1).
std::vector<UnitTensorMeta> unit_expected_v11_boundaries(const UnitS2Config& cfg);

// External commitment binding extension carried in VLUSTM\x01\x02 when
// (flags & kUnitFlagExternalBindings) != 0 (docs/UNIT_PROOF_FORMAT_V1_2.md Section 4.1).
struct UnitExternalBindingExt {
    std::uint64_t step_id = 1ULL;
    std::uint32_t unit_id = 0U;
    std::uint64_t kappa = 1ULL;
    std::array<std::uint8_t, 32> sigma_id{};
    std::array<std::uint8_t, 32> seal_chain_root{};
    std::array<std::uint8_t, 32> base_archive_sha256{};
    std::array<std::uint8_t, 32> dataset_commit_sha256{};
    std::vector<std::uint32_t> sample_indices;

    void validate(std::uint32_t expected_batch_size) const;
    void serialize(UnitByteWriter& w) const;
    static UnitExternalBindingExt deserialize(UnitByteReader& r,
                                              std::uint32_t expected_batch_size);
};

// Public Statement VLUSTM\x01\x01 / VLUSTM\x01\x02 / VLUSTM\x01\x03.
struct UnitStatementV11 {
    bool is_v12 = false;
    bool is_v13 = false;
    std::uint32_t flags = kUnitFlagsV1;
    std::uint16_t scope_kind = kUnitScopeMultiLayer;
    std::uint16_t generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    std::uint32_t scope_flags = 0U;

    UnitS2Config cfg{};
    std::array<std::uint8_t, 32> model_digest{};
    std::string model_revision;
    std::vector<std::uint32_t> token_ids;
    std::vector<std::uint32_t> targets;
    std::int64_t loss_mean_q = 0;
    bool has_external_ext = false;
    UnitExternalBindingExt external_ext{};
    std::vector<UnitTensorDecl> boundaries;

    bool is_blinded() const noexcept {
        return (is_v12 || is_v13) && ((flags & kUnitFlagBlindedCommitments) != 0U);
    }
    bool is_zk_masked() const noexcept {
        return is_v13 && ((flags & kUnitFlagZkMasked) != 0U);
    }
    bool has_external_bindings() const noexcept {
        return (is_v12 || is_v13) && ((flags & kUnitFlagExternalBindings) != 0U);
    }

    void validate(bool verify_points = true) const;
    std::vector<std::uint8_t> serialize() const;
    static UnitStatementV11 deserialize(const std::uint8_t* data, std::size_t len);
    static UnitStatementV11 deserialize_file(const std::string& path,
                                             std::array<std::uint8_t, 32>* sha256_out = nullptr);
};

// 48-byte TensorView (Section 5.1).
struct UnitTensorView {
    std::uint32_t tensor_id = 0;
    std::uint8_t view_mode = kViewDirect;
    std::uint8_t view_flags = 0;
    std::uint16_t reserved_zero = 0;
    std::uint32_t param0 = 0;
    std::uint32_t param1 = 0;
    UnitFr pad_const{};

    bool operator==(const UnitTensorView& o) const noexcept {
        return tensor_id == o.tensor_id && view_mode == o.view_mode &&
               view_flags == o.view_flags && reserved_zero == o.reserved_zero &&
               param0 == o.param0 && param1 == o.param1 &&
               pad_const == o.pad_const;
    }
    bool operator!=(const UnitTensorView& o) const noexcept { return !(*this == o); }

    bool is_public_sentinel() const noexcept { return tensor_id >= kPublicSentinelMin; }
    bool is_transposed() const noexcept { return (view_flags & kViewFlagTranspose) != 0U; }

    void validate_syntax() const;
    std::array<std::uint8_t, 48> encode48() const;
    void serialize(UnitByteWriter& w) const;
    static UnitTensorView deserialize(UnitByteReader& r);
};

bool unit_is_valid_public_sentinel(std::uint32_t tid,
                                   bool allow_v11 = false,
                                   bool is_v13 = false) noexcept;

// Ergonomic TensorView constructors.
UnitTensorView view_direct(std::uint32_t tid, bool transpose = false) noexcept;
UnitTensorView view_row_broadcast(std::uint32_t tid, std::uint32_t R, std::uint32_t C) noexcept;
UnitTensorView view_col_broadcast(std::uint32_t tid, std::uint32_t R, std::uint32_t C) noexcept;
UnitTensorView view_const_pad(std::uint32_t tid, std::uint32_t K, const UnitFr& pad_const) noexcept;
UnitTensorView view_head_slice(std::uint32_t tid, std::uint32_t b, std::uint32_t h,
                               bool transpose = false) noexcept;
UnitTensorView view_bhs_slice(std::uint32_t tid, std::uint32_t b, std::uint32_t h,
                              bool transpose = false) noexcept;
UnitTensorView view_row_select(std::uint32_t tid, std::uint32_t block_idx,
                               std::uint32_t block_rows) noexcept;
UnitTensorView view_col_select(std::uint32_t tid, std::uint32_t block_idx,
                               std::uint32_t block_cols, bool transpose = false) noexcept;
UnitTensorView view_public(std::uint32_t sentinel_tid) noexcept;

// Proof file header, record frame header, and footer (Section 6.1).
struct UnitProofHeader {
    std::uint32_t flags = kUnitFlagsV1;
    std::array<std::uint8_t, 32> statement_sha256{};
    std::uint32_t record_count = 0;
    std::uint64_t body_byte_length = 0;

    void serialize(UnitByteWriter& w) const;
    static UnitProofHeader deserialize(UnitByteReader& r);
    void serialize_v11(UnitByteWriter& w) const;
    static UnitProofHeader deserialize_v11(UnitByteReader& r);
    void serialize_v12(UnitByteWriter& w) const;
    static UnitProofHeader deserialize_v12(UnitByteReader& r);
    void serialize_v13(UnitByteWriter& w) const;
    static UnitProofHeader deserialize_v13(UnitByteReader& r);
};

struct UnitRecordFrameHeader {
    std::uint16_t record_type = 0;
    std::uint16_t record_flags = 0;
    std::uint32_t seq_idx = 0;
    std::uint32_t payload_len = 0;

    void serialize(UnitByteWriter& w) const;
    static UnitRecordFrameHeader deserialize(UnitByteReader& r);
};

struct UnitProofFooter {
    std::array<std::uint8_t, 32> transcript_digest{};

    void serialize(UnitByteWriter& w) const;
    static UnitProofFooter deserialize(UnitByteReader& r);
    void serialize_v11(UnitByteWriter& w) const;
    static UnitProofFooter deserialize_v11(UnitByteReader& r);
    void serialize_v12(UnitByteWriter& w) const;
    static UnitProofFooter deserialize_v12(UnitByteReader& r);
    void serialize_v13(UnitByteWriter& w) const;
    static UnitProofFooter deserialize_v13(UnitByteReader& r);
};

// Parameterized deterministic RoPE tables for general (S, HD, theta).
struct UnitRopeTables {
    std::uint32_t seq_len = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t rope_theta_num = kUnitS2RopeThetaNum;
    std::vector<std::int32_t> cos_i32;
    std::vector<std::int32_t> sin_i32;
    std::vector<UnitFr> cos_fr;
    std::vector<UnitFr> sin_fr;

    static UnitRopeTables build(std::uint32_t seq_len,
                                std::uint32_t head_dim,
                                std::uint32_t rope_theta_num = kUnitS2RopeThetaNum);
};

// Frozen v1.0 Section 5.2 + S2 NUMERIC_SPEC Section 2 public tables with
// mandatory startup SHA-256 self-check.
struct UnitPublicTables {
    // v1.0 tables (table_id 1..3) + S1 64x64 RoPE.
    std::vector<std::int32_t> exp_table;       // N = 8192, low = -8191
    std::vector<std::int32_t> silu_table;      // N = 524288, low = -262144
    std::vector<std::int32_t> silu_grad_table; // N = 524288, low = -262144
    std::vector<std::int32_t> rope_cos_64x64;  // 4096 entries [pos*64 + lane]
    std::vector<std::int32_t> rope_sin_64x64;  // 4096 entries [pos*64 + lane]

    // S2 (v1.1) tables (table_id 4..12, all table_low = 0).
    std::vector<std::int32_t> exp_lo_4096;          // id=4,  N=4096
    std::vector<std::int32_t> exp_hi_4096;          // id=5,  N=4096
    std::vector<std::int32_t> exp_hi_16384;         // id=6,  N=16384
    std::vector<std::int32_t> silu_mid_128;         // id=7,  N=32768
    std::vector<std::int32_t> silu_grad_mid_128;    // id=8,  N=32768
    std::vector<std::int32_t> silu_hess_mid_128;    // id=9,  N=32768
    std::vector<std::int32_t> log_exp_16;           // id=10, N=16
    std::vector<std::int32_t> log_mant_mid_32768;   // id=11, N=32768
    std::vector<std::int32_t> pow2_16;              // id=12, N=16

    // Pre-converted canonical Fr representations for fast CPU MLE evaluation.
    std::vector<UnitFr> exp_fr;
    std::vector<UnitFr> silu_fr;
    std::vector<UnitFr> silu_grad_fr;
    std::vector<UnitFr> rope_cos_fr;
    std::vector<UnitFr> rope_sin_fr;

    std::vector<UnitFr> exp_lo_4096_fr;
    std::vector<UnitFr> exp_hi_4096_fr;
    std::vector<UnitFr> exp_hi_16384_fr;
    std::vector<UnitFr> silu_mid_128_fr;
    std::vector<UnitFr> silu_grad_mid_128_fr;
    std::vector<UnitFr> silu_hess_mid_128_fr;
    std::vector<UnitFr> log_exp_16_fr;
    std::vector<UnitFr> log_mant_mid_32768_fr;
    std::vector<UnitFr> pow2_16_fr;

    static const UnitPublicTables& get();
    static UnitPublicTables build_and_verify();

    bool is_valid_table_id(std::uint16_t table_id, bool allow_v11 = false) const noexcept;
    std::int32_t table_low(std::uint16_t table_id) const;
    std::uint32_t table_size(std::uint16_t table_id) const;
    std::int32_t table_output_at0(std::uint16_t table_id) const;
    const std::vector<std::int32_t>& table_output_i32(std::uint16_t table_id) const;
    const std::vector<UnitFr>& table_output_fr(std::uint16_t table_id) const;
};

// Context for parameterized public sentinel evaluation & view resolution.
struct UnitEvalContext {
    std::uint32_t batch_size = 1U;
    std::uint32_t seq_len = kUnitS1SeqLen;
    std::uint32_t hidden_dim = kUnitS1HiddenDim;
    std::uint32_t ffn_dim = kUnitS1FfnDim;
    std::uint32_t num_heads = kUnitS1NumHeads;
    std::uint32_t head_dim = kUnitS1HeadDim;
    std::uint32_t vocab_size = 0U;
    std::uint32_t rope_theta_num = kUnitS2RopeThetaNum;
    bool is_v11 = false;
    bool is_v13 = false;
    const UnitRopeTables* rope = nullptr;
    const std::vector<std::uint32_t>* targets = nullptr;

    static UnitEvalContext for_v10(std::uint32_t batch_size) noexcept;
    static UnitEvalContext for_v11(const UnitS2Config& cfg,
                                   const UnitRopeTables* rope,
                                   const std::vector<std::uint32_t>* targets) noexcept;
};

// Helper signed/unsigned integer -> canonical Fr conversions.
UnitFr unit_fr_from_i64(std::int64_t v) noexcept;
UnitFr unit_fr_from_u128(unsigned __int128 v) noexcept;

// Pure-CPU MLE primitives (Sections 5.1 & 6.3).
UnitFr unit_eval_prefix_indicator(std::uint32_t L, const std::vector<UnitFr>& u);
UnitFr unit_eval_eq(const std::vector<UnitFr>& u, const std::vector<UnitFr>& v);
UnitFr unit_eval_eq_zero(const std::vector<UnitFr>& u);
UnitFr unit_eval_mle_table(const std::vector<UnitFr>& table, const std::vector<UnitFr>& u);

// Exact evaluation of public sentinels (v1.0 + parameterized v1.1).
UnitFr unit_eval_public_sentinel(const UnitPublicTables& tables,
                                 std::uint32_t sentinel_tid,
                                 std::uint32_t req_rows,
                                 std::uint32_t req_cols,
                                 const std::vector<UnitFr>& u_col,
                                 const std::vector<UnitFr>& u_row);

UnitFr unit_eval_public_sentinel_ctx(const UnitPublicTables& tables,
                                     const UnitEvalContext& ctx,
                                     std::uint32_t sentinel_tid,
                                     std::uint32_t req_rows,
                                     std::uint32_t req_cols,
                                     const std::vector<UnitFr>& u_col,
                                     const std::vector<UnitFr>& u_row);

// Lookup public table evaluations + zero-denominator guard (Section 6.3 0x08/0x09).
struct UnitLookupTableEval {
    UnitFr T_eval{};
    UnitFr B_eval{};
};

UnitLookupTableEval unit_eval_range_table(std::int32_t table_low,
                                          std::uint32_t table_N,
                                          const UnitFr& beta,
                                          const std::vector<UnitFr>& v2);

UnitLookupTableEval unit_eval_mapping_table(const UnitPublicTables& tables,
                                            std::uint16_t table_id,
                                            const UnitFr& r_c,
                                            const UnitFr& beta,
                                            const std::vector<UnitFr>& v2);

// Unified TensorView -> physical IPA opening coordinates & affine post-processing:
//   view_eval = scale * raw_tensor_eval(p_col, p_row) + addend.
struct UnitResolvedViewOpening {
    std::vector<UnitFr> p_col;
    std::vector<UnitFr> p_row;
    UnitFr scale{};
    UnitFr addend{};
};

// Resolve logical 2D query (u_col, u_row) on a committed non-sentinel TensorView
// into exact physical IPA coordinates (p_col, p_row) and affine post-processing.
// For VIEW_CONST_PAD, pass `p_flat` in `u_col` and empty `u_row` (or pass
// `(u_col, u_row)` whose concatenation equals `p_flat` of length `view.param0`).
UnitResolvedViewOpening unit_resolve_view_opening(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    std::uint32_t req_rows,
    std::uint32_t req_cols,
    const std::vector<UnitFr>& u_col,
    const std::vector<UnitFr>& u_row,
    std::uint32_t batch_size = 1);

UnitResolvedViewOpening unit_resolve_view_opening_ctx(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    std::uint32_t req_rows,
    std::uint32_t req_cols,
    const std::vector<UnitFr>& u_col,
    const std::vector<UnitFr>& u_row,
    const UnitEvalContext& ctx);

UnitResolvedViewOpening unit_resolve_flat_view_opening_ctx(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    const std::vector<UnitFr>& flat_v,
    const UnitEvalContext& ctx);

// Convenience resolver for flat lookup query vectors `flat_v` of length K
// (supports VIEW_DIRECT and VIEW_CONST_PAD on committed tensors).
UnitResolvedViewOpening unit_resolve_flat_view_opening(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    const std::vector<UnitFr>& flat_v,
    std::uint32_t batch_size = 1);

// File I/O helpers (pure CPU).
std::vector<std::uint8_t> unit_read_file_bytes(const std::string& path);
std::vector<std::uint8_t> unit_read_file_bytes(const std::string& path, std::uint64_t max_bytes);
void unit_write_file_bytes(const std::string& path,
                           const std::uint8_t* data,
                           std::size_t len);
std::array<std::uint8_t, 32> unit_sha256_bytes(const std::uint8_t* data,
                                               std::size_t len);
std::string unit_bytes_to_hex(const std::uint8_t* data, std::size_t len);

}  // namespace verilora_unit

#endif
