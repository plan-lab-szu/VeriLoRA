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

// Frozen S1 parameter constants (Section 4.1).
constexpr std::uint32_t kUnitFlagsV1 = 0U;
constexpr std::uint16_t kUnitScopeSingleLayer = 1U;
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
constexpr std::uint32_t kUnitS1FixedPointQ = 65536U;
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
};

// TensorView modes & flags (Section 5.1).
enum UnitViewMode : std::uint8_t {
    kViewDirect = 0U,
    kViewRowBroadcast = 1U,
    kViewColBroadcast = 2U,
    kViewConstPad = 3U,
    kViewHeadSlice = 4U,
    kViewBhsSlice = 5U,
    kViewRowSelect = 6U,
};
constexpr std::uint8_t kViewFlagTranspose = 0x01U;

// Frozen public nonlinear table IDs (Section 5.2).
enum UnitPublicTableId : std::uint16_t {
    kTableExp = 1U,
    kTableSilu = 2U,
    kTableSiluGrad = 3U,
};

// Record types (Section 6.3).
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
    void write_len_bytes(const std::vector<std::uint8_t>& bytes, std::uint32_t max_len);
    void write_len_string(const std::string& text, std::uint32_t max_len);
    void write_fr(const UnitFr& v);
    void write_g1(const UnitG1Affine& pt);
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

bool unit_is_valid_public_sentinel(std::uint32_t tid) noexcept;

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
UnitTensorView view_public(std::uint32_t sentinel_tid) noexcept;

// Proof file header, record frame header, and footer (Section 6.1).
struct UnitProofHeader {
    std::uint32_t flags = kUnitFlagsV1;
    std::array<std::uint8_t, 32> statement_sha256{};
    std::uint32_t record_count = 0;
    std::uint64_t body_byte_length = 0;

    void serialize(UnitByteWriter& w) const;
    static UnitProofHeader deserialize(UnitByteReader& r);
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
};

// Frozen Section 5.2 public tables with mandatory startup SHA-256 self-check.
struct UnitPublicTables {
    std::vector<std::int32_t> exp_table;       // N = 8192, low = -8191
    std::vector<std::int32_t> silu_table;      // N = 524288, low = -262144
    std::vector<std::int32_t> silu_grad_table; // N = 524288, low = -262144
    std::vector<std::int32_t> rope_cos_64x64;  // 4096 entries [pos*64 + lane]
    std::vector<std::int32_t> rope_sin_64x64;  // 4096 entries [pos*64 + lane]

    // Pre-converted canonical Fr representations for fast CPU MLE evaluation.
    std::vector<UnitFr> exp_fr;
    std::vector<UnitFr> silu_fr;
    std::vector<UnitFr> silu_grad_fr;
    std::vector<UnitFr> rope_cos_fr;
    std::vector<UnitFr> rope_sin_fr;

    static const UnitPublicTables& get();
    static UnitPublicTables build_and_verify();

    std::int32_t table_low(std::uint16_t table_id) const;
    std::uint32_t table_size(std::uint16_t table_id) const;
    std::int32_t table_output_at0(std::uint16_t table_id) const;
    const std::vector<UnitFr>& table_output_fr(std::uint16_t table_id) const;
};

// Helper signed/unsigned integer -> canonical Fr conversions.
UnitFr unit_fr_from_i64(std::int64_t v) noexcept;
UnitFr unit_fr_from_u128(unsigned __int128 v) noexcept;

// Pure-CPU MLE primitives (Sections 5.1 & 6.3).
UnitFr unit_eval_prefix_indicator(std::uint32_t L, const std::vector<UnitFr>& u);
UnitFr unit_eval_eq(const std::vector<UnitFr>& u, const std::vector<UnitFr>& v);
UnitFr unit_eval_eq_zero(const std::vector<UnitFr>& u);
UnitFr unit_eval_mle_table(const std::vector<UnitFr>& table, const std::vector<UnitFr>& u);

// Exact evaluation of the 8 frozen public sentinels (Section 5.1).
// `req_rows`/`req_cols` are the logical dimensions requested by the relation;
// `u_col`/`u_row` are LSB-first coordinates (empty vector if axis physical size is 1).
UnitFr unit_eval_public_sentinel(const UnitPublicTables& tables,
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

// Convenience resolver for flat lookup query vectors `flat_v` of length K
// (supports VIEW_DIRECT and VIEW_CONST_PAD on committed tensors).
UnitResolvedViewOpening unit_resolve_flat_view_opening(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    const std::vector<UnitFr>& flat_v,
    std::uint32_t batch_size = 1);

// File I/O helpers (pure CPU).
std::vector<std::uint8_t> unit_read_file_bytes(const std::string& path);
void unit_write_file_bytes(const std::string& path,
                           const std::uint8_t* data,
                           std::size_t len);
std::array<std::uint8_t, 32> unit_sha256_bytes(const std::uint8_t* data,
                                               std::size_t len);
std::string unit_bytes_to_hex(const std::uint8_t* data, std::size_t len);

}  // namespace verilora_unit

#endif
