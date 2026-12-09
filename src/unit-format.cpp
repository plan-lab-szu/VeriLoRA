#include "unit-format.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace verilora_unit {

const std::array<std::uint8_t, 8> kUnitStatementMagic = {
    'V', 'L', 'U', 'S', 'T', 'M', 0x01U, 0x00U};
const std::array<std::uint8_t, 8> kUnitProofMagic = {
    'V', 'L', 'U', 'P', 'R', 'F', 0x01U, 0x00U};
const std::array<std::uint8_t, 8> kUnitEofMagic = {
    'V', 'L', 'U', 'E', 'O', 'F', 0x01U, 0x00U};

namespace {

constexpr const char* kDigestExp =
    "0ed71882ba6797b334de4d28630ccf1c8ed967ac5725596e3cc0cc65033ce2ad";
constexpr const char* kDigestSilu =
    "5f298eb12a02ad9586de832ce168d542141cc25176414685296083705ee6f156";
constexpr const char* kDigestSiluGrad =
    "74ed33f7206217809eb316ef6386f7bb6ecbc4cd061771db8527dfe36df25481";
constexpr const char* kDigestRopeCos =
    "41191e57df9a712f59a3dc5d1c71d38dca1720ca077a57c2d29b6d02459db9c9";
constexpr const char* kDigestRopeSin =
    "cb067c8868184226de4cb19c6790e3743f7fb0c755b53ef0f5de284ff228230a";

void append_bits_lsb(std::vector<UnitFr>& dst, std::uint32_t value, std::uint32_t bits) {
    const UnitFr zero = fr_zero();
    const UnitFr one = fr_one();
    for (std::uint32_t b = 0; b < bits; ++b) {
        dst.push_back(((value >> b) & 1U) ? one : zero);
    }
}

std::string sha256_i32_le_hex(const std::vector<std::int32_t>& vals) {
    std::string raw(vals.size() * 4U, '\0');
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const std::uint32_t u = static_cast<std::uint32_t>(vals[i]);
        raw[4U * i + 0U] = static_cast<char>(u & 0xFFU);
        raw[4U * i + 1U] = static_cast<char>((u >> 8) & 0xFFU);
        raw[4U * i + 2U] = static_cast<char>((u >> 16) & 0xFFU);
        raw[4U * i + 3U] = static_cast<char>((u >> 24) & 0xFFU);
    }
    const auto digest = verilora_sha256::hash(raw);
    return unit_bytes_to_hex(digest.data(), digest.size());
}

void verify_table_digest(const char* name,
                         const std::vector<std::int32_t>& vals,
                         const char* expected_hex) {
    const std::string got = sha256_i32_le_hex(vals);
    if (got != expected_hex) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             std::string("public table ") + name +
                                 " SHA-256 self-check mismatch: got=" + got +
                                 " expected=" + expected_hex);
    }
}

bool is_all_zero_32(const std::array<std::uint8_t, 32>& bytes) noexcept {
    std::uint8_t acc = 0;
    for (std::uint8_t b : bytes) acc |= b;
    return acc == 0U;
}

}  // namespace

// ---- ByteWriter ----

void UnitByteWriter::write_bytes(const void* data, std::size_t len) {
    if (len == 0) return;
    const auto* ptr = static_cast<const std::uint8_t*>(data);
    buf.insert(buf.end(), ptr, ptr + len);
}

void UnitByteWriter::write_u8(std::uint8_t v) { buf.push_back(v); }

void UnitByteWriter::write_u16(std::uint16_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
}

void UnitByteWriter::write_u32(std::uint32_t v) {
    buf.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFU));
    buf.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFU));
}

void UnitByteWriter::write_i32(std::int32_t v) {
    write_u32(static_cast<std::uint32_t>(v));
}

void UnitByteWriter::write_u64(std::uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFULL));
    }
}

void UnitByteWriter::write_len_bytes(const std::vector<std::uint8_t>& bytes,
                                     std::uint32_t max_len) {
    if (bytes.size() > max_len) {
        throw UnitProofError("ERR_BOUNDS", "byte field exceeds max length");
    }
    write_u32(static_cast<std::uint32_t>(bytes.size()));
    write_bytes(bytes.data(), bytes.size());
}

void UnitByteWriter::write_len_string(const std::string& text, std::uint32_t max_len) {
    if (text.size() > max_len) {
        throw UnitProofError("ERR_BOUNDS", "string field exceeds max length");
    }
    write_u32(static_cast<std::uint32_t>(text.size()));
    write_bytes(text.data(), text.size());
}

void UnitByteWriter::write_fr(const UnitFr& v) {
    if (!fr_is_canonical(v)) {
        throw UnitProofError("ERR_NONCANONICAL_FR", "cannot serialize non-canonical Fr");
    }
    std::uint8_t raw[32];
    fr_to_bytes_le32(v, raw);
    write_bytes(raw, 32);
}

void UnitByteWriter::write_g1(const UnitG1Affine& pt) {
    g1_validate_or_throw(pt);
    std::uint8_t raw[96];
    g1_to_bytes_aff96(pt, raw);
    write_bytes(raw, 96);
}

// ---- ByteReader ----

void UnitByteReader::read_bytes(std::uint8_t* out, std::size_t n, const char* err_code) {
    if (n > remaining()) {
        throw UnitProofError(err_code, "unexpected end of buffer");
    }
    if (n > 0) {
        std::memcpy(out, data_ + pos_, n);
        pos_ += n;
    }
}

std::uint8_t UnitByteReader::read_u8(const char* err_code) {
    std::uint8_t v = 0;
    read_bytes(&v, 1, err_code);
    return v;
}

std::uint16_t UnitByteReader::read_u16(const char* err_code) {
    std::uint8_t b[2];
    read_bytes(b, 2, err_code);
    return static_cast<std::uint16_t>(b[0]) |
           (static_cast<std::uint16_t>(b[1]) << 8);
}

std::uint32_t UnitByteReader::read_u32(const char* err_code) {
    std::uint8_t b[4];
    read_bytes(b, 4, err_code);
    return static_cast<std::uint32_t>(b[0]) |
           (static_cast<std::uint32_t>(b[1]) << 8) |
           (static_cast<std::uint32_t>(b[2]) << 16) |
           (static_cast<std::uint32_t>(b[3]) << 24);
}

std::int32_t UnitByteReader::read_i32(const char* err_code) {
    return static_cast<std::int32_t>(read_u32(err_code));
}

std::uint64_t UnitByteReader::read_u64(const char* err_code) {
    std::uint8_t b[8];
    read_bytes(b, 8, err_code);
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (static_cast<std::uint64_t>(b[i]) << (8 * i));
    }
    return v;
}

std::vector<std::uint8_t> UnitByteReader::read_len_bytes(std::uint32_t max_len,
                                                         const char* framing_err) {
    const std::uint32_t n = read_u32(framing_err);
    if (n > max_len) {
        throw UnitProofError("ERR_BOUNDS", "length-prefixed field exceeds max_len");
    }
    std::vector<std::uint8_t> out(n);
    read_bytes(out.data(), n, framing_err);
    return out;
}

std::string UnitByteReader::read_len_string(std::uint32_t max_len,
                                            const char* framing_err) {
    const auto bytes = read_len_bytes(max_len, framing_err);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

UnitFr UnitByteReader::read_fr() {
    std::uint8_t raw[32];
    read_bytes(raw, 32, "ERR_RECORD_FRAMING");
    return fr_from_bytes_le32(raw);
}

UnitG1Affine UnitByteReader::read_g1() {
    std::uint8_t raw[96];
    read_bytes(raw, 96, "ERR_RECORD_FRAMING");
    return g1_from_bytes_aff96(raw);
}

std::vector<UnitG1Affine> UnitByteReader::read_g1_batch(std::size_t count) {
    if (count == 0U) return {};
    if (count > remaining() / 96U) {
        throw UnitProofError("ERR_RECORD_FRAMING", "truncated G1 point batch");
    }
    const std::uint8_t* ptr = data_ + pos_;
    pos_ += count * 96U;
    return g1_batch_from_bytes_aff96(ptr, count);
}

void UnitByteReader::expect_eof() const {
    if (pos_ != len_) {
        throw UnitProofError("ERR_TRAILING_BYTES",
                             "unexpected trailing bytes: " +
                                 std::to_string(len_ - pos_));
    }
}

// ---- Layout & Shape Helpers ----

bool unit_is_pow2(std::uint64_t v) noexcept { return v > 0 && (v & (v - 1ULL)) == 0; }

std::uint32_t unit_next_pow2_u32(std::uint32_t v) {
    if (v == 0U || v > (1U << 30)) {
        throw UnitProofError("ERR_BOUNDS", "next_pow2 input out of bounds");
    }
    std::uint32_t p = 1U;
    while (p < v) p <<= 1;
    return p;
}

std::uint32_t unit_log2_pow2(std::uint64_t v) {
    if (!unit_is_pow2(v)) {
        throw UnitProofError("ERR_BOUNDS", "log2_pow2 requires power of two");
    }
    std::uint32_t bits = 0;
    while ((v >> bits) > 1ULL) ++bits;
    return bits;
}

void unit_compute_phys_shape(UnitLayoutKind layout_kind,
                             std::uint32_t logical_rows,
                             std::uint32_t logical_cols,
                             std::uint32_t& phys_rows_out,
                             std::uint32_t& phys_cols_out) {
    if (logical_rows == 0U || logical_cols == 0U) {
        throw UnitProofError("ERR_BOUNDS", "logical tensor dimension cannot be zero");
    }
    if (layout_kind == UnitLayoutKind::Padded2D) {
        const std::uint32_t mp =
            (logical_rows == 1U) ? 1U : unit_next_pow2_u32(logical_rows);
        const std::uint32_t np =
            std::max<std::uint32_t>(2U, unit_next_pow2_u32(logical_cols));
        if (mp > kUnitMaxPhysRows || np > kUnitMaxPhysCols ||
            static_cast<std::uint64_t>(mp) >
                kUnitMaxPhysElems / static_cast<std::uint64_t>(np)) {
            throw UnitProofError("ERR_BOUNDS",
                                 "2D padded physical tensor exceeds VLUNIT v1.0 bounds");
        }
        phys_rows_out = mp;
        phys_cols_out = np;
        return;
    }
    if (layout_kind == UnitLayoutKind::FlatFolded) {
        if (!unit_is_pow2(logical_rows) || !unit_is_pow2(logical_cols)) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "LAYOUT_FLAT_FOLDED requires power-of-two logical dimensions");
        }
        if (static_cast<std::uint64_t>(logical_rows) >
            kUnitMaxPhysElems / static_cast<std::uint64_t>(logical_cols)) {
            throw UnitProofError("ERR_BOUNDS",
                                 "LAYOUT_FLAT_FOLDED element count exceeds 2^26");
        }
        const std::uint64_t elems =
            static_cast<std::uint64_t>(logical_rows) *
            static_cast<std::uint64_t>(logical_cols);
        if (elems < 2ULL) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "LAYOUT_FLAT_FOLDED requires at least 2 elements");
        }
        const std::uint32_t np =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(elems, kUnitMaxPhysCols));
        const std::uint64_t mp64 = elems / np;
        if (mp64 == 0ULL || mp64 > kUnitMaxPhysRows) {
            throw UnitProofError("ERR_BOUNDS",
                                 "LAYOUT_FLAT_FOLDED phys_rows exceeds 65536");
        }
        phys_rows_out = static_cast<std::uint32_t>(mp64);
        phys_cols_out = np;
        return;
    }
    throw UnitProofError("ERR_STATEMENT_SCHEMA", "unsupported layout_kind");
}

// ---- TensorDecl ----

void UnitTensorDecl::validate(std::uint32_t expected_layer_start,
                              bool verify_points) const {
    if (expected_layer_start > 65535U) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA", "layer_start exceeds uint16");
    }
    if (meta.layer_idx != static_cast<std::uint16_t>(expected_layer_start)) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "TensorDecl layer_idx mismatch");
    }
    if (meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
        meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::FlatFolded)) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "invalid TensorDecl layout_kind");
    }
    std::uint32_t exp_pr = 0;
    std::uint32_t exp_pc = 0;
    unit_compute_phys_shape(static_cast<UnitLayoutKind>(meta.layout_kind),
                            meta.logical_rows, meta.logical_cols, exp_pr, exp_pc);
    if (meta.phys_rows != exp_pr || meta.phys_cols != exp_pc) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "TensorDecl physical shape does not match layout rule");
    }
    if (row_commitments.size() != meta.phys_rows) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "TensorDecl row_commitments count mismatch");
    }
    if (verify_points) {
        for (const UnitG1Affine& pt : row_commitments) {
            g1_validate_or_throw(pt);
        }
    }
}

void UnitTensorDecl::serialize(UnitByteWriter& w) const {
    w.write_u32(meta.tensor_id);
    w.write_u16(meta.role_id);
    w.write_u16(meta.layer_idx);
    w.write_u8(meta.layout_kind);
    w.write_u8(0U);
    w.write_u8(0U);
    w.write_u8(0U);
    w.write_u32(meta.logical_rows);
    w.write_u32(meta.logical_cols);
    w.write_u32(meta.phys_rows);
    w.write_u32(meta.phys_cols);
    for (const UnitG1Affine& pt : row_commitments) {
        w.write_g1(pt);
    }
}

UnitTensorDecl UnitTensorDecl::deserialize(UnitByteReader& r,
                                           std::uint32_t expected_layer_start) {
    UnitTensorDecl decl{};
    decl.meta.tensor_id = r.read_u32();
    decl.meta.role_id = r.read_u16();
    decl.meta.layer_idx = r.read_u16();
    decl.meta.layout_kind = r.read_u8();
    const std::uint8_t r0 = r.read_u8();
    const std::uint8_t r1 = r.read_u8();
    const std::uint8_t r2 = r.read_u8();
    if (r0 != 0U || r1 != 0U || r2 != 0U) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "non-zero reserved bytes in TensorDecl");
    }
    decl.meta.logical_rows = r.read_u32();
    decl.meta.logical_cols = r.read_u32();
    decl.meta.phys_rows = r.read_u32();
    decl.meta.phys_cols = r.read_u32();

    // Validate shape and bounds BEFORE allocating row_commitments.
    if (expected_layer_start > 65535U ||
        decl.meta.layer_idx != static_cast<std::uint16_t>(expected_layer_start)) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "TensorDecl layer_idx mismatch");
    }
    if (decl.meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::Padded2D) &&
        decl.meta.layout_kind != static_cast<std::uint8_t>(UnitLayoutKind::FlatFolded)) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "invalid TensorDecl layout_kind");
    }
    std::uint32_t exp_pr = 0;
    std::uint32_t exp_pc = 0;
    unit_compute_phys_shape(static_cast<UnitLayoutKind>(decl.meta.layout_kind),
                            decl.meta.logical_rows, decl.meta.logical_cols,
                            exp_pr, exp_pc);
    if (decl.meta.phys_rows != exp_pr || decl.meta.phys_cols != exp_pc) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "TensorDecl physical shape mismatch");
    }
    decl.row_commitments = r.read_g1_batch(decl.meta.phys_rows);
    return decl;
}

// ---- Expected S1 Boundaries ----

std::vector<UnitTensorMeta> unit_expected_s1_boundaries(std::uint32_t batch_size,
                                                        std::uint32_t layer_start) {
    if (batch_size != 1U && batch_size != 2U) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "VLUNIT v1.0 supports only batch_size in {1, 2}");
    }
    if (layer_start > 65535U) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "layer_start exceeds uint16");
    }
    const std::uint32_t T = batch_size * kUnitS1SeqLen;
    const std::uint16_t layer = static_cast<std::uint16_t>(layer_start);
    struct Spec {
        std::uint32_t tid;
        std::uint16_t role;
        UnitLayoutKind layout;
        std::uint32_t rows;
        std::uint32_t cols;
    };
    const Spec specs[17] = {
        {kTidWGamma1, kRoleWGamma1, UnitLayoutKind::Padded2D, 1U, kUnitS1HiddenDim},
        {kTidWGamma2, kRoleWGamma2, UnitLayoutKind::Padded2D, 1U, kUnitS1HiddenDim},
        {kTidWQ, kRoleWQ, UnitLayoutKind::Padded2D, kUnitS1HiddenDim, kUnitS1HiddenDim},
        {kTidWK, kRoleWK, UnitLayoutKind::Padded2D, kUnitS1HiddenDim, kUnitS1HiddenDim},
        {kTidWV, kRoleWV, UnitLayoutKind::Padded2D, kUnitS1HiddenDim, kUnitS1HiddenDim},
        {kTidWO, kRoleWO, UnitLayoutKind::Padded2D, kUnitS1HiddenDim, kUnitS1HiddenDim},
        {kTidWUp, kRoleWUp, UnitLayoutKind::Padded2D, kUnitS1HiddenDim, kUnitS1FfnDim},
        {kTidWGate, kRoleWGate, UnitLayoutKind::Padded2D, kUnitS1HiddenDim, kUnitS1FfnDim},
        {kTidWDown, kRoleWDown, UnitLayoutKind::Padded2D, kUnitS1FfnDim, kUnitS1HiddenDim},
        {kTidLoraA, kRoleLoraA, UnitLayoutKind::FlatFolded, kUnitS1LoraRank, kUnitS1HiddenDim},
        {kTidLoraB, kRoleLoraB, UnitLayoutKind::FlatFolded, kUnitS1HiddenDim, kUnitS1LoraRank},
        {kTidLayerInputX, kRoleLayerInputX, UnitLayoutKind::Padded2D, T, kUnitS1HiddenDim},
        {kTidLayerOutputY, kRoleLayerOutputY, UnitLayoutKind::Padded2D, T, kUnitS1HiddenDim},
        {kTidUpstreamGradDY, kRoleUpstreamGradDY, UnitLayoutKind::Padded2D, T, kUnitS1HiddenDim},
        {kTidDownstreamGradDX, kRoleDownstreamGradDX, UnitLayoutKind::Padded2D, T, kUnitS1HiddenDim},
        {kTidLoraDA, kRoleLoraDA, UnitLayoutKind::FlatFolded, kUnitS1LoraRank, kUnitS1HiddenDim},
        {kTidLoraDB, kRoleLoraDB, UnitLayoutKind::FlatFolded, kUnitS1HiddenDim, kUnitS1LoraRank},
    };
    std::vector<UnitTensorMeta> out;
    out.reserve(17);
    for (const Spec& s : specs) {
        UnitTensorMeta m{};
        m.tensor_id = s.tid;
        m.role_id = s.role;
        m.layer_idx = layer;
        m.layout_kind = static_cast<std::uint8_t>(s.layout);
        m.logical_rows = s.rows;
        m.logical_cols = s.cols;
        unit_compute_phys_shape(s.layout, s.rows, s.cols, m.phys_rows, m.phys_cols);
        out.push_back(m);
    }
    return out;
}

// ---- UnitStatement ----

void UnitStatement::validate(bool verify_points) const {
    if (flags != kUnitFlagsV1) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "VLUNIT v1.0 requires flags == 0");
    }
    if (scope_kind != kUnitScopeSingleLayer) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "VLUNIT v1.0 requires scope_kind == 1 (SINGLE_LAYER)");
    }
    if (generator_suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "VLUNIT v1.0 requires generator_suite_id == 1");
    }
    if ((scope_flags & ~kUnitScopeFlagSynthWeights) != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "undefined bits set in scope_flags");
    }
    const bool synth = (scope_flags & kUnitScopeFlagSynthWeights) != 0U;
    const bool zero_digest = is_all_zero_32(model_digest);
    if (synth && !zero_digest) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "SCOPE_FLAG_SYNTH_WEIGHTS requires all-zero model_digest");
    }
    if (!synth && zero_digest) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "non-synthetic weights require non-zero model_digest");
    }
    if (num_layers != kUnitS1NumLayers || layer_start > 65535U ||
        (batch_size != 1U && batch_size != 2U) ||
        seq_len != kUnitS1SeqLen || hidden_dim != kUnitS1HiddenDim ||
        ffn_dim != kUnitS1FfnDim || num_heads != kUnitS1NumHeads ||
        head_dim != kUnitS1HeadDim || lora_rank != kUnitS1LoraRank ||
        vocab_size != kUnitS1VocabSize ||
        numeric_spec_version != kUnitS1NumericSpecVersion ||
        fixed_point_q != kUnitS1FixedPointQ ||
        rms_eps_den_raw != kUnitS1RmsEpsDenRaw) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "statement parameters do not match frozen S1 configuration");
    }
    if (model_revision.size() > kUnitMaxModelRevisionLen) {
        throw UnitProofError("ERR_BOUNDS", "model_revision exceeds 128 bytes");
    }
    if (!external_ext.empty()) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "VLUNIT v1.0 requires empty external_ext");
    }
    if (boundaries.size() != kUnitS1BoundaryCount) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "VLUNIT v1.0 requires exactly 17 boundary tensors");
    }
    const auto expected = unit_expected_s1_boundaries(batch_size, layer_start);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (boundaries[i].meta != expected[i]) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA",
                                 "boundary[" + std::to_string(i) +
                                     "] metadata does not match S1 schema");
        }
        boundaries[i].validate(layer_start, verify_points);
    }
}

std::vector<std::uint8_t> UnitStatement::serialize() const {
    validate();
    UnitByteWriter w;
    w.write_bytes(kUnitStatementMagic.data(), kUnitStatementMagic.size());
    w.write_u32(flags);
    w.write_u16(scope_kind);
    w.write_u16(generator_suite_id);
    w.write_u32(scope_flags);
    w.write_u32(num_layers);
    w.write_u32(layer_start);
    w.write_u32(batch_size);
    w.write_u32(seq_len);
    w.write_u32(hidden_dim);
    w.write_u32(ffn_dim);
    w.write_u32(num_heads);
    w.write_u32(head_dim);
    w.write_u32(lora_rank);
    w.write_u32(vocab_size);
    w.write_u32(numeric_spec_version);
    w.write_u32(fixed_point_q);
    w.write_u64(rms_eps_den_raw);
    w.write_bytes(model_digest.data(), model_digest.size());
    w.write_len_string(model_revision, kUnitMaxModelRevisionLen);
    w.write_len_bytes(external_ext, 0U);
    w.write_u32(static_cast<std::uint32_t>(boundaries.size()));
    for (const UnitTensorDecl& b : boundaries) {
        b.serialize(w);
    }
    return w.buf;
}

UnitStatement UnitStatement::deserialize(const std::uint8_t* data, std::size_t len) {
    UnitByteReader r(data, len);
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_MAGIC_OR_VERSION");
    if (magic != kUnitStatementMagic) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLUSTM magic/version");
    }
    UnitStatement st{};
    st.flags = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.scope_kind = r.read_u16("ERR_STATEMENT_SCHEMA");
    st.generator_suite_id = r.read_u16("ERR_STATEMENT_SCHEMA");
    st.scope_flags = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.num_layers = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.layer_start = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.batch_size = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.seq_len = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.hidden_dim = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.ffn_dim = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.num_heads = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.head_dim = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.lora_rank = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.vocab_size = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.numeric_spec_version = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.fixed_point_q = r.read_u32("ERR_STATEMENT_SCHEMA");
    st.rms_eps_den_raw = r.read_u64("ERR_STATEMENT_SCHEMA");
    r.read_bytes(st.model_digest.data(), st.model_digest.size(), "ERR_STATEMENT_SCHEMA");
    st.model_revision = r.read_len_string(kUnitMaxModelRevisionLen, "ERR_STATEMENT_SCHEMA");
    const std::uint32_t ext_len = r.read_u32("ERR_STATEMENT_SCHEMA");
    if (ext_len != 0U) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "VLUNIT v1.0 requires empty external_ext");
    }
    const std::uint32_t boundary_count = r.read_u32("ERR_STATEMENT_SCHEMA");
    if (st.flags != kUnitFlagsV1) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "VLUNIT v1.0 requires flags == 0");
    }
    if (st.scope_kind != kUnitScopeSingleLayer) {
        throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                             "VLUNIT v1.0 requires scope_kind == 1");
    }
    if (st.generator_suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "VLUNIT v1.0 requires generator_suite_id == 1");
    }
    if (boundary_count != kUnitS1BoundaryCount) {
        throw UnitProofError("ERR_STATEMENT_SCHEMA",
                             "VLUNIT v1.0 requires boundary_count == 17");
    }
    st.boundaries.reserve(boundary_count);
    for (std::uint32_t i = 0; i < boundary_count; ++i) {
        st.boundaries.push_back(UnitTensorDecl::deserialize(r, st.layer_start));
    }
    r.expect_eof();
    st.validate(false);
    return st;
}

UnitStatement UnitStatement::deserialize_file(
    const std::string& path,
    std::array<std::uint8_t, 32>* sha256_out) {
    const std::vector<std::uint8_t> bytes = unit_read_file_bytes(path);
    if (sha256_out) {
        *sha256_out = unit_sha256_bytes(bytes.data(), bytes.size());
    }
    return deserialize(bytes.data(), bytes.size());
}

// ---- UnitTensorView ----

bool unit_is_valid_public_sentinel(std::uint32_t tid) noexcept {
    return tid >= kPubZero && tid <= kPubRmsTarget;
}

void UnitTensorView::validate_syntax() const {
    if (reserved_zero != 0U) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "non-zero reserved_zero in TensorView");
    }
    if ((view_flags & ~kViewFlagTranspose) != 0U) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "undefined bits set in TensorView view_flags");
    }
    if (!fr_is_canonical(pad_const)) {
        throw UnitProofError("ERR_NONCANONICAL_FR",
                             "non-canonical pad_const in TensorView");
    }
    if (is_public_sentinel()) {
        if (!unit_is_valid_public_sentinel(tensor_id)) {
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                                 "unknown reserved public sentinel tensor_id");
        }
        if (view_mode != kViewDirect || view_flags != 0U ||
            param0 != 0U || param1 != 0U || !fr_is_zero(pad_const)) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "public sentinel requires zero mode/flags/params/pad_const");
        }
        return;
    }
    if (view_mode > kViewRowSelect) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "unknown TensorView view_mode");
    }
    if (view_mode != kViewConstPad && !fr_is_zero(pad_const)) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "pad_const must be zero unless view_mode == VIEW_CONST_PAD");
    }
    if (view_mode == kViewDirect && (param0 != 0U || param1 != 0U)) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "VIEW_DIRECT requires param0 == 0 && param1 == 0");
    }
    if (view_mode == kViewConstPad && param1 != 0U) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "VIEW_CONST_PAD requires param1 == 0");
    }
}

std::array<std::uint8_t, 48> UnitTensorView::encode48() const {
    validate_syntax();
    UnitByteWriter w;
    w.buf.reserve(48);
    w.write_u32(tensor_id);
    w.write_u8(view_mode);
    w.write_u8(view_flags);
    w.write_u16(reserved_zero);
    w.write_u32(param0);
    w.write_u32(param1);
    w.write_fr(pad_const);
    std::array<std::uint8_t, 48> out{};
    std::memcpy(out.data(), w.buf.data(), 48);
    return out;
}

void UnitTensorView::serialize(UnitByteWriter& w) const {
    const auto raw = encode48();
    w.write_bytes(raw.data(), raw.size());
}

UnitTensorView UnitTensorView::deserialize(UnitByteReader& r) {
    UnitTensorView v{};
    v.tensor_id = r.read_u32();
    v.view_mode = r.read_u8();
    v.view_flags = r.read_u8();
    v.reserved_zero = r.read_u16();
    v.param0 = r.read_u32();
    v.param1 = r.read_u32();
    v.pad_const = r.read_fr();
    v.validate_syntax();
    return v;
}

UnitTensorView view_direct(std::uint32_t tid, bool transpose) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewDirect;
    v.view_flags = transpose ? kViewFlagTranspose : 0U;
    return v;
}

UnitTensorView view_row_broadcast(std::uint32_t tid,
                                  std::uint32_t R,
                                  std::uint32_t C) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewRowBroadcast;
    v.param0 = R;
    v.param1 = C;
    return v;
}

UnitTensorView view_col_broadcast(std::uint32_t tid,
                                  std::uint32_t R,
                                  std::uint32_t C) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewColBroadcast;
    v.param0 = R;
    v.param1 = C;
    return v;
}

UnitTensorView view_const_pad(std::uint32_t tid,
                              std::uint32_t K,
                              const UnitFr& pad_const) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewConstPad;
    v.param0 = K;
    v.pad_const = pad_const;
    return v;
}

UnitTensorView view_head_slice(std::uint32_t tid,
                               std::uint32_t b,
                               std::uint32_t h,
                               bool transpose) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewHeadSlice;
    v.view_flags = transpose ? kViewFlagTranspose : 0U;
    v.param0 = b;
    v.param1 = h;
    return v;
}

UnitTensorView view_bhs_slice(std::uint32_t tid,
                              std::uint32_t b,
                              std::uint32_t h,
                              bool transpose) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewBhsSlice;
    v.view_flags = transpose ? kViewFlagTranspose : 0U;
    v.param0 = b;
    v.param1 = h;
    return v;
}

UnitTensorView view_row_select(std::uint32_t tid,
                               std::uint32_t block_idx,
                               std::uint32_t block_rows) noexcept {
    UnitTensorView v{};
    v.tensor_id = tid;
    v.view_mode = kViewRowSelect;
    v.param0 = block_idx;
    v.param1 = block_rows;
    return v;
}

UnitTensorView view_public(std::uint32_t sentinel_tid) noexcept {
    UnitTensorView v{};
    v.tensor_id = sentinel_tid;
    v.view_mode = kViewDirect;
    return v;
}

// ---- Proof Header, Frame Header, Footer ----

void UnitProofHeader::serialize(UnitByteWriter& w) const {
    if (flags != kUnitFlagsV1) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "proof header flags must be 0");
    }
    if (record_count > kUnitMaxRecordCount) {
        throw UnitProofError("ERR_BOUNDS", "proof header record_count exceeds limit");
    }
    w.write_bytes(kUnitProofMagic.data(), kUnitProofMagic.size());
    w.write_u32(flags);
    w.write_bytes(statement_sha256.data(), statement_sha256.size());
    w.write_u32(record_count);
    w.write_u64(body_byte_length);
}

UnitProofHeader UnitProofHeader::deserialize(UnitByteReader& r) {
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_MAGIC_OR_VERSION");
    if (magic != kUnitProofMagic) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLUPRF magic/version");
    }
    UnitProofHeader h{};
    h.flags = r.read_u32("ERR_RECORD_FRAMING");
    r.read_bytes(h.statement_sha256.data(), h.statement_sha256.size(),
                 "ERR_RECORD_FRAMING");
    h.record_count = r.read_u32("ERR_RECORD_FRAMING");
    h.body_byte_length = r.read_u64("ERR_RECORD_FRAMING");
    if (h.flags != kUnitFlagsV1) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "proof header flags must be 0");
    }
    if (h.record_count > kUnitMaxRecordCount) {
        throw UnitProofError("ERR_BOUNDS", "proof header record_count exceeds limit");
    }
    return h;
}

void UnitRecordFrameHeader::serialize(UnitByteWriter& w) const {
    if (record_flags != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "record_flags must be 0");
    }
    w.write_u16(record_type);
    w.write_u16(record_flags);
    w.write_u32(seq_idx);
    w.write_u32(payload_len);
}

UnitRecordFrameHeader UnitRecordFrameHeader::deserialize(UnitByteReader& r) {
    UnitRecordFrameHeader h{};
    h.record_type = r.read_u16();
    h.record_flags = r.read_u16();
    h.seq_idx = r.read_u32();
    h.payload_len = r.read_u32();
    if (h.record_flags != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "non-zero record_flags");
    }
    return h;
}

void UnitProofFooter::serialize(UnitByteWriter& w) const {
    w.write_bytes(kUnitEofMagic.data(), kUnitEofMagic.size());
    w.write_bytes(transcript_digest.data(), transcript_digest.size());
}

UnitProofFooter UnitProofFooter::deserialize(UnitByteReader& r) {
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_RECORD_FRAMING");
    if (magic != kUnitEofMagic) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLUEOF footer magic");
    }
    UnitProofFooter f{};
    r.read_bytes(f.transcript_digest.data(), f.transcript_digest.size(),
                 "ERR_RECORD_FRAMING");
    return f;
}

// ---- Signed/Unsigned -> UnitFr ----

UnitFr unit_fr_from_i64(std::int64_t v) noexcept {
    if (v >= 0) {
        return fr_from_u64(static_cast<std::uint64_t>(v));
    }
    const std::uint64_t mag =
        static_cast<std::uint64_t>(-(v + 1)) + 1ULL;
    return fr_neg(fr_from_u64(mag));
}

UnitFr unit_fr_from_u128(unsigned __int128 v) noexcept {
    UnitFr out{};
    out.limbs[0] = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
    out.limbs[1] = static_cast<std::uint32_t>((v >> 32) & 0xFFFFFFFFULL);
    out.limbs[2] = static_cast<std::uint32_t>((v >> 64) & 0xFFFFFFFFULL);
    out.limbs[3] = static_cast<std::uint32_t>((v >> 96) & 0xFFFFFFFFULL);
    return out;
}

// ---- Frozen Public Tables (Section 5.2) ----

UnitPublicTables UnitPublicTables::build_and_verify() {
    UnitPublicTables t;
    constexpr double kQ = 65536.0;

    // 1. EXP: x_q in [-8191, 0], N = 8192
    t.exp_table.resize(8192);
    t.exp_fr.resize(8192);
    for (std::uint32_t i = 0; i < 8192U; ++i) {
        const std::int32_t xq = -8191 + static_cast<std::int32_t>(i);
        const std::int32_t val =
            static_cast<std::int32_t>(std::llround(kQ * std::exp(static_cast<double>(xq) / kQ)));
        t.exp_table[i] = val;
        t.exp_fr[i] = unit_fr_from_i64(val);
    }
    verify_table_digest("EXP", t.exp_table, kDigestExp);

    // 2 & 3. SILU & SILU_GRAD: x_q in [-262144, 262143], N = 524288
    t.silu_table.resize(524288);
    t.silu_fr.resize(524288);
    t.silu_grad_table.resize(524288);
    t.silu_grad_fr.resize(524288);
    for (std::uint32_t i = 0; i < 524288U; ++i) {
        const std::int32_t xq = -262144 + static_cast<std::int32_t>(i);
        const double x = static_cast<double>(xq) / kQ;
        const double sigma = 1.0 / (1.0 + std::exp(-x));
        const std::int32_t s_val =
            static_cast<std::int32_t>(std::llround((x * sigma) * kQ));
        const std::int32_t g_val =
            static_cast<std::int32_t>(std::llround((sigma * (1.0 + x * (1.0 - sigma))) * kQ));
        t.silu_table[i] = s_val;
        t.silu_fr[i] = unit_fr_from_i64(s_val);
        t.silu_grad_table[i] = g_val;
        t.silu_grad_fr[i] = unit_fr_from_i64(g_val);
    }
    verify_table_digest("SILU", t.silu_table, kDigestSilu);
    verify_table_digest("SILU_GRAD", t.silu_grad_table, kDigestSiluGrad);

    // 4 & 5. ROPE_COS_64x64 & ROPE_SIN_64x64: pos in [0, 64), lane in [0, 64)
    t.rope_cos_64x64.resize(4096);
    t.rope_cos_fr.resize(4096);
    t.rope_sin_64x64.resize(4096);
    t.rope_sin_fr.resize(4096);
    for (std::uint32_t pos = 0; pos < 64U; ++pos) {
        for (std::uint32_t lane = 0; lane < 64U; ++lane) {
            const double theta =
                static_cast<double>(pos) /
                std::pow(10000.0, 2.0 * static_cast<double>(lane) / 128.0);
            const std::int32_t c_val =
                static_cast<std::int32_t>(std::llround(std::cos(theta) * kQ));
            const std::int32_t s_val =
                static_cast<std::int32_t>(std::llround(std::sin(theta) * kQ));
            const std::size_t idx = static_cast<std::size_t>(pos) * 64U + lane;
            t.rope_cos_64x64[idx] = c_val;
            t.rope_cos_fr[idx] = unit_fr_from_i64(c_val);
            t.rope_sin_64x64[idx] = s_val;
            t.rope_sin_fr[idx] = unit_fr_from_i64(s_val);
        }
    }
    verify_table_digest("ROPE_COS_64x64", t.rope_cos_64x64, kDigestRopeCos);
    verify_table_digest("ROPE_SIN_64x64", t.rope_sin_64x64, kDigestRopeSin);
    return t;
}

const UnitPublicTables& UnitPublicTables::get() {
    static const UnitPublicTables kSingleton = build_and_verify();
    return kSingleton;
}

std::int32_t UnitPublicTables::table_low(std::uint16_t table_id) const {
    switch (table_id) {
        case kTableExp: return -8191;
        case kTableSilu: return -262144;
        case kTableSiluGrad: return -262144;
        default:
            throw UnitProofError("ERR_LOOKUP_TABLE_EVAL", "unknown public table_id");
    }
}

std::uint32_t UnitPublicTables::table_size(std::uint16_t table_id) const {
    switch (table_id) {
        case kTableExp: return 8192U;
        case kTableSilu: return 524288U;
        case kTableSiluGrad: return 524288U;
        default:
            throw UnitProofError("ERR_LOOKUP_TABLE_EVAL", "unknown public table_id");
    }
}

std::int32_t UnitPublicTables::table_output_at0(std::uint16_t table_id) const {
    switch (table_id) {
        case kTableExp: return exp_table[0];
        case kTableSilu: return silu_table[0];
        case kTableSiluGrad: return silu_grad_table[0];
        default:
            throw UnitProofError("ERR_LOOKUP_TABLE_EVAL", "unknown public table_id");
    }
}

const std::vector<UnitFr>& UnitPublicTables::table_output_fr(
    std::uint16_t table_id) const {
    switch (table_id) {
        case kTableExp: return exp_fr;
        case kTableSilu: return silu_fr;
        case kTableSiluGrad: return silu_grad_fr;
        default:
            throw UnitProofError("ERR_LOOKUP_TABLE_EVAL", "unknown public table_id");
    }
}

// ---- Pure-CPU MLE Primitives ----

UnitFr unit_eval_prefix_indicator(std::uint32_t L, const std::vector<UnitFr>& u) {
    const std::size_t d = u.size();
    if (d > 26U) {
        throw UnitProofError("ERR_BOUNDS", "prefix indicator dimension exceeds 26");
    }
    const std::uint64_t cap = static_cast<std::uint64_t>(1ULL) << d;
    if (static_cast<std::uint64_t>(L) > cap) {
        throw UnitProofError("ERR_BOUNDS", "prefix indicator L exceeds 2^d");
    }
    if (L == 0U) return fr_zero();
    if (static_cast<std::uint64_t>(L) == cap) return fr_one();

    // Iterative evaluation matching Section 5.1 recursive definition:
    // L <= 2^(k-1): (1 - u[k-1]) * prefix(L, u[0..k-2])
    // L >  2^(k-1): (1 - u[k-1]) + u[k-1] * prefix(L - 2^(k-1), u[0..k-2])
    UnitFr mult = fr_one();
    UnitFr acc = fr_zero();
    std::uint64_t rem = L;
    for (std::size_t bit = d; bit > 0; --bit) {
        const std::uint64_t half = static_cast<std::uint64_t>(1ULL) << (bit - 1U);
        const UnitFr& ub = u[bit - 1U];
        const UnitFr one_minus = fr_sub(fr_one(), ub);
        if (rem == 0ULL) {
            return acc;
        }
        if (rem == (half << 1)) {
            return fr_add(acc, mult);
        }
        if (rem <= half) {
            mult = fr_mul(mult, one_minus);
        } else {
            acc = fr_add(acc, fr_mul(mult, one_minus));
            mult = fr_mul(mult, ub);
            rem -= half;
        }
    }
    if (rem > 0ULL) {
        acc = fr_add(acc, mult);
    }
    return acc;
}

UnitFr unit_eval_eq(const std::vector<UnitFr>& u, const std::vector<UnitFr>& v) {
    if (u.size() != v.size()) {
        throw UnitProofError("ERR_BOUNDS", "unit_eval_eq vector length mismatch");
    }
    UnitFr acc = fr_one();
    const UnitFr one = fr_one();
    for (std::size_t i = 0; i < u.size(); ++i) {
        const UnitFr term = fr_add(
            fr_mul(fr_sub(one, u[i]), fr_sub(one, v[i])),
            fr_mul(u[i], v[i]));
        acc = fr_mul(acc, term);
    }
    return acc;
}

UnitFr unit_eval_eq_zero(const std::vector<UnitFr>& u) {
    UnitFr acc = fr_one();
    const UnitFr one = fr_one();
    for (const UnitFr& x : u) {
        acc = fr_mul(acc, fr_sub(one, x));
    }
    return acc;
}

UnitFr unit_eval_mle_table(const std::vector<UnitFr>& table,
                           const std::vector<UnitFr>& u) {
    if (u.size() > 26U ||
        table.size() != (static_cast<std::size_t>(1U) << u.size())) {
        throw UnitProofError("ERR_BOUNDS", "unit_eval_mle_table size mismatch");
    }
    const std::vector<UnitFr> w = unit_mle_weights(u);
    UnitFr acc = fr_zero();
    for (std::size_t i = 0; i < table.size(); ++i) {
        acc = fr_add(acc, fr_mul(w[i], table[i]));
    }
    return acc;
}

// ---- Public Sentinels (Section 5.1) ----

UnitFr unit_eval_public_sentinel(const UnitPublicTables& tables,
                                 std::uint32_t sentinel_tid,
                                 std::uint32_t req_rows,
                                 std::uint32_t req_cols,
                                 const std::vector<UnitFr>& u_col,
                                 const std::vector<UnitFr>& u_row) {
    switch (sentinel_tid) {
        case kPubZero:
            return fr_zero();

        case kPubOnes: {
            if ((req_rows == kUnitS1HiddenDim && req_cols == 1U) ||
                (req_rows == 1U && req_cols == kUnitS1HiddenDim)) {
                return fr_one();
            }
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "PUB_ONES requires (4096,1) or (1,4096)");
        }

        case kPubOnesS: {
            if ((req_rows == kUnitS1SeqLen && req_cols == 1U) ||
                (req_rows == 1U && req_cols == kUnitS1SeqLen)) {
                return fr_one();
            }
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "PUB_ONES_S requires (64,1) or (1,64)");
        }

        case kPubCausalMask: {
            if (req_rows != kUnitS1SeqLen || req_cols != kUnitS1SeqLen ||
                u_col.size() != 6U || u_row.size() != 6U) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_CAUSAL_MASK requires (64,64) and 6+6 coords");
            }
            const std::vector<UnitFr> w_col = unit_mle_weights(u_col);
            const std::vector<UnitFr> w_row = unit_mle_weights(u_row);
            UnitFr col_prefix = fr_zero();
            UnitFr total = fr_zero();
            for (std::size_t r = 0; r < 64U; ++r) {
                col_prefix = fr_add(col_prefix, w_col[r]);
                total = fr_add(total, fr_mul(w_row[r], col_prefix));
            }
            return total;
        }

        case kPubRopeCos:
        case kPubRopeSinFwd:
        case kPubRopeSinInv: {
            if ((req_rows != 64U && req_rows != 128U) ||
                req_cols != kUnitS1HiddenDim ||
                u_col.size() != 12U ||
                u_row.size() != unit_log2_pow2(req_rows)) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_ROPE_* requires (T,4096) with matching coords");
            }
            std::vector<UnitFr> pt(12);
            for (std::size_t i = 0; i < 6U; ++i) pt[i] = u_col[i];
            for (std::size_t i = 0; i < 6U; ++i) pt[6U + i] = u_row[i];
            if (sentinel_tid == kPubRopeCos) {
                return unit_eval_mle_table(tables.rope_cos_fr, pt);
            }
            const UnitFr base_sin = unit_eval_mle_table(tables.rope_sin_fr, pt);
            const UnitFr two_uhalf = fr_add(u_col[6], u_col[6]);
            const UnitFr sign = (sentinel_tid == kPubRopeSinFwd)
                                    ? fr_sub(two_uhalf, fr_one())
                                    : fr_sub(fr_one(), two_uhalf);
            return fr_mul(sign, base_sin);
        }

        case kPubRmsTarget: {
            if (req_rows != 1U || (req_cols != 64U && req_cols != 128U) ||
                !u_row.empty() || u_col.size() != unit_log2_pow2(req_cols)) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "PUB_RMS_TARGET requires (1,T) with matching coords");
            }
            // 4 * 4096 * 65536^4 = 2^78 = 0x40000000000000000000
            const unsigned __int128 target = static_cast<unsigned __int128>(1ULL) << 78;
            return unit_fr_from_u128(target);
        }

        default:
            throw UnitProofError("ERR_UNKNOWN_TENSOR_ID",
                                 "unknown public sentinel tensor_id");
    }
}

// ---- Lookup Table Evaluations with Montgomery Batch Inversion ----

UnitLookupTableEval unit_eval_range_table(std::int32_t table_low,
                                          std::uint32_t table_N,
                                          const UnitFr& beta,
                                          const std::vector<UnitFr>& v2) {
    if (!unit_is_pow2(table_N) || table_N < 2U || table_N > kUnitMaxPhysElems ||
        v2.size() != unit_log2_pow2(table_N)) {
        throw UnitProofError("ERR_LOOKUP_RANGE_MISMATCH",
                             "invalid range table size or v2 dimension");
    }
    const std::vector<UnitFr> w = unit_mle_weights(v2);

    // Build denominators denom[i] = (table_low + i) + beta and check zero!
    std::vector<UnitFr> denoms(table_N);
    std::vector<UnitFr> prefix(table_N);
    const UnitFr one = fr_one();
    UnitFr cur_val = unit_fr_from_i64(table_low);
    UnitFr running = one;
    for (std::uint32_t i = 0; i < table_N; ++i) {
        const UnitFr d = fr_add(cur_val, beta);
        if (fr_is_zero(d)) {
            throw UnitProofError("ERR_LOOKUP_ZERO_DENOM",
                                 "range table denominator T[i] + beta == 0");
        }
        denoms[i] = d;
        running = fr_mul(running, d);
        prefix[i] = running;
        cur_val = fr_add(cur_val, one);
    }

    // Closed-form T(v2) = table_low + sum_{b=0}^{n-1} 2^b * v2[b].
    UnitFr T_eval = unit_fr_from_i64(table_low);
    UnitFr pow2 = one;
    for (std::size_t b = 0; b < v2.size(); ++b) {
        T_eval = fr_add(T_eval, fr_mul(pow2, v2[b]));
        pow2 = fr_add(pow2, pow2);
    }

    // Montgomery batch inversion for B(v2) = sum_i w[i] / (T[i] + beta).
    UnitFr acc_inv = fr_inv(running);
    UnitFr B_eval = fr_zero();
    for (std::size_t idx = table_N; idx > 0; --idx) {
        const std::size_t i = idx - 1U;
        const UnitFr inv_i =
            (i > 0U) ? fr_mul(prefix[i - 1U], acc_inv) : acc_inv;
        B_eval = fr_add(B_eval, fr_mul(w[i], inv_i));
        acc_inv = fr_mul(acc_inv, denoms[i]);
    }
    return UnitLookupTableEval{T_eval, B_eval};
}

UnitLookupTableEval unit_eval_mapping_table(const UnitPublicTables& tables,
                                            std::uint16_t table_id,
                                            const UnitFr& r_c,
                                            const UnitFr& beta,
                                            const std::vector<UnitFr>& v2) {
    const std::uint32_t table_N = tables.table_size(table_id);
    const std::int32_t table_low = tables.table_low(table_id);
    const std::vector<UnitFr>& M = tables.table_output_fr(table_id);
    if (v2.size() != unit_log2_pow2(table_N)) {
        throw UnitProofError("ERR_LOOKUP_TABLE_EVAL",
                             "mapping table v2 dimension mismatch");
    }
    const std::vector<UnitFr> w = unit_mle_weights(v2);

    std::vector<UnitFr> denoms(table_N);
    std::vector<UnitFr> prefix(table_N);
    const UnitFr one = fr_one();
    UnitFr cur_in = unit_fr_from_i64(table_low);
    UnitFr running = one;
    UnitFr T_com_eval = fr_zero();
    for (std::uint32_t i = 0; i < table_N; ++i) {
        const UnitFr t_com = fr_add(cur_in, fr_mul(r_c, M[i]));
        T_com_eval = fr_add(T_com_eval, fr_mul(w[i], t_com));
        const UnitFr d = fr_add(t_com, beta);
        if (fr_is_zero(d)) {
            throw UnitProofError("ERR_LOOKUP_ZERO_DENOM",
                                 "mapping table denominator T_com[i] + beta == 0");
        }
        denoms[i] = d;
        running = fr_mul(running, d);
        prefix[i] = running;
        cur_in = fr_add(cur_in, one);
    }

    UnitFr acc_inv = fr_inv(running);
    UnitFr B_eval = fr_zero();
    for (std::size_t idx = table_N; idx > 0; --idx) {
        const std::size_t i = idx - 1U;
        const UnitFr inv_i =
            (i > 0U) ? fr_mul(prefix[i - 1U], acc_inv) : acc_inv;
        B_eval = fr_add(B_eval, fr_mul(w[i], inv_i));
        acc_inv = fr_mul(acc_inv, denoms[i]);
    }
    return UnitLookupTableEval{T_com_eval, B_eval};
}

// ---- Unified TensorView Resolution ----

UnitResolvedViewOpening unit_resolve_view_opening(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    std::uint32_t req_rows,
    std::uint32_t req_cols,
    const std::vector<UnitFr>& u_col,
    const std::vector<UnitFr>& u_row,
    std::uint32_t batch_size) {
    view.validate_syntax();
    if (view.is_public_sentinel()) {
        throw UnitProofError("ERR_VIEW_MISMATCH",
                             "unit_resolve_view_opening called on public sentinel");
    }
    if (view.tensor_id != meta.tensor_id) {
        throw UnitProofError("ERR_VIEW_MISMATCH", "TensorView tensor_id mismatch");
    }
    const UnitLayoutKind layout = static_cast<UnitLayoutKind>(meta.layout_kind);
    const std::uint32_t d_c_phys = unit_log2_pow2(meta.phys_cols);
    const std::uint32_t d_r_phys = unit_log2_pow2(meta.phys_rows);

    const std::vector<UnitFr>& q_col = view.is_transposed() ? u_row : u_col;
    const std::vector<UnitFr>& q_row = view.is_transposed() ? u_col : u_row;
    const std::uint32_t eff_rows = view.is_transposed() ? req_cols : req_rows;
    const std::uint32_t eff_cols = view.is_transposed() ? req_rows : req_cols;

    UnitResolvedViewOpening res{};
    res.scale = fr_one();
    res.addend = fr_zero();

    switch (view.view_mode) {
        case kViewDirect: {
            if (layout == UnitLayoutKind::Padded2D) {
                if (eff_rows != meta.logical_rows || eff_cols != meta.logical_cols) {
                    throw UnitProofError("ERR_VIEW_MISMATCH",
                                         "VIEW_DIRECT logical shape mismatch");
                }
                if (q_col.size() != d_c_phys || q_row.size() != d_r_phys) {
                    throw UnitProofError("ERR_VIEW_MISMATCH",
                                         "VIEW_DIRECT coordinate length mismatch");
                }
                res.p_col = q_col;
                res.p_row = q_row;
                return res;
            }
            // LAYOUT_FLAT_FOLDED: logical dims are powers of 2; flatten u_col || u_row
            // and split by physical width (Section 4.2).
            if (eff_rows != meta.logical_rows || eff_cols != meta.logical_cols) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_DIRECT flat-folded logical shape mismatch");
            }
            const std::uint32_t d_c_log = unit_log2_pow2(meta.logical_cols);
            const std::uint32_t d_r_log = unit_log2_pow2(meta.logical_rows);
            if (q_col.size() != d_c_log || q_row.size() != d_r_log) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_DIRECT flat-folded coordinate length mismatch");
            }
            unit_split_layout_point(layout, meta.phys_rows, meta.phys_cols,
                                    q_col, q_row, res.p_col, res.p_row);
            return res;
        }

        case kViewRowBroadcast: {
            if (layout != UnitLayoutKind::Padded2D || meta.logical_rows != 1U ||
                view.param0 != eff_rows || view.param1 != eff_cols ||
                meta.logical_cols != view.param0) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_BROADCAST shape/source mismatch");
            }
            const std::uint32_t cp =
                std::max<std::uint32_t>(2U, unit_next_pow2_u32(view.param1));
            const std::uint32_t d_c_req = unit_log2_pow2(cp);
            if (q_row.size() != d_c_phys || q_col.size() != d_c_req) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_BROADCAST coordinate length mismatch");
            }
            res.p_col = q_row;
            res.p_row.clear();
            if (view.param1 < cp) {
                res.scale = unit_eval_prefix_indicator(view.param1, q_col);
            }
            return res;
        }

        case kViewColBroadcast: {
            if (layout != UnitLayoutKind::Padded2D || meta.logical_rows != 1U ||
                view.param0 != eff_rows || view.param1 != eff_cols ||
                meta.logical_cols != view.param1) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_COL_BROADCAST shape/source mismatch");
            }
            const std::uint32_t rp =
                (view.param0 == 1U) ? 1U : unit_next_pow2_u32(view.param0);
            const std::uint32_t d_r_req = unit_log2_pow2(rp);
            if (q_col.size() != d_c_phys || q_row.size() != d_r_req) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_COL_BROADCAST coordinate length mismatch");
            }
            res.p_col = q_col;
            res.p_row.clear();
            if (view.param0 < rp) {
                res.scale = unit_eval_prefix_indicator(view.param0, q_row);
            }
            return res;
        }

        case kViewConstPad: {
            if (layout != UnitLayoutKind::Padded2D) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_CONST_PAD requires LAYOUT_2D_PADDED source");
            }
            std::vector<UnitFr> p_flat;
            p_flat.reserve(q_col.size() + q_row.size());
            p_flat.insert(p_flat.end(), q_col.begin(), q_col.end());
            p_flat.insert(p_flat.end(), q_row.begin(), q_row.end());
            const std::uint32_t K = view.param0;
            if (K > kUnitMaxTotalBits || p_flat.size() != K ||
                K < d_c_phys + d_r_phys) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_CONST_PAD query length K invalid");
            }
            res.p_col.assign(p_flat.begin(), p_flat.begin() + d_c_phys);
            res.p_row.assign(p_flat.begin() + d_c_phys,
                             p_flat.begin() + d_c_phys + d_r_phys);
            std::vector<UnitFr> p_ext(p_flat.begin() + d_c_phys + d_r_phys,
                                      p_flat.end());
            const UnitFr eq_ext = unit_eval_eq_zero(p_ext);
            const UnitFr ind_col =
                unit_eval_prefix_indicator(meta.logical_cols, res.p_col);
            const UnitFr ind_row =
                unit_eval_prefix_indicator(meta.logical_rows, res.p_row);
            const UnitFr chi_live = fr_mul(fr_mul(ind_col, ind_row), eq_ext);
            res.scale = eq_ext;
            res.addend = fr_mul(view.pad_const, fr_sub(fr_one(), chi_live));
            return res;
        }

        case kViewHeadSlice: {
            if (batch_size != 1U && batch_size != 2U) {
                throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                                     "invalid batch_size for VIEW_HEAD_SLICE");
            }
            if (layout != UnitLayoutKind::Padded2D ||
                meta.logical_rows != batch_size * kUnitS1SeqLen ||
                meta.logical_cols != kUnitS1HiddenDim ||
                eff_rows != kUnitS1SeqLen || eff_cols != kUnitS1HeadDim ||
                view.param0 >= batch_size || view.param1 >= kUnitS1NumHeads) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_HEAD_SLICE shape or (b,h) out of bounds");
            }
            if (q_col.size() != 7U || q_row.size() != 6U) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_HEAD_SLICE requires 7 col + 6 row coords");
            }
            res.p_col = q_col;
            append_bits_lsb(res.p_col, view.param1, 5U);
            res.p_row = q_row;
            const std::uint32_t b_bits = unit_log2_pow2(batch_size);
            append_bits_lsb(res.p_row, view.param0, b_bits);
            return res;
        }

        case kViewBhsSlice: {
            if (batch_size != 1U && batch_size != 2U) {
                throw UnitProofError("ERR_UNSUPPORTED_SCOPE",
                                     "invalid batch_size for VIEW_BHS_SLICE");
            }
            if (layout != UnitLayoutKind::Padded2D ||
                meta.logical_rows != batch_size * kUnitS1NumHeads * kUnitS1SeqLen ||
                meta.logical_cols != kUnitS1SeqLen ||
                eff_rows != kUnitS1SeqLen || eff_cols != kUnitS1SeqLen ||
                view.param0 >= batch_size || view.param1 >= kUnitS1NumHeads) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_BHS_SLICE shape or (b,h) out of bounds");
            }
            if (q_col.size() != 6U || q_row.size() != 6U) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_BHS_SLICE requires 6 col + 6 row coords");
            }
            res.p_col = q_col;
            res.p_row = q_row;
            append_bits_lsb(res.p_row, view.param1, 5U);
            const std::uint32_t b_bits = unit_log2_pow2(batch_size);
            append_bits_lsb(res.p_row, view.param0, b_bits);
            return res;
        }

        case kViewRowSelect: {
            if (layout != UnitLayoutKind::Padded2D) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_SELECT requires LAYOUT_2D_PADDED source");
            }
            const std::uint32_t block_idx = view.param0;
            const std::uint32_t block_rows = view.param1;
            if (block_rows == 0U || !unit_is_pow2(block_rows) ||
                meta.phys_rows % block_rows != 0U) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_SELECT block_rows must divide phys_rows");
            }
            if (static_cast<std::uint64_t>(block_idx) *
                    static_cast<std::uint64_t>(block_rows) >=
                static_cast<std::uint64_t>(meta.logical_rows)) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_SELECT block_idx * block_rows >= logical_rows");
            }
            if (eff_rows > block_rows || eff_cols > meta.logical_cols) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_SELECT requested slice exceeds block/source");
            }
            const std::uint32_t num_blocks = meta.phys_rows / block_rows;
            const std::uint32_t block_bits = unit_log2_pow2(num_blocks);
            const std::uint32_t q_row_bits = unit_log2_pow2(block_rows);
            if (q_col.size() != d_c_phys || q_row.size() != q_row_bits) {
                throw UnitProofError("ERR_VIEW_MISMATCH",
                                     "VIEW_ROW_SELECT coordinate length mismatch");
            }
            res.p_col = q_col;
            res.p_row = q_row;
            append_bits_lsb(res.p_row, block_idx, block_bits);
            return res;
        }

        default:
            throw UnitProofError("ERR_VIEW_MISMATCH", "unknown view_mode");
    }
}

UnitResolvedViewOpening unit_resolve_flat_view_opening(
    const UnitTensorView& view,
    const UnitTensorMeta& meta,
    const std::vector<UnitFr>& flat_v,
    std::uint32_t batch_size) {
    view.validate_syntax();
    if (view.view_mode == kViewConstPad) {
        return unit_resolve_view_opening(view, meta, meta.logical_rows,
                                         meta.logical_cols, flat_v, {}, batch_size);
    }
    if (view.view_mode == kViewDirect && !view.is_transposed()) {
        const UnitLayoutKind layout = static_cast<UnitLayoutKind>(meta.layout_kind);
        const std::uint32_t d_c =
            (layout == UnitLayoutKind::Padded2D)
                ? unit_log2_pow2(meta.phys_cols)
                : unit_log2_pow2(meta.logical_cols);
        const std::uint32_t d_r =
            (layout == UnitLayoutKind::Padded2D)
                ? unit_log2_pow2(meta.phys_rows)
                : unit_log2_pow2(meta.logical_rows);
        if (flat_v.size() != d_c + d_r) {
            throw UnitProofError("ERR_VIEW_MISMATCH",
                                 "flat lookup VIEW_DIRECT coordinate length mismatch");
        }
        const std::vector<UnitFr> u_col(flat_v.begin(), flat_v.begin() + d_c);
        const std::vector<UnitFr> u_row(flat_v.begin() + d_c, flat_v.end());
        return unit_resolve_view_opening(view, meta, meta.logical_rows,
                                         meta.logical_cols, u_col, u_row, batch_size);
    }
    throw UnitProofError("ERR_VIEW_MISMATCH",
                         "flat lookup query requires VIEW_DIRECT or VIEW_CONST_PAD");
}

// ---- File I/O & Hashing Helpers ----

std::vector<std::uint8_t> unit_read_file_bytes(const std::string& path) {
    if (path.empty()) {
        throw UnitProofError("ERR_IO", "empty input file path");
    }
    // Open once with O_NONBLOCK so FIFOs/devices cannot block, then fstat the
    // exact opened file descriptor to avoid stat->open TOCTOU races.
    struct FdGuard {
        int fd = -1;
        ~FdGuard() noexcept {
            if (fd >= 0) ::close(fd);
        }
    } guard;
    int flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    do {
        guard.fd = ::open(path.c_str(), flags);
    } while (guard.fd < 0 && errno == EINTR);
    if (guard.fd < 0) {
        throw UnitProofError("ERR_IO", "failed to open file for reading: " + path);
    }

    struct stat st{};
    if (::fstat(guard.fd, &st) != 0) {
        throw UnitProofError("ERR_IO", "failed to stat open file descriptor: " + path);
    }
    if (!S_ISREG(st.st_mode)) {
        throw UnitProofError("ERR_IO", "input path is not a regular file: " + path);
    }
    constexpr std::uint64_t kMaxUnitFileBytes = 4ULL << 30;
    if (st.st_size < 0 || static_cast<std::uint64_t>(st.st_size) > kMaxUnitFileBytes) {
        throw UnitProofError("ERR_BOUNDS", "input file size exceeds limit: " + path);
    }

    const std::size_t expected = static_cast<std::size_t>(st.st_size);
    std::vector<std::uint8_t> out;
    out.reserve(expected);
    std::uint8_t chunk[65536];
    for (;;) {
        const ssize_t n = ::read(guard.fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw UnitProofError("ERR_IO", "failed reading file: " + path);
        }
        if (n == 0) break;
        const std::size_t got = static_cast<std::size_t>(n);
        if (static_cast<std::uint64_t>(out.size()) + static_cast<std::uint64_t>(got) >
            kMaxUnitFileBytes) {
            throw UnitProofError("ERR_BOUNDS", "input file grew beyond size limit: " + path);
        }
        out.insert(out.end(), chunk, chunk + got);
    }
    return out;
}

void unit_write_file_bytes(const std::string& path,
                           const std::uint8_t* data,
                           std::size_t len) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) {
        throw UnitProofError("ERR_IO", "failed to open file for writing: " + path);
    }
    if (len > 0) {
        ofs.write(reinterpret_cast<const char*>(data),
                  static_cast<std::streamsize>(len));
    }
    ofs.flush();
    if (!ofs.good()) {
        throw UnitProofError("ERR_IO", "failed writing file: " + path);
    }
}

std::array<std::uint8_t, 32> unit_sha256_bytes(const std::uint8_t* data,
                                               std::size_t len) {
    std::string raw;
    if (len > 0 && data) {
        raw.assign(reinterpret_cast<const char*>(data), len);
    }
    return verilora_sha256::hash(raw);
}

std::string unit_bytes_to_hex(const std::uint8_t* data, std::size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2U);
    for (std::size_t i = 0; i < len; ++i) {
        out[2U * i] = kHex[(data[i] >> 4) & 0x0FU];
        out[2U * i + 1U] = kHex[data[i] & 0x0FU];
    }
    return out;
}

}  // namespace verilora_unit
