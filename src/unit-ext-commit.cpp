#include "unit-ext-commit.hpp"

#include "sha256.hpp"
#include "unit-prf.hpp"

#include <cstring>

namespace verilora_unit {

const std::array<std::uint8_t, 8> kUnitBaseArchiveMagic = {
    'V', 'L', 'U', 'B', 'A', 'S', 'E', 0x01U};
static const std::array<std::uint8_t, 8> kWitnessBoundBaseMagic = {
    'V', 'L', 'U', 'B', 'A', 'S', 'E', 0x02U};
const std::array<std::uint8_t, 8> kUnitDatasetCommitMagic = {
    'V', 'L', 'U', 'D', 'A', 'T', 'A', 0x01U};
const std::array<std::uint8_t, 8> kUnitDatasetCommitMagicV2 = {
    'V', 'L', 'U', 'D', 'A', 'T', 'A', 0x02U};
const std::array<std::uint8_t, 8> kUnitAuditBundleMagic = {
    'V', 'L', 'U', 'B', 'N', 'D', 0x01U, 0x00U};

std::vector<UnitTensorMeta> unit_expected_base_archive_metas(const UnitS2Config& cfg) {
    cfg.validate_bounds();
    const std::uint32_t L = cfg.num_layers;
    const std::uint32_t D = cfg.hidden_dim;
    const std::uint32_t FF = cfg.ffn_dim;
    const std::uint32_t V = cfg.vocab_size;
    const bool sharded = cfg.vocab_sharded2();
    std::vector<UnitTensorMeta> out;
    out.reserve(9U * L + (sharded ? 5U : 3U));

    auto push = [&](std::uint32_t tid, std::uint16_t role, std::uint16_t layer,
                    std::uint32_t lr, std::uint32_t lc) {
        UnitTensorMeta m{};
        m.tensor_id = tid;
        m.role_id = role;
        m.layer_idx = layer;
        m.layout_kind = static_cast<std::uint8_t>(UnitLayoutKind::Padded2D);
        m.logical_rows = lr;
        m.logical_cols = lc;
        unit_compute_phys_shape(UnitLayoutKind::Padded2D, lr, lc, m.phys_rows, m.phys_cols);
        out.push_back(m);
    };

    if (sharded) {
        push(cfg.tid_w_embed(), kRoleWEmbed, kUnitLayerGlobal, cfg.vocab_shard0_rows(), D);
        push(cfg.tid_w_embed_s1(), kRoleWEmbedShard1, kUnitLayerGlobal, cfg.vocab_shard1_rows(), D);
        push(cfg.tid_w_gamma_final(), kRoleWGammaFinal, kUnitLayerGlobal, 1U, D);
        push(cfg.tid_w_lm_head(), kRoleWLmHead, kUnitLayerGlobal, cfg.vocab_shard0_rows(), D);
        push(cfg.tid_w_lm_head_s1(), kRoleWLmHeadShard1, kUnitLayerGlobal, cfg.vocab_shard1_rows(), D);
    } else {
        push(cfg.tid_w_embed(), kRoleWEmbed, kUnitLayerGlobal, V, D);
        push(cfg.tid_w_gamma_final(), kRoleWGammaFinal, kUnitLayerGlobal, 1U, D);
        push(cfg.tid_w_lm_head(), kRoleWLmHead, kUnitLayerGlobal, V, D);
    }
    for (std::uint32_t l = 0; l < L; ++l) {
        const std::uint32_t base = cfg.layer_base_tid(l);
        const std::uint16_t l16 = static_cast<std::uint16_t>(l);
        push(base + 0U, kRoleWGamma1, l16, 1U, D);
        push(base + 1U, kRoleWGamma2, l16, 1U, D);
        push(base + 2U, kRoleWQ, l16, D, D);
        push(base + 3U, kRoleWK, l16, D, D);
        push(base + 4U, kRoleWV, l16, D, D);
        push(base + 5U, kRoleWO, l16, D, D);
        push(base + 6U, kRoleWUp, l16, D, FF);
        push(base + 7U, kRoleWGate, l16, D, FF);
        push(base + 8U, kRoleWDown, l16, FF, D);
    }
    return out;
}

// ---- UnitBaseCommitArchive ----

void UnitBaseCommitArchive::validate(bool verify_points) const {
    const std::uint32_t allowed = kUnitFlagBlindedCommitments | kUnitFlagVocabSharded2;
    if ((flags & ~allowed) != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "VLUBASE flags only allows blinded (0x01) and vocab_sharded2 (0x08)");
    }
    if (witness_bound_blinders && (flags & kUnitFlagBlindedCommitments) == 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS", "VLUBASE v2 requires blinded rows");
    }
    if (generator_suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "VLUBASE requires generator_suite_id == 1");
    }
    if (model_revision.size() > kUnitMaxModelRevisionLen) {
        throw UnitProofError("ERR_BOUNDS", "VLUBASE model_revision exceeds 128 bytes");
    }
    const bool sharded = (flags & kUnitFlagVocabSharded2) != 0U;
    UnitS2Config cfg{};
    cfg.num_layers = num_layers;
    cfg.layer_start = 0U;
    cfg.batch_size = 1U;
    cfg.seq_len = 2U;
    cfg.hidden_dim = hidden_dim;
    cfg.ffn_dim = ffn_dim;
    cfg.num_heads = num_heads;
    cfg.head_dim = head_dim;
    cfg.lora_rank = 2U;
    cfg.vocab_size = vocab_size;
    cfg.is_v13 = sharded;
    cfg.rms_eps_den_raw = UnitS2Config::default_rms_eps_den_raw(hidden_dim);
    cfg.attn_scale_q = UnitS2Config::expected_attn_scale_q(head_dim);
    cfg.validate_bounds();
    if (cfg.vocab_sharded2() != sharded) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "VLUBASE kUnitFlagVocabSharded2 disagrees with (vocab_size, hidden_dim)");
    }

    const std::vector<UnitTensorMeta> expected = unit_expected_base_archive_metas(cfg);
    if (tensors.size() != expected.size()) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                             "VLUBASE tensor_count mismatch");
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto& got = tensors[i].meta;
        const auto& exp = expected[i];
        if (got.role_id != exp.role_id || got.layer_idx != exp.layer_idx ||
            got.layout_kind != exp.layout_kind ||
            got.logical_rows != exp.logical_rows || got.logical_cols != exp.logical_cols ||
            got.phys_rows != exp.phys_rows || got.phys_cols != exp.phys_cols) {
            throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                                 "VLUBASE tensor[" + std::to_string(i) + "] metadata mismatch");
        }
        tensors[i].validate(exp.layer_idx, verify_points);
    }
}

std::vector<std::uint8_t> UnitBaseCommitArchive::serialize() const {
    validate(true);
    UnitByteWriter w;
    const auto& magic = witness_bound_blinders ? kWitnessBoundBaseMagic : kUnitBaseArchiveMagic;
    w.write_bytes(magic.data(), magic.size());
    w.write_u32(flags);
    w.write_u16(generator_suite_id);
    w.write_u16(0U);
    w.write_u32(num_layers);
    w.write_u32(hidden_dim);
    w.write_u32(ffn_dim);
    w.write_u32(num_heads);
    w.write_u32(head_dim);
    w.write_u32(vocab_size);
    w.write_bytes(model_digest.data(), model_digest.size());
    w.write_len_string(model_revision, kUnitMaxModelRevisionLen);
    w.write_u32(static_cast<std::uint32_t>(tensors.size()));
    for (const UnitTensorDecl& td : tensors) {
        td.serialize(w);
    }
    return w.buf;
}

UnitBaseCommitArchive UnitBaseCommitArchive::deserialize(const std::uint8_t* data,
                                                         std::size_t len) {
    UnitByteReader r(data, len);
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_MAGIC_OR_VERSION");
    if (magic != kUnitBaseArchiveMagic && magic != kWitnessBoundBaseMagic) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLUBASE magic");
    }
    UnitBaseCommitArchive a{};
    a.witness_bound_blinders = (magic == kWitnessBoundBaseMagic);
    a.flags = r.read_u32("ERR_EXT_BASE_MISMATCH");
    a.generator_suite_id = r.read_u16("ERR_EXT_BASE_MISMATCH");
    const std::uint16_t reserved = r.read_u16("ERR_EXT_BASE_MISMATCH");
    if (reserved != 0U) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH", "non-zero reserved field in VLUBASE");
    }
    a.num_layers = r.read_u32("ERR_EXT_BASE_MISMATCH");
    a.hidden_dim = r.read_u32("ERR_EXT_BASE_MISMATCH");
    a.ffn_dim = r.read_u32("ERR_EXT_BASE_MISMATCH");
    a.num_heads = r.read_u32("ERR_EXT_BASE_MISMATCH");
    a.head_dim = r.read_u32("ERR_EXT_BASE_MISMATCH");
    a.vocab_size = r.read_u32("ERR_EXT_BASE_MISMATCH");
    r.read_bytes(a.model_digest.data(), a.model_digest.size(), "ERR_EXT_BASE_MISMATCH");
    a.model_revision = r.read_len_string(kUnitMaxModelRevisionLen, "ERR_EXT_BASE_MISMATCH");

    if (a.num_layers == 0U || a.num_layers > kUnitS2MaxLayers) {
        throw UnitProofError("ERR_BOUNDS", "VLUBASE num_layers out of bounds");
    }
    const bool sharded = (a.flags & kUnitFlagVocabSharded2) != 0U;
    const std::uint32_t global_count = sharded ? 5U : 3U;
    const std::uint32_t tc = r.read_u32("ERR_EXT_BASE_MISMATCH");
    if (tc != 9U * a.num_layers + global_count) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH", "VLUBASE tensor_count mismatch");
    }
    a.tensors.reserve(tc);
    for (std::uint32_t i = 0; i < tc; ++i) {
        const std::uint32_t exp_layer =
            (i < global_count) ? static_cast<std::uint32_t>(kUnitLayerGlobal)
                               : ((i - global_count) / 9U);
        a.tensors.push_back(UnitTensorDecl::deserialize(r, exp_layer));
    }
    r.expect_eof();
    a.validate(false);
    return a;
}

UnitBaseCommitArchive UnitBaseCommitArchive::deserialize_file(
    const std::string& path,
    std::array<std::uint8_t, 32>* sha256_out) {
    const std::vector<std::uint8_t> bytes = unit_read_file_bytes(path);
    if (sha256_out) {
        *sha256_out = unit_sha256_bytes(bytes.data(), bytes.size());
    }
    return deserialize(bytes.data(), bytes.size());
}

void UnitBaseCommitArchive::verify_matches_statement(
    const UnitStatementV11& stmt,
    const std::array<std::uint8_t, 32>& archive_sha256) const {
    if (!stmt.has_external_bindings()) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "statement does not enable external bindings");
    }
    if (stmt.external_ext.base_archive_sha256 != archive_sha256) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                             "VLUBASE SHA-256 does not match statement external_ext");
    }
    const bool expect_blinded = stmt.is_blinded();
    const bool archive_blinded = (flags & kUnitFlagBlindedCommitments) != 0U;
    if (expect_blinded != archive_blinded) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                             "VLUBASE blinding mode disagrees with statement flags");
    }
    if (num_layers != stmt.cfg.num_layers || hidden_dim != stmt.cfg.hidden_dim ||
        ffn_dim != stmt.cfg.ffn_dim || num_heads != stmt.cfg.num_heads ||
        head_dim != stmt.cfg.head_dim || vocab_size != stmt.cfg.vocab_size ||
        model_digest != stmt.model_digest || model_revision != stmt.model_revision) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                             "VLUBASE model parameters or digest mismatch");
    }
    const bool expect_sharded = stmt.cfg.vocab_sharded2();
    const bool archive_sharded = (flags & kUnitFlagVocabSharded2) != 0U;
    if (expect_sharded != archive_sharded) {
        throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                             "VLUBASE vocab sharding mode disagrees with statement");
    }
    auto check_decl = [&](const UnitTensorDecl& expected, std::uint32_t stmt_tid,
                          const std::string& label) {
        if (stmt_tid >= stmt.boundaries.size()) {
            throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                                 "statement boundary index out of range for " + label);
        }
        const UnitTensorDecl& got = stmt.boundaries[stmt_tid];
        if (got.meta.role_id != expected.meta.role_id ||
            got.meta.layer_idx != expected.meta.layer_idx ||
            got.meta.layout_kind != expected.meta.layout_kind ||
            got.meta.logical_rows != expected.meta.logical_rows ||
            got.meta.logical_cols != expected.meta.logical_cols ||
            got.meta.phys_rows != expected.meta.phys_rows ||
            got.meta.phys_cols != expected.meta.phys_cols ||
            got.row_commitments != expected.row_commitments) {
            throw UnitProofError("ERR_EXT_BASE_MISMATCH",
                                 "base weight commitment mismatch for " + label);
        }
    };
    std::uint32_t gcount = 3U;
    if (expect_sharded) {
        gcount = 5U;
        check_decl(tensors[0], stmt.cfg.tid_w_embed(), "W_EMBED_S0");
        check_decl(tensors[1], stmt.cfg.tid_w_embed_s1(), "W_EMBED_S1");
        check_decl(tensors[2], stmt.cfg.tid_w_gamma_final(), "W_GAMMA_FINAL");
        check_decl(tensors[3], stmt.cfg.tid_w_lm_head(), "W_LM_HEAD_S0");
        check_decl(tensors[4], stmt.cfg.tid_w_lm_head_s1(), "W_LM_HEAD_S1");
    } else {
        check_decl(tensors[0], stmt.cfg.tid_w_embed(), "W_EMBED");
        check_decl(tensors[1], stmt.cfg.tid_w_gamma_final(), "W_GAMMA_FINAL");
        check_decl(tensors[2], stmt.cfg.tid_w_lm_head(), "W_LM_HEAD");
    }
    for (std::uint32_t l = 0; l < num_layers; ++l) {
        const std::uint32_t base = stmt.cfg.layer_base_tid(l);
        for (std::uint32_t k = 0; k < 9U; ++k) {
            check_decl(tensors[gcount + l * 9U + k], base + k,
                       "layer[" + std::to_string(l) + "].base[" + std::to_string(k) + "]");
        }
    }
}

// ---- UnitDatasetCommit ----

std::array<std::uint8_t, 32> unit_compute_dataset_digest(
    std::uint32_t num_samples,
    std::uint32_t seq_len,
    std::uint32_t vocab_size,
    const std::vector<std::uint32_t>& sample_tokens,
    const std::vector<std::uint32_t>& sample_targets) {
    const std::size_t expected =
        static_cast<std::size_t>(num_samples) * static_cast<std::size_t>(seq_len);
    if (sample_tokens.size() != expected || sample_targets.size() != expected) {
        throw UnitProofError("ERR_BOUNDS", "dataset token/target vector size mismatch");
    }
    UnitByteWriter w;
    static const char kDom[] = "VeriLoRA-Dataset-v1|";
    w.write_bytes(kDom, sizeof(kDom) - 1U);
    w.write_u32(num_samples);
    w.write_u32(seq_len);
    w.write_u32(vocab_size);
    for (std::uint32_t v : sample_tokens) w.write_u32(v);
    for (std::uint32_t v : sample_targets) w.write_u32(v);
    return unit_sha256_bytes(w.buf.data(), w.buf.size());
}

void UnitDatasetCommit::validate(bool verify_points) const {
    if (is_v2 && flags != kUnitFlagBlindedCommitments) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "VLUDATA v2 requires blinded commitments (flags == 0x01)");
    }
    if ((flags & ~kUnitFlagBlindedCommitments) != 0U) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "VLUDATA flags only allows bit 0 (blinded)");
    }
    if (generator_suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "VLUDATA requires generator_suite_id == 1");
    }
    if (num_samples == 0U || num_samples > kUnitMaxPhysRows) {
        throw UnitProofError("ERR_BOUNDS", "VLUDATA num_samples out of bounds");
    }
    const std::uint32_t exp_pr = unit_next_pow2_u32(num_samples);
    if (phys_rows != exp_pr || phys_rows > kUnitMaxPhysRows) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUDATA phys_rows != next_pow2(num_samples)");
    }
    if (seq_len < 2U || !unit_is_pow2(seq_len) ||
        static_cast<std::uint64_t>(seq_len) * 2ULL > kUnitMaxPhysCols) {
        throw UnitProofError("ERR_BOUNDS", "VLUDATA seq_len invalid or 2*S > 32768");
    }
    if (vocab_size < 2U || vocab_size > kUnitMaxPhysCols) {
        throw UnitProofError("ERR_BOUNDS", "VLUDATA vocab_size out of bounds");
    }
    if (row_commitments.size() != phys_rows) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUDATA row_commitments.size() != phys_rows");
    }
    if (verify_points) {
        g1_validate_batch_or_throw(row_commitments);
    }
}

std::vector<std::uint8_t> UnitDatasetCommit::serialize() const {
    validate(true);
    UnitByteWriter w;
    const auto& magic = is_v2 ? kUnitDatasetCommitMagicV2 : kUnitDatasetCommitMagic;
    w.write_bytes(magic.data(), magic.size());
    w.write_u32(flags);
    w.write_u16(generator_suite_id);
    w.write_u16(0U);
    w.write_u32(num_samples);
    w.write_u32(phys_rows);
    w.write_u32(seq_len);
    w.write_u32(vocab_size);
    w.write_bytes(dataset_digest.data(), dataset_digest.size());
    w.write_g1_batch(row_commitments);
    return w.buf;
}

UnitDatasetCommit UnitDatasetCommit::deserialize(const std::uint8_t* data, std::size_t len) {
    UnitByteReader r(data, len);
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_MAGIC_OR_VERSION");
    if (magic != kUnitDatasetCommitMagic && magic != kUnitDatasetCommitMagicV2) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLUDATA magic");
    }
    UnitDatasetCommit d{};
    d.is_v2 = (magic == kUnitDatasetCommitMagicV2);
    d.flags = r.read_u32("ERR_EXT_DATA_MISMATCH");
    d.generator_suite_id = r.read_u16("ERR_EXT_DATA_MISMATCH");
    const std::uint16_t reserved = r.read_u16("ERR_EXT_DATA_MISMATCH");
    if (reserved != 0U) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH", "non-zero reserved in VLUDATA");
    }
    d.num_samples = r.read_u32("ERR_EXT_DATA_MISMATCH");
    d.phys_rows = r.read_u32("ERR_EXT_DATA_MISMATCH");
    d.seq_len = r.read_u32("ERR_EXT_DATA_MISMATCH");
    d.vocab_size = r.read_u32("ERR_EXT_DATA_MISMATCH");
    r.read_bytes(d.dataset_digest.data(), d.dataset_digest.size(), "ERR_EXT_DATA_MISMATCH");
    if (d.phys_rows == 0U || d.phys_rows > kUnitMaxPhysRows) {
        throw UnitProofError("ERR_BOUNDS", "VLUDATA phys_rows out of bounds");
    }
    d.row_commitments = r.read_g1_batch(d.phys_rows);
    r.expect_eof();
    d.validate(false);
    return d;
}

UnitDatasetCommit UnitDatasetCommit::deserialize_file(
    const std::string& path,
    std::array<std::uint8_t, 32>* sha256_out) {
    const std::vector<std::uint8_t> bytes = unit_read_file_bytes(path);
    if (sha256_out) {
        *sha256_out = unit_sha256_bytes(bytes.data(), bytes.size());
    }
    return deserialize(bytes.data(), bytes.size());
}

UnitDatasetCommit unit_commit_dataset_cpu(
    std::uint32_t num_samples,
    std::uint32_t seq_len,
    std::uint32_t vocab_size,
    const std::vector<std::uint32_t>& sample_tokens,
    const std::vector<std::uint32_t>& sample_targets,
    const std::string& blinding_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind) {
    if (num_samples == 0U || num_samples > kUnitMaxPhysRows ||
        seq_len < 2U || !unit_is_pow2(seq_len) ||
        static_cast<std::uint64_t>(seq_len) * 2ULL > kUnitMaxPhysCols) {
        throw UnitProofError("ERR_BOUNDS", "invalid dataset dimensions");
    }
    const std::size_t expected =
        static_cast<std::size_t>(num_samples) * static_cast<std::size_t>(seq_len);
    if (sample_tokens.size() != expected || sample_targets.size() != expected) {
        throw UnitProofError("ERR_BOUNDS", "dataset tokens/targets length mismatch");
    }
    for (std::size_t i = 0; i < expected; ++i) {
        if (sample_tokens[i] >= vocab_size || sample_targets[i] >= vocab_size) {
            throw UnitProofError("ERR_STATEMENT_SCHEMA", "dataset token/target >= vocab_size");
        }
    }

    const std::uint32_t phys_rows = unit_next_pow2_u32(num_samples);
    const std::uint32_t width = 2U * seq_len;
    if (static_cast<std::uint64_t>(phys_rows) * static_cast<std::uint64_t>(width) >
        kUnitMaxPhysElems) {
        throw UnitProofError("ERR_BOUNDS",
                             "dataset phys_rows * (2 * seq_len) exceeds 2^26 element limit");
    }
    const std::array<std::uint8_t, 32> digest = unit_compute_dataset_digest(
        num_samples, seq_len, vocab_size, sample_tokens, sample_targets);

    std::vector<UnitFr> mat(static_cast<std::size_t>(phys_rows) * width, fr_zero());
    for (std::uint32_t u = 0; u < num_samples; ++u) {
        for (std::uint32_t t = 0; t < seq_len; ++t) {
            mat[static_cast<std::size_t>(u) * width + t] =
                fr_from_u64(sample_tokens[static_cast<std::size_t>(u) * seq_len + t]);
            mat[static_cast<std::size_t>(u) * width + seq_len + t] =
                fr_from_u64(sample_targets[static_cast<std::size_t>(u) * seq_len + t]);
        }
    }

    UnitDatasetCommit out{};
    out.flags = blinding_key.empty() ? 0U : kUnitFlagBlindedCommitments;
    out.generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    out.num_samples = num_samples;
    out.phys_rows = phys_rows;
    out.seq_len = seq_len;
    out.vocab_size = vocab_size;
    out.dataset_digest = digest;
    if (blinding_key.empty()) {
        out.row_commitments = unit_commit_rows_cpu(G_col, mat, phys_rows, width);
    } else {
        const std::vector<UnitFr> blinders =
            unit_derive_data_blinders(blinding_key, digest, phys_rows);
        out.row_commitments =
            unit_commit_rows_blinded_cpu(G_col, H_blind, mat, blinders, phys_rows, width);
    }
    return out;
}

std::array<std::uint8_t, 32> unit_compute_dataset_id_v2(
    const std::string& data_key,
    const std::array<std::uint8_t, 32>& canonical_digest) {
    if (data_key.empty()) {
        throw UnitProofError("ERR_BOUNDS", "VLUDATA v2 requires non-empty data_key");
    }
    std::string msg = "VeriLoRA-DatasetId-v2|";
    msg.append(reinterpret_cast<const char*>(canonical_digest.data()), canonical_digest.size());
    return unit_hmac_sha256(
        data_key, reinterpret_cast<const std::uint8_t*>(msg.data()), msg.size());
}

UnitDatasetCommit unit_commit_dataset_v2_cpu(
    std::uint32_t num_samples,
    std::uint32_t seq_len,
    std::uint32_t vocab_size,
    const std::vector<std::uint32_t>& sample_tokens,
    const std::vector<std::uint32_t>& sample_targets,
    const std::string& data_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind) {
    if (data_key.empty()) {
        throw UnitProofError("ERR_BOUNDS", "VLUDATA v2 requires non-empty data_key");
    }
    UnitDatasetCommit out = unit_commit_dataset_cpu(
        num_samples, seq_len, vocab_size, sample_tokens, sample_targets,
        "", G_col, H_blind);
    const std::array<std::uint8_t, 32> keyed_id =
        unit_compute_dataset_id_v2(data_key, out.dataset_digest);

    const std::uint32_t width = 2U * seq_len;
    std::vector<UnitFr> mat(static_cast<std::size_t>(out.phys_rows) * width, fr_zero());
    for (std::uint32_t u = 0; u < num_samples; ++u) {
        for (std::uint32_t t = 0; t < seq_len; ++t) {
            mat[static_cast<std::size_t>(u) * width + t] =
                fr_from_u64(sample_tokens[static_cast<std::size_t>(u) * seq_len + t]);
            mat[static_cast<std::size_t>(u) * width + seq_len + t] =
                fr_from_u64(sample_targets[static_cast<std::size_t>(u) * seq_len + t]);
        }
    }
    const std::vector<UnitFr> blinders =
        unit_derive_data_blinders(data_key, keyed_id, out.phys_rows);
    out.is_v2 = true;
    out.flags = kUnitFlagBlindedCommitments;
    out.dataset_digest = keyed_id;
    out.row_commitments =
        unit_commit_rows_blinded_cpu(G_col, H_blind, mat, blinders, out.phys_rows, width);
    return out;
}

// ---- UnitAuditBundle ----

void UnitAuditBundle::validate(bool verify_points) const {
    if (generator_suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "VLUBND requires generator_suite_id == 1");
    }
    if (num_layers == 0U || num_layers > kUnitS2MaxLayers ||
        lora_rows_per_mat == 0U || lora_rows_per_mat > kUnitMaxPhysRows ||
        !unit_is_pow2(lora_rows_per_mat)) {
        throw UnitProofError("ERR_BOUNDS", "VLUBND layer/row dimensions invalid");
    }
    if (step_id == 0ULL || kappa == 0ULL || sample_indices.empty() ||
        !unit_is_pow2(sample_indices.size())) {
        throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                             "VLUBND requires step_id >= 1, kappa >= 1, pow2 sample_indices");
    }
    const std::size_t total =
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(lora_rows_per_mat);
    if (state_A.size() != total || state_B.size() != total ||
        scaled_grad_A.size() != total || scaled_grad_B.size() != total) {
        throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                             "VLUBND commitment vector length mismatch");
    }
    if (verify_points) {
        g1_validate_batch_or_throw(state_A);
        g1_validate_batch_or_throw(state_B);
        g1_validate_batch_or_throw(scaled_grad_A);
        g1_validate_batch_or_throw(scaled_grad_B);
    }
}

std::vector<std::uint8_t> UnitAuditBundle::serialize() const {
    validate(true);
    UnitByteWriter w;
    w.write_bytes(kUnitAuditBundleMagic.data(), kUnitAuditBundleMagic.size());
    w.write_u16(generator_suite_id);
    w.write_u16(0U);
    w.write_u32(num_layers);
    w.write_u32(lora_rows_per_mat);
    w.write_u64(step_id);
    w.write_u32(unit_id);
    w.write_u64(kappa);
    w.write_bytes(sigma_id.data(), sigma_id.size());
    w.write_bytes(seal_chain_root.data(), seal_chain_root.size());
    w.write_u32(static_cast<std::uint32_t>(sample_indices.size()));
    for (std::uint32_t idx : sample_indices) w.write_u32(idx);
    w.write_g1_batch(state_A);
    w.write_g1_batch(state_B);
    w.write_g1_batch(scaled_grad_A);
    w.write_g1_batch(scaled_grad_B);
    return w.buf;
}

UnitAuditBundle UnitAuditBundle::deserialize(const std::uint8_t* data, std::size_t len) {
    UnitByteReader r(data, len);
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_MAGIC_OR_VERSION");
    if (magic != kUnitAuditBundleMagic) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLUBND magic");
    }
    UnitAuditBundle b{};
    b.generator_suite_id = r.read_u16("ERR_EXT_STATE_MISMATCH");
    const std::uint16_t reserved = r.read_u16("ERR_EXT_STATE_MISMATCH");
    if (reserved != 0U) {
        throw UnitProofError("ERR_EXT_STATE_MISMATCH", "non-zero reserved in VLUBND");
    }
    b.num_layers = r.read_u32("ERR_EXT_STATE_MISMATCH");
    b.lora_rows_per_mat = r.read_u32("ERR_EXT_STATE_MISMATCH");
    b.step_id = r.read_u64("ERR_EXT_STATE_MISMATCH");
    b.unit_id = r.read_u32("ERR_EXT_STATE_MISMATCH");
    b.kappa = r.read_u64("ERR_EXT_STATE_MISMATCH");
    r.read_bytes(b.sigma_id.data(), b.sigma_id.size(), "ERR_EXT_STATE_MISMATCH");
    r.read_bytes(b.seal_chain_root.data(), b.seal_chain_root.size(), "ERR_EXT_STATE_MISMATCH");
    const std::uint32_t sc = r.read_u32("ERR_EXT_DATA_MISMATCH");
    if (sc == 0U || sc > 2048U) {
        throw UnitProofError("ERR_BOUNDS", "VLUBND sample_count out of bounds");
    }
    b.sample_indices.resize(sc);
    for (std::uint32_t i = 0; i < sc; ++i) {
        b.sample_indices[i] = r.read_u32("ERR_EXT_DATA_MISMATCH");
    }
    if (b.num_layers == 0U || b.num_layers > kUnitS2MaxLayers ||
        b.lora_rows_per_mat == 0U || b.lora_rows_per_mat > kUnitMaxPhysRows) {
        throw UnitProofError("ERR_BOUNDS", "VLUBND layer/row count out of bounds");
    }
    const std::size_t total =
        static_cast<std::size_t>(b.num_layers) * static_cast<std::size_t>(b.lora_rows_per_mat);
    b.state_A = r.read_g1_batch(total);
    b.state_B = r.read_g1_batch(total);
    b.scaled_grad_A = r.read_g1_batch(total);
    b.scaled_grad_B = r.read_g1_batch(total);
    r.expect_eof();
    b.validate(false);
    return b;
}

UnitAuditBundle UnitAuditBundle::deserialize_file(const std::string& path) {
    const std::vector<std::uint8_t> bytes = unit_read_file_bytes(path);
    return deserialize(bytes.data(), bytes.size());
}

void UnitAuditBundle::verify_matches_statement(const UnitStatementV11& stmt) const {
    if (!stmt.has_external_bindings()) {
        throw UnitProofError("ERR_UNSUPPORTED_FLAGS",
                             "statement does not enable external bindings");
    }
    const UnitExternalBindingExt& ext = stmt.external_ext;
    if (num_layers != stmt.cfg.num_layers || step_id != ext.step_id ||
        unit_id != ext.unit_id || sigma_id != ext.sigma_id ||
        seal_chain_root != ext.seal_chain_root) {
        throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                             "VLUBND step/unit/sigma/seal metadata mismatch");
    }
    if (sample_indices != ext.sample_indices) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUBND sample_indices do not match statement external_ext");
    }
    if (kappa != ext.kappa) {
        throw UnitProofError("ERR_EXT_GRAD_MISMATCH",
                             "VLUBND kappa does not match statement external_ext");
    }
    const UnitFr kappa_fr = fr_from_u64(kappa);
    for (std::uint32_t l = 0; l < num_layers; ++l) {
        const std::uint32_t base = stmt.cfg.layer_base_tid(l);
        const UnitTensorDecl& decl_a = stmt.boundaries[base + 9U];
        const UnitTensorDecl& decl_b = stmt.boundaries[base + 10U];
        const UnitTensorDecl& decl_da = stmt.boundaries[base + 11U];
        const UnitTensorDecl& decl_db = stmt.boundaries[base + 12U];
        if (decl_a.row_commitments.size() != lora_rows_per_mat ||
            decl_b.row_commitments.size() != lora_rows_per_mat ||
            decl_da.row_commitments.size() != lora_rows_per_mat ||
            decl_db.row_commitments.size() != lora_rows_per_mat) {
            throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                                 "VLUBND lora_rows_per_mat mismatch at layer " +
                                     std::to_string(l));
        }
        const std::size_t off =
            static_cast<std::size_t>(l) * static_cast<std::size_t>(lora_rows_per_mat);
        for (std::uint32_t r = 0; r < lora_rows_per_mat; ++r) {
            if (decl_a.row_commitments[r] != state_A[off + r]) {
                throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                                     "LORA_A commitment mismatch at layer " +
                                         std::to_string(l) + " row " + std::to_string(r));
            }
            if (decl_b.row_commitments[r] != state_B[off + r]) {
                throw UnitProofError("ERR_EXT_STATE_MISMATCH",
                                     "LORA_B commitment mismatch at layer " +
                                         std::to_string(l) + " row " + std::to_string(r));
            }
            const UnitG1Affine exp_ga = g1_mul(decl_da.row_commitments[r], kappa_fr);
            if (exp_ga != scaled_grad_A[off + r]) {
                throw UnitProofError("ERR_EXT_GRAD_MISMATCH",
                                     "[kappa]*LORA_DA commitment mismatch at layer " +
                                         std::to_string(l) + " row " + std::to_string(r));
            }
            const UnitG1Affine exp_gb = g1_mul(decl_db.row_commitments[r], kappa_fr);
            if (exp_gb != scaled_grad_B[off + r]) {
                throw UnitProofError("ERR_EXT_GRAD_MISMATCH",
                                     "[kappa]*LORA_DB commitment mismatch at layer " +
                                         std::to_string(l) + " row " + std::to_string(r));
            }
        }
    }
}

void UnitExternalVerifyInputs::verify_all_against_statement(
    const UnitStatementV11& stmt) const {
    const bool any_ext_supplied = has_base || has_dataset || has_bundle;
    if (!stmt.has_external_bindings()) {
        if (any_ext_supplied) {
            throw UnitProofError(
                "ERR_UNSUPPORTED_FLAGS",
                "external binding inputs supplied, but proof does not enable "
                "VLUNIT v1.2 external bindings");
        }
        return;
    }
    if (!has_base || !has_dataset || !has_bundle) {
        throw UnitProofError(
            "ERR_UNSUPPORTED_FLAGS",
            "VLUNIT v1.2 external-bindings proof requires --base-commit, "
            "--dataset-commit, and --audit-bundle");
    }
    // Validate structural integrity before indexing any vectors (safe for direct C++ API callers).
    base_archive.validate(false);
    dataset_commit.validate(false);
    audit_bundle.validate(false);
    base_archive.verify_matches_statement(stmt, base_archive_sha256);
    if (stmt.is_v13 && !dataset_commit.is_v2) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUNIT v1.3 requires keyed VLUDATA v2 dataset commitment");
    }
    if (stmt.external_ext.dataset_commit_sha256 != dataset_commit_sha256) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUDATA SHA-256 does not match statement external_ext");
    }
    if (dataset_commit.seq_len != stmt.cfg.seq_len ||
        dataset_commit.vocab_size != stmt.cfg.vocab_size) {
        throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                             "VLUDATA seq_len/vocab_size disagrees with statement");
    }
    for (std::uint32_t idx : stmt.external_ext.sample_indices) {
        if (idx >= dataset_commit.num_samples) {
            throw UnitProofError("ERR_EXT_DATA_MISMATCH",
                                 "sample_index >= VLUDATA.num_samples");
        }
    }
    audit_bundle.verify_matches_statement(stmt);
}

}  // namespace verilora_unit
