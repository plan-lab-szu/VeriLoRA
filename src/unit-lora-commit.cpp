#include "unit-lora-commit.hpp"

#include "unit-ipa.hpp"
#include "unit-prf.hpp"

#include <algorithm>
#include <fstream>
#include <sys/stat.h>

namespace verilora_unit {

const std::array<std::uint8_t, 8> kUnitLoraCommitMagic = {
    'V', 'L', 'U', 'L', 'O', 'R', 'A', 0x01U};
static const std::array<std::uint8_t, 8> kWitnessBoundLoraMagic = {
    'V', 'L', 'U', 'L', 'O', 'R', 'A', 0x02U};

namespace {

bool file_exists_reg(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::vector<std::int64_t> read_i64_file_checked(const std::string& path,
                                                std::size_t expected_elems) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw UnitProofError("ERR_IO", "failed opening i64 file: " + path);
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0 || static_cast<std::size_t>(sz) != expected_elems * sizeof(std::int64_t)) {
        throw UnitProofError("ERR_BOUNDS",
                             "i64 file size mismatch: " + path + " expected=" +
                                 std::to_string(expected_elems * sizeof(std::int64_t)) +
                                 " got=" + std::to_string(sz));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::int64_t> out(expected_elems);
    if (!ifs.read(reinterpret_cast<char*>(out.data()),
                  static_cast<std::streamsize>(sz))) {
        throw UnitProofError("ERR_IO", "failed reading i64 file: " + path);
    }
    return out;
}

std::vector<std::int64_t> read_i32_as_i64_checked(const std::string& path,
                                                  std::size_t expected_elems) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw UnitProofError("ERR_IO", "failed opening i32 file: " + path);
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0 || static_cast<std::size_t>(sz) != expected_elems * sizeof(std::int32_t)) {
        throw UnitProofError("ERR_BOUNDS",
                             "i32 file size mismatch: " + path + " expected=" +
                                 std::to_string(expected_elems * sizeof(std::int32_t)) +
                                 " got=" + std::to_string(sz));
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::int32_t> raw(expected_elems);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()),
                  static_cast<std::streamsize>(sz))) {
        throw UnitProofError("ERR_IO", "failed reading i32 file: " + path);
    }
    std::vector<std::int64_t> out(expected_elems);
    for (std::size_t i = 0; i < expected_elems; ++i) {
        out[i] = static_cast<std::int64_t>(raw[i]);
    }
    return out;
}

std::vector<std::int64_t> load_lora_matrix_vals(const std::string& dir,
                                                UnitLoraCommitKind kind,
                                                std::uint32_t layer,
                                                bool is_b,
                                                std::size_t elems) {
    const std::string base = (!dir.empty() && dir.back() == '/') ? dir : (dir + "/");
    if (kind == UnitLoraCommitKind::State) {
        const std::string stem =
            base + "layer-" + std::to_string(layer) + (is_b ? "-lora_b" : "-lora_a");
        if (file_exists_reg(stem + ".i64")) {
            return read_i64_file_checked(stem + ".i64", elems);
        }
        return read_i32_as_i64_checked(stem + "-int.bin", elems);
    }
    const std::string oracle_path =
        base + (is_b ? "dB_" : "dA_") + std::to_string(layer) + ".i64";
    if (file_exists_reg(oracle_path)) {
        return read_i64_file_checked(oracle_path, elems);
    }
    const std::string alt_stem =
        base + "layer-" + std::to_string(layer) + (is_b ? "-lora_db" : "-lora_da");
    if (file_exists_reg(alt_stem + ".i64")) {
        return read_i64_file_checked(alt_stem + ".i64", elems);
    }
    return read_i32_as_i64_checked(alt_stem + "-int.bin", elems);
}

}  // namespace

// ---- UnitLoraCommit ----

void UnitLoraCommit::validate(bool verify_points) const {
    if (generator_suite_id != kGeneratorSuiteSha256TaiCofactorV1) {
        throw UnitProofError("ERR_UNSUPPORTED_GENERATOR_SUITE",
                             "VLULORA requires generator_suite_id == 1");
    }
    if (num_layers == 0U || num_layers > kUnitS2MaxLayers ||
        lora_rank == 0U || !unit_is_pow2(lora_rank) ||
        hidden_dim < 2U || !unit_is_pow2(hidden_dim)) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA invalid model/LoRA dimensions");
    }
    std::uint32_t exp_r = 0U, exp_c = 0U;
    unit_compute_phys_shape(UnitLayoutKind::FlatFolded, lora_rank, hidden_dim, exp_r, exp_c);
    if (lora_rows_per_mat != exp_r) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA lora_rows_per_mat mismatch");
    }
    if (kind != UnitLoraCommitKind::State && step_id == 0ULL) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA gradient requires step_id >= 1");
    }
    if (kappa == 0ULL) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA requires kappa >= 1");
    }
    const std::size_t total =
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(lora_rows_per_mat);
    if (mat_A.size() != total || mat_B.size() != total) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA point vector length mismatch");
    }
    if (!witness_tags.empty() && witness_tags.size() != 2U * num_layers) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA witness tag count mismatch");
    }
    if (verify_points) {
        g1_validate_batch_or_throw(mat_A);
        g1_validate_batch_or_throw(mat_B);
    }
}

std::vector<std::uint8_t> UnitLoraCommit::serialize() const {
    validate(true);
    UnitByteWriter w;
    const auto& magic = witness_tags.empty() ? kUnitLoraCommitMagic : kWitnessBoundLoraMagic;
    w.write_bytes(magic.data(), magic.size());
    w.write_u8(static_cast<std::uint8_t>(kind));
    w.write_u8(0U);
    w.write_u16(generator_suite_id);
    w.write_u32(num_layers);
    w.write_u32(lora_rank);
    w.write_u32(hidden_dim);
    w.write_u32(lora_rows_per_mat);
    w.write_u64(step_id);
    w.write_u32(unit_id);
    w.write_u64(kappa);
    w.write_g1_batch(mat_A);
    w.write_g1_batch(mat_B);
    for (const auto& tag : witness_tags) w.write_bytes(tag.data(), tag.size());
    return w.buf;
}

UnitLoraCommit UnitLoraCommit::deserialize(const std::uint8_t* data, std::size_t len) {
    UnitByteReader r(data, len);
    std::array<std::uint8_t, 8> magic{};
    r.read_bytes(magic.data(), magic.size(), "ERR_MAGIC_OR_VERSION");
    if (magic != kUnitLoraCommitMagic && magic != kWitnessBoundLoraMagic) {
        throw UnitProofError("ERR_MAGIC_OR_VERSION", "invalid VLULORA magic");
    }
    UnitLoraCommit out{};
    const std::uint8_t kind_u8 = r.read_u8("ERR_BOUNDS");
    if (kind_u8 > 2U) {
        throw UnitProofError("ERR_BOUNDS", "unknown VLULORA kind");
    }
    out.kind = static_cast<UnitLoraCommitKind>(kind_u8);
    if (r.read_u8("ERR_BOUNDS") != 0U) {
        throw UnitProofError("ERR_BOUNDS", "non-zero VLULORA reserved byte");
    }
    out.generator_suite_id = r.read_u16("ERR_BOUNDS");
    out.num_layers = r.read_u32("ERR_BOUNDS");
    out.lora_rank = r.read_u32("ERR_BOUNDS");
    out.hidden_dim = r.read_u32("ERR_BOUNDS");
    out.lora_rows_per_mat = r.read_u32("ERR_BOUNDS");
    out.step_id = r.read_u64("ERR_BOUNDS");
    out.unit_id = r.read_u32("ERR_BOUNDS");
    out.kappa = r.read_u64("ERR_BOUNDS");
    if (out.num_layers == 0U || out.num_layers > kUnitS2MaxLayers ||
        out.lora_rows_per_mat == 0U || out.lora_rows_per_mat > kUnitMaxPhysRows) {
        throw UnitProofError("ERR_BOUNDS", "VLULORA layer/row count out of bounds");
    }
    const std::size_t total =
        static_cast<std::size_t>(out.num_layers) * static_cast<std::size_t>(out.lora_rows_per_mat);
    out.mat_A = r.read_g1_batch(total);
    out.mat_B = r.read_g1_batch(total);
    if (magic == kWitnessBoundLoraMagic) {
        out.witness_tags.resize(2U * out.num_layers);
        for (auto& tag : out.witness_tags) r.read_bytes(tag.data(), tag.size(), "ERR_BOUNDS");
    }
    r.expect_eof();
    out.validate(false);
    return out;
}

UnitLoraCommit UnitLoraCommit::deserialize_file(const std::string& path) {
    const std::vector<std::uint8_t> bytes = unit_read_file_bytes(path);
    return deserialize(bytes.data(), bytes.size());
}

UnitLoraCommit unit_commit_lora_mem_cpu(
    UnitLoraCommitKind kind,
    std::uint32_t num_layers,
    std::uint32_t lora_rank,
    std::uint32_t hidden_dim,
    std::uint64_t step_id,
    std::uint32_t unit_id,
    std::uint64_t kappa,
    const std::vector<std::vector<std::int64_t>>& vals_A,
    const std::vector<std::vector<std::int64_t>>& vals_B,
    const std::string& blinding_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind) {
    if (blinding_key.empty()) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_lora requires non-empty blinding_key");
    }
    if (num_layers == 0U || num_layers > kUnitS2MaxLayers ||
        vals_A.size() != num_layers || vals_B.size() != num_layers) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_lora layer vector size mismatch");
    }
    if (kind != UnitLoraCommitKind::State && step_id == 0ULL) {
        throw UnitProofError("ERR_BOUNDS", "gradient commitment requires step_id >= 1");
    }
    if (kappa == 0ULL) {
        throw UnitProofError("ERR_BOUNDS", "unit_commit_lora requires kappa >= 1");
    }
    std::uint32_t phys_r = 0U, phys_c = 0U;
    unit_compute_phys_shape(UnitLayoutKind::FlatFolded, lora_rank, hidden_dim, phys_r, phys_c);
    const std::size_t elems = static_cast<std::size_t>(phys_r) * phys_c;
    if (G_col.size() < phys_c) {
        throw UnitProofError("ERR_BOUNDS", "G_col shorter than LoRA flat phys_cols");
    }

    UnitLoraCommit out{};
    out.kind = kind;
    out.generator_suite_id = kGeneratorSuiteSha256TaiCofactorV1;
    out.num_layers = num_layers;
    out.lora_rank = lora_rank;
    out.hidden_dim = hidden_dim;
    out.lora_rows_per_mat = phys_r;
    out.step_id = step_id;
    out.unit_id = (kind == UnitLoraCommitKind::State) ? 0U : unit_id;
    out.kappa = (kind == UnitLoraCommitKind::ScaledGrad) ? kappa : 1ULL;
    out.mat_A.reserve(static_cast<std::size_t>(num_layers) * phys_r);
    out.mat_B.reserve(static_cast<std::size_t>(num_layers) * phys_r);

    const UnitFr kappa_fr = fr_from_u64(out.kappa);
    std::vector<UnitFr> fr_buf(elems);

    for (std::uint32_t l = 0; l < num_layers; ++l) {
        if (vals_A[l].size() != elems || vals_B[l].size() != elems) {
            throw UnitProofError("ERR_BOUNDS",
                                 "LoRA matrix element count mismatch at layer " +
                                     std::to_string(l));
        }
        for (int m = 0; m < 2; ++m) {
            const auto& src = (m == 0) ? vals_A[l] : vals_B[l];
            for (std::size_t i = 0; i < elems; ++i) {
                fr_buf[i] = unit_fr_from_i64(src[i]);
            }
            const bool state = kind == UnitLoraCommitKind::State;
            const auto role = state ? (m == 0 ? kRoleLoraA : kRoleLoraB)
                                    : (m == 0 ? kRoleLoraDA : kRoleLoraDB);
            const auto scope = state ? "ext-state|" + unit_prf_ctx_ext_state(step_id, l, role, 0)
                                     : "ext-grad|" + unit_prf_ctx_ext_grad(step_id, unit_id, l, role, 0);
            const auto tag = unit_witness_tag(blinding_key, scope, phys_r, phys_c,
                [&](std::size_t first, std::size_t count, std::uint8_t* dst) {
                    for (std::size_t k = 0; k < count; ++k) fr_to_bytes_le32(fr_buf[first + k], dst + 32*k);
                });
            out.witness_tags.push_back(tag);
            const auto key = unit_witness_row_key(blinding_key, tag);
            const auto blinders = state ? unit_derive_state_blinders(key, step_id, l, role, phys_r)
                                        : unit_derive_grad_blinders(key, step_id, unit_id, l, role, phys_r);
            std::vector<UnitG1Affine> rows = unit_commit_rows_blinded_cpu(
                G_col, H_blind, fr_buf, blinders, phys_r, phys_c);
            if (kind == UnitLoraCommitKind::ScaledGrad && out.kappa != 1ULL) {
                for (UnitG1Affine& pt : rows) {
                    pt = g1_mul(pt, kappa_fr);
                }
            }
            auto& dst = (m == 0) ? out.mat_A : out.mat_B;
            dst.insert(dst.end(), rows.begin(), rows.end());
        }
    }
    return out;
}

UnitLoraCommit unit_commit_lora_dir_cpu(
    UnitLoraCommitKind kind,
    const std::string& dir,
    std::uint32_t num_layers,
    std::uint32_t lora_rank,
    std::uint32_t hidden_dim,
    std::uint64_t step_id,
    std::uint32_t unit_id,
    std::uint64_t kappa,
    const std::string& blinding_key,
    const std::vector<UnitG1Affine>& G_col,
    const UnitG1Affine& H_blind) {
    const std::size_t elems =
        static_cast<std::size_t>(lora_rank) * static_cast<std::size_t>(hidden_dim);
    std::vector<std::vector<std::int64_t>> vals_A(num_layers);
    std::vector<std::vector<std::int64_t>> vals_B(num_layers);
    for (std::uint32_t l = 0; l < num_layers; ++l) {
        vals_A[l] = load_lora_matrix_vals(dir, kind, l, false, elems);
        vals_B[l] = load_lora_matrix_vals(dir, kind, l, true, elems);
    }
    return unit_commit_lora_mem_cpu(kind, num_layers, lora_rank, hidden_dim,
                                    step_id, unit_id, kappa, vals_A, vals_B,
                                    blinding_key, G_col, H_blind);
}

}  // namespace verilora_unit
