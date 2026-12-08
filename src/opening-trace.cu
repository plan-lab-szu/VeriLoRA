#include "opening-trace.cuh"

#include <stdexcept>

namespace {

using verilora_legacy_cpu::LegacyFp;
using verilora_legacy_cpu::LegacyFr;
using verilora_legacy_cpu::LegacyG1Jacobian;
using verilora_legacy_cpu::ceil_log2;
using verilora_legacy_cpu::legacy_fr_to_unit_checked;
using verilora_legacy_cpu::legacy_g1_to_unit_checked;
using verilora_legacy_cpu::verify_legacy_multilinear_opening_cpu;
using verilora_unit::UnitFr;
using verilora_unit::UnitG1Affine;

bool ends_with(const std::string& value, const std::string& suffix) {
    return value.size() >= suffix.size() &&
        value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::uint32_t decimal(const std::string& text, std::uint32_t maximum) {
    if (text.empty()) throw std::runtime_error("empty trace integer");
    std::uint64_t result = 0;
    for (char c : text) {
        if (c < '0' || c > '9')
            throw std::runtime_error("invalid trace integer");
        result = result * 10 + static_cast<unsigned>(c - '0');
        if (result > maximum)
            throw std::runtime_error("trace integer out of range");
    }
    if (std::to_string(result) != text)
        throw std::runtime_error("noncanonical trace integer");
    return static_cast<std::uint32_t>(result);
}

std::uint32_t hex_limb(const std::string& text, std::size_t offset) {
    std::uint32_t result = 0;
    for (unsigned i = 0; i < 8; ++i) {
        const char c = text[offset + i];
        unsigned nibble;
        if (c >= '0' && c <= '9') nibble = c - '0';
        else if (c >= 'a' && c <= 'f') nibble = c - 'a' + 10;
        else throw std::runtime_error("invalid field encoding in trace");
        result = (result << 4) | nibble;
    }
    return result;
}

UnitFr parse_fr(const std::string& text) {
    if (text.size() != 66 || text.compare(0, 2, "0x") != 0)
        throw std::runtime_error("invalid scalar encoding in trace");
    LegacyFr value{};
    for (unsigned i = 0; i < 8; ++i)
        value.val[7 - i] = hex_limb(text, 2 + 8 * i);
    return legacy_fr_to_unit_checked(value);
}

LegacyFp parse_fp(const std::string& text, std::size_t offset) {
    if (text.compare(offset, 2, "0x") != 0)
        throw std::runtime_error("invalid point encoding in trace");
    LegacyFp value{};
    for (unsigned i = 0; i < 12; ++i)
        value.val[11 - i] = hex_limb(text, offset + 2 + 8 * i);
    return value;
}

UnitG1Affine parse_g1(const std::string& text) {
    if (text.size() != 300 || text[0] != '(' || text[299] != ')' ||
        text.compare(99, 2, ", ") != 0 ||
        text.compare(199, 2, ", ") != 0)
        throw std::runtime_error("invalid point encoding in trace");
    LegacyG1Jacobian value{};
    value.x = parse_fp(text, 1);
    value.y = parse_fp(text, 101);
    value.z = parse_fp(text, 201);
    return legacy_g1_to_unit_checked(value);
}

}  // namespace

std::vector<UnitG1Affine> OpeningTraceVerifier::safe_generators_for(
    std::uint32_t width) const {
    if (!safe_generator_widths_.count(width))
        throw std::runtime_error("opening generator is missing");
    if (hyrax_col_cache_.size() < width) {
        const std::size_t old_size = hyrax_col_cache_.size();
        const std::vector<UnitG1Affine> extra =
            verilora_unit::derive_safe_generators_range(
                verilora_unit::kGeneratorSuiteSha256TaiCofactorV1,
                "hyrax-col",
                static_cast<std::uint64_t>(old_size),
                static_cast<std::size_t>(width) - old_size);
        hyrax_col_cache_.insert(hyrax_col_cache_.end(), extra.begin(), extra.end());
    }
    return std::vector<UnitG1Affine>(
        hyrax_col_cache_.begin(),
        hyrax_col_cache_.begin() + static_cast<std::ptrdiff_t>(width));
}

void OpeningTraceVerifier::on_challenge(
    const std::string& request, const std::vector<LegacyFr>& values) {
    if (request.compare(0, 29, "commitment.public-generators.") == 0) {
        throw std::runtime_error(
            "legacy public-scalar generators are rejected; use sha256-tai-cofactor-v1");
    } else if (opening_active_ &&
               request.compare(0, 18, "legacy.random_vec.") == 0) {
        if (opening_.challenge_parts.size() >= 2)
            throw std::runtime_error("too many opening challenges");
        opening_.challenge_parts.push_back(values);
    }
}

void OpeningTraceVerifier::on_event(const std::string& tag,
                                    const std::string& value) {
    if (awaiting_generator_width_) {
        if (tag != "commitment.generator-width")
            throw std::runtime_error(
                "missing generator width after generator suite");
        const std::uint32_t width = decimal(value, 1U << 20);
        if (!width)
            throw std::runtime_error("empty generator width");
        safe_generator_widths_.insert(width);
        awaiting_generator_width_ = false;
        return;
    }
    if (tag == "commitment.generator-suite") {
        if (opening_active_ || collecting_commitment_)
            throw std::runtime_error(
                "unexpected generator suite during active record");
        if (value != "sha256-tai-cofactor-v1")
            throw std::runtime_error("unsupported generator suite in trace");
        awaiting_generator_width_ = true;
        return;
    }
    if (tag == "commitment.generator-width") {
        throw std::runtime_error("unexpected generator width without suite");
    }
    if (tag == "commitment.label") {
        if (collecting_commitment_ || !commitment_rows_.empty())
            throw std::runtime_error("incomplete commitment record");
        collecting_commitment_ = true;
        commitment_label_ = value;
        commitment_count_ = 0;
        return;
    }
    if (tag == "commitment.rows") {
        if (!collecting_commitment_ || commitment_count_)
            throw std::runtime_error("unexpected commitment row count");
        commitment_count_ = decimal(value, 4096);
        if (!commitment_count_)
            throw std::runtime_error("empty commitment record");
        return;
    }
    if (tag == "commitment.row") {
        if (!collecting_commitment_ || !commitment_count_ ||
            commitment_rows_.size() >= commitment_count_)
            throw std::runtime_error("unexpected commitment row");
        (void)parse_g1(value);
        commitment_rows_.push_back(value);
        if (commitment_rows_.size() == commitment_count_) {
            if (commitments_.count(commitment_label_))
                throw std::runtime_error("duplicate commitment label");
            commitments_.emplace(commitment_label_, commitment_rows_);
            commitment_rows_.clear();
            commitment_count_ = 0;
            collecting_commitment_ = false;
        }
        return;
    }
    if (tag == "relation" && ends_with(value, "/commitment-opening")) {
        if (opening_active_)
            throw std::runtime_error("incomplete opening record");
        const std::string relation = value.substr(
            0, value.size() - std::string("/commitment-opening").size());
        if (!ends_with(relation, "-opening"))
            throw std::runtime_error("invalid opening label");
        opening_ = Opening{};
        opening_.label = relation.substr(0, relation.size() - 8);
        opening_active_ = true;
        return;
    }
    if (!opening_active_) return;
    if (tag == "opening.rows") {
        if (opening_.rows) throw std::runtime_error("duplicate opening rows");
        opening_.rows = decimal(value, 4096);
    } else if (tag == "opening.cols") {
        if (opening_.cols) throw std::runtime_error("duplicate opening columns");
        opening_.cols = decimal(value, 1U << 20);
    } else if (tag == "opening.commitment") {
        if (!opening_.rows || opening_.commitments.size() >= opening_.rows)
            throw std::runtime_error("unexpected opening commitment");
        opening_.commitments.push_back(value);
    } else if (tag == "opening.claim") {
        if (!opening_.claim.empty())
            throw std::runtime_error("duplicate opening claim");
        opening_.claim = value;
    } else if (tag == "opening.proof-size") {
        if (opening_.proof_size)
            throw std::runtime_error("duplicate opening proof size");
        opening_.proof_size = decimal(value, 1024);
        if (!opening_.proof_size)
            throw std::runtime_error("empty opening proof");
    } else if (tag == "opening.proof-element") {
        if (!opening_.proof_size ||
            opening_.elements.size() >= opening_.proof_size)
            throw std::runtime_error("unexpected opening proof element");
        opening_.elements.push_back(value);
        if (opening_.elements.size() == opening_.proof_size)
            verify_opening();
    } else if (tag == "relation") {
        throw std::runtime_error("opening proof ended early");
    }
}

void OpeningTraceVerifier::verify_opening() {
    if (!opening_.rows || !opening_.cols || opening_.claim.empty() ||
        opening_.commitments.size() != opening_.rows ||
        opening_.challenge_parts.size() != 2)
        throw std::runtime_error("incomplete opening proof");
    const auto registered = commitments_.find(opening_.label);
    if (registered == commitments_.end() ||
        registered->second != opening_.commitments ||
        opened_.count(opening_.label))
        throw std::runtime_error("opening commitment does not match registry");
    if (!safe_generator_widths_.count(opening_.cols))
        throw std::runtime_error("opening generator is missing");
    if (opening_.challenge_parts[0].size() != ceil_log2(opening_.rows) ||
        opening_.challenge_parts[1].size() != ceil_log2(opening_.cols))
        throw std::runtime_error("opening challenge shape mismatch");

    std::vector<UnitG1Affine> rows;
    rows.reserve(opening_.commitments.size());
    for (const std::string& encoded : opening_.commitments)
        rows.push_back(parse_g1(encoded));
    std::vector<UnitG1Affine> proof;
    proof.reserve(opening_.elements.size());
    for (const std::string& encoded : opening_.elements)
        proof.push_back(parse_g1(encoded));

    const std::vector<UnitG1Affine> public_generators =
        safe_generators_for(opening_.cols);
    std::vector<UnitFr> point;
    point.reserve(opening_.challenge_parts[1].size() +
                  opening_.challenge_parts[0].size());
    for (const LegacyFr& c : opening_.challenge_parts[1])
        point.push_back(legacy_fr_to_unit_checked(c));
    for (const LegacyFr& r : opening_.challenge_parts[0])
        point.push_back(legacy_fr_to_unit_checked(r));

    if (!verify_legacy_multilinear_opening_cpu(
            public_generators, rows, point, parse_fr(opening_.claim), proof))
        throw std::runtime_error("recorded opening proof rejected");
    opened_.insert(opening_.label);
    ++verified_;
    opening_active_ = false;
}

void OpeningTraceVerifier::finish() const {
    const std::set<std::string> expected_labels = {
        "A", "B", "normalized-input", "low-rank-activation",
        "V-gradient", "dB", "low-rank-gradient", "dA",
        "step-A", "step-B", "A-next", "B-next"};
    const std::set<std::string> rate_commitments = {
        "A", "B", "normalized-input", "low-rank-activation",
        "V-gradient", "dB", "low-rank-gradient", "dA",
        "step-A", "step-B", "A-next", "B-next",
        "lr-A-raw", "lr-B-raw"};
    std::set<std::string> rescale_commitments = rate_commitments;
    rescale_commitments.insert("remainder-A");
    rescale_commitments.insert("remainder-B");
    std::set<std::string> commitment_labels;
    for (const auto& entry : commitments_)
        commitment_labels.insert(entry.first);
    if (awaiting_generator_width_ || collecting_commitment_ || opening_active_ ||
        opened_ != expected_labels ||
        (commitment_labels != expected_labels &&
         commitment_labels != rate_commitments &&
         commitment_labels != rescale_commitments))
        throw std::runtime_error("incomplete opening trace");
}

void UpdateTraceVerifier::on_challenge(
    const std::string& request, const std::vector<LegacyFr>& values) {
    if (update_seen_ && points_.size() < 2 &&
        request.compare(0, 18, "legacy.random_vec.") == 0)
        points_.push_back(values);
}

void UpdateTraceVerifier::on_event(const std::string& tag,
                                   const std::string& value) {
    if (tag == "commitment.label" &&
        (value == "lr-A-raw" || value == "lr-B-raw" ||
         value == "remainder-A" || value == "remainder-B")) {
        if (update_seen_ || update_commitments_.count(value) ||
            !pending_update_commitment_.empty())
            throw std::runtime_error("unexpected update commitment");
        pending_update_commitment_ = value;
        return;
    }
    if (tag == "commitment.row" && !pending_update_commitment_.empty()) {
        update_commitments_.insert(pending_update_commitment_);
        pending_update_commitment_.clear();
        return;
    }
    if (tag == "relation" &&
        (value == "A-learning-rate/scalar-mul" ||
         value == "B-learning-rate/scalar-mul")) {
        pending_scalar_role_ = value.substr(0, 1);
        return;
    }
    if (tag == "scalar-mul.multiplier" && !pending_scalar_role_.empty()) {
        if (scalar_multipliers_.count(pending_scalar_role_))
            throw std::runtime_error("duplicate learning rate multiplier");
        scalar_multipliers_[pending_scalar_role_] = decimal(value, 1U << 20);
        pending_scalar_role_.clear();
        return;
    }
    if (tag == "relation" && value == "sgd-update") {
        if (update_seen_ || !pending_scalar_role_.empty() ||
            scalar_multipliers_.size() != 2 ||
            !pending_update_commitment_.empty() ||
            update_commitments_ != std::set<std::string>{
                "lr-A-raw", "lr-B-raw", "remainder-A", "remainder-B"})
            throw std::runtime_error("duplicate update relation");
        update_seen_ = true;
        return;
    }
    if (tag == "relation" && value == "sgd-update-openings") {
        if (!update_seen_ || proofs_started_ || !width_ || !learning_rate_ ||
            !rescale_factor_ || points_.size() != 2 || claims_.size() != 12)
            throw std::runtime_error("unexpected update openings");
        proofs_started_ = true;
        return;
    }
    if (!update_seen_) return;
    if (tag == "update.width") {
        if (width_ || !points_.empty() || !claims_.empty() || proofs_started_)
            throw std::runtime_error("unexpected update width");
        width_ = decimal(value, 1U << 20);
        return;
    }
    if (tag == "update.learning-rate-q16") {
        if (learning_rate_ || !width_ || !points_.empty() ||
            !claims_.empty() || proofs_started_)
            throw std::runtime_error("unexpected update learning rate");
        learning_rate_ = decimal(value, 1U << 20);
        if (learning_rate_ != 64)
            throw std::runtime_error("unexpected update learning rate");
        return;
    }
    if (tag == "update.rescale-factor") {
        if (rescale_factor_ || !learning_rate_ || !points_.empty() ||
            !claims_.empty() || proofs_started_)
            throw std::runtime_error("unexpected rescale factor");
        rescale_factor_ = decimal(value, 1U << 20);
        if (rescale_factor_ != (1U << 16))
            throw std::runtime_error("invalid rescale factor");
        return;
    }
    const std::set<std::string> roles = {
        "A-next", "A-old", "A-step", "A-raw", "A-gradient",
        "A-remainder", "B-next", "B-old", "B-step", "B-raw",
        "B-gradient", "B-remainder"};
    if (tag.compare(0, 15, "update.opening.") == 0) {
        if (!proofs_started_)
            throw std::runtime_error("update opening before proof section");
        if (ends_with(tag, ".size")) {
            const std::string role = tag.substr(15, tag.size() - 20);
            if (!roles.count(role) || proof_sizes_.count(role))
                throw std::runtime_error("invalid update opening size");
            proof_sizes_[role] = decimal(value, 1024);
        } else if (ends_with(tag, ".element")) {
            const std::string role = tag.substr(15, tag.size() - 23);
            if (!roles.count(role) || !proof_sizes_.count(role) ||
                proof_elements_[role].size() >= proof_sizes_[role])
                throw std::runtime_error("invalid update opening element");
            proof_elements_[role].push_back(value);
        } else {
            throw std::runtime_error("unknown update opening message");
        }
        return;
    }
    if (tag.compare(0, 7, "update.") == 0 && ends_with(tag, "-claim")) {
        const std::string role = tag.substr(7, tag.size() - 13);
        if (!roles.count(role) || claims_.count(role) ||
            points_.size() != 2 || proofs_started_)
            throw std::runtime_error("invalid update claim");
        (void)parse_fr(value);
        claims_[role] = value;
        return;
    }
    if (tag.compare(0, 7, "update.") == 0)
        throw std::runtime_error("unknown update message");
}

void UpdateTraceVerifier::finish(const OpeningTraceVerifier& openings) const {
    const std::set<std::string> roles = {
        "A-next", "A-old", "A-step", "A-raw", "A-gradient",
        "A-remainder", "B-next", "B-old", "B-step", "B-raw",
        "B-gradient", "B-remainder"};
    std::set<std::string> claim_roles, size_roles, element_roles;
    for (const auto& entry : claims_) claim_roles.insert(entry.first);
    for (const auto& entry : proof_sizes_) size_roles.insert(entry.first);
    for (const auto& entry : proof_elements_) element_roles.insert(entry.first);
    if (!update_seen_ || !proofs_started_ || !width_ || !learning_rate_ ||
        !rescale_factor_ ||
        scalar_multipliers_.at("A") != learning_rate_ ||
        scalar_multipliers_.at("B") != learning_rate_ ||
        (width_ & (width_ - 1)) != 0 || points_.size() != 2 ||
        points_[0].size() != ceil_log2(width_) ||
        points_[1].size() != ceil_log2(width_) ||
        claim_roles != roles || size_roles != roles ||
        element_roles != roles)
        throw std::runtime_error("incomplete update proof");

    const UnitFr a_next = parse_fr(claims_.at("A-next"));
    const UnitFr a_old = parse_fr(claims_.at("A-old"));
    const UnitFr a_step = parse_fr(claims_.at("A-step"));
    const UnitFr a_raw = parse_fr(claims_.at("A-raw"));
    const UnitFr a_gradient = parse_fr(claims_.at("A-gradient"));
    const UnitFr a_remainder = parse_fr(claims_.at("A-remainder"));
    const UnitFr b_next = parse_fr(claims_.at("B-next"));
    const UnitFr b_old = parse_fr(claims_.at("B-old"));
    const UnitFr b_step = parse_fr(claims_.at("B-step"));
    const UnitFr b_raw = parse_fr(claims_.at("B-raw"));
    const UnitFr b_gradient = parse_fr(claims_.at("B-gradient"));
    const UnitFr b_remainder = parse_fr(claims_.at("B-remainder"));
    const UnitFr rate = verilora_unit::fr_from_u64(learning_rate_);
    const UnitFr scale = verilora_unit::fr_from_u64(rescale_factor_);
    if (a_next != verilora_unit::fr_sub(a_old, a_step) ||
        b_next != verilora_unit::fr_sub(b_old, b_step) ||
        a_raw != verilora_unit::fr_mul(rate, a_gradient) ||
        b_raw != verilora_unit::fr_mul(rate, b_gradient) ||
        a_raw != verilora_unit::fr_add(verilora_unit::fr_mul(scale, a_step), a_remainder) ||
        b_raw != verilora_unit::fr_add(verilora_unit::fr_mul(scale, b_step), b_remainder))
        throw std::runtime_error("update equality mismatch");

    if (!openings.safe_generator_widths().count(width_))
        throw std::runtime_error("update generator is missing");
    const std::vector<UnitG1Affine> public_generators =
        openings.safe_generators_for(width_);

    std::vector<UnitFr> point_a, point_b;
    point_a.reserve(points_[0].size());
    point_b.reserve(points_[1].size());
    for (const LegacyFr& c : points_[0]) point_a.push_back(legacy_fr_to_unit_checked(c));
    for (const LegacyFr& c : points_[1]) point_b.push_back(legacy_fr_to_unit_checked(c));

    const std::map<std::string, std::string> commitment_labels = {
        {"A-next", "A-next"}, {"A-old", "A"},
        {"A-step", "step-A"}, {"B-next", "B-next"},
        {"B-old", "B"}, {"B-step", "step-B"},
        {"A-raw", "lr-A-raw"}, {"A-gradient", "dA"},
        {"B-raw", "lr-B-raw"}, {"B-gradient", "dB"},
        {"A-remainder", "remainder-A"},
        {"B-remainder", "remainder-B"}};
    for (const std::string& role : roles) {
        const auto registered = openings.commitments().find(
            commitment_labels.at(role));
        if (registered == openings.commitments().end() ||
            registered->second.size() != 1)
            throw std::runtime_error("update commitment is missing");
        if (proof_sizes_.at(role) != 4 * ceil_log2(width_) + 1 ||
            proof_elements_.at(role).size() != proof_sizes_.at(role))
            throw std::runtime_error("update opening length mismatch");
        const std::vector<UnitG1Affine> public_commitment(
            1, parse_g1(registered->second[0]));
        std::vector<UnitG1Affine> proof;
        proof.reserve(proof_elements_.at(role).size());
        for (const std::string& encoded : proof_elements_.at(role))
            proof.push_back(parse_g1(encoded));
        const std::vector<UnitFr>& point = role[0] == 'A' ? point_a : point_b;
        if (!verify_legacy_multilinear_opening_cpu(
                public_generators, public_commitment, point,
                parse_fr(claims_.at(role)), proof))
            throw std::runtime_error("recorded update opening rejected");
    }
}
