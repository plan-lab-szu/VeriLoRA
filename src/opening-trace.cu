#include "opening-trace.cuh"

#include <stdexcept>

namespace {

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

Fr_t parse_fr(const std::string& text) {
    if (text.size() != 66 || text.compare(0, 2, "0x") != 0)
        throw std::runtime_error("invalid scalar encoding in trace");
    Fr_t value{};
    for (unsigned i = 0; i < 8; ++i)
        value.val[7 - i] = hex_limb(text, 2 + 8 * i);
    return value;
}

Fp_t parse_fp(const std::string& text, std::size_t offset) {
    if (text.compare(offset, 2, "0x") != 0)
        throw std::runtime_error("invalid point encoding in trace");
    Fp_t value{};
    for (unsigned i = 0; i < 12; ++i)
        value.val[11 - i] = hex_limb(text, offset + 2 + 8 * i);
    return value;
}

G1Jacobian_t parse_g1(const std::string& text) {
    if (text.size() != 300 || text[0] != '(' || text[299] != ')' ||
        text.compare(99, 2, ", ") != 0 ||
        text.compare(199, 2, ", ") != 0)
        throw std::runtime_error("invalid point encoding in trace");
    G1Jacobian_t value{};
    value.x = parse_fp(text, 1);
    value.y = parse_fp(text, 101);
    value.z = parse_fp(text, 201);
    return value;
}

}  // namespace

void OpeningTraceVerifier::on_challenge(
    const std::string& request, const std::vector<Fr_t>& values) {
    if (request.compare(0, 29, "commitment.public-generators.") == 0) {
        const std::uint32_t size = static_cast<std::uint32_t>(values.size());
        if (!size || generators_.count(size))
            throw std::runtime_error("duplicate or empty generator set");
        generators_.emplace(size, values);
    } else if (opening_active_ &&
               request.compare(0, 18, "legacy.random_vec.") == 0) {
        if (opening_.challenge_parts.size() >= 2)
            throw std::runtime_error("too many opening challenges");
        opening_.challenge_parts.push_back(values);
    }
}

void OpeningTraceVerifier::on_event(const std::string& tag,
                                     const std::string& value) {
    if (tag == "commitment.label") {
        if (collecting_commitment_ || commitment_rows_.size())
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
    const auto generator = generators_.find(opening_.cols);
    if (generator == generators_.end())
        throw std::runtime_error("opening generator is missing");
    if (opening_.challenge_parts[0].size() != ceilLog2(opening_.rows) ||
        opening_.challenge_parts[1].size() != ceilLog2(opening_.cols))
        throw std::runtime_error("opening challenge shape mismatch");

    std::vector<G1Jacobian_t> rows;
    for (const std::string& encoded : opening_.commitments)
        rows.push_back(parse_g1(encoded));
    std::vector<G1Jacobian_t> proof;
    for (const std::string& encoded : opening_.elements)
        proof.push_back(parse_g1(encoded));
    Commitment public_generators(opening_.cols, G1Jacobian_generator);
    public_generators *= FrTensor(opening_.cols, generator->second.data());
    G1TensorJacobian public_commitment(opening_.rows, rows.data());
    std::vector<Fr_t> point = opening_.challenge_parts[1];
    point.insert(point.end(), opening_.challenge_parts[0].begin(),
                 opening_.challenge_parts[0].end());
    if (!verify_multilinear_opening(public_generators, public_commitment,
                                    point, parse_fr(opening_.claim), proof))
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
    if (collecting_commitment_ || opening_active_ ||
        opened_ != expected_labels ||
        opened_.size() != commitments_.size())
        throw std::runtime_error("incomplete opening trace");
}
