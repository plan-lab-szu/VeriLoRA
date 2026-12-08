#ifndef OPENING_TRACE_CUH
#define OPENING_TRACE_CUH

#include "legacy-opening-cpu.hpp"
#include "unit-bls12-381.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

class OpeningTraceVerifier {
public:
    void on_event(const std::string& tag, const std::string& value);
    void on_challenge(const std::string& request,
                      const std::vector<verilora_legacy_cpu::LegacyFr>& values);
    void finish() const;
    std::size_t verified_count() const { return verified_; }
    const std::map<std::string, std::vector<std::string>>& commitments() const {
        return commitments_;
    }
    const std::set<std::uint32_t>& safe_generator_widths() const {
        return safe_generator_widths_;
    }
    std::vector<verilora_unit::UnitG1Affine> safe_generators_for(
        std::uint32_t width) const;

private:
    struct Opening {
        std::string label;
        std::uint32_t rows = 0;
        std::uint32_t cols = 0;
        std::vector<std::string> commitments;
        std::vector<std::vector<verilora_legacy_cpu::LegacyFr>> challenge_parts;
        std::string claim;
        std::uint32_t proof_size = 0;
        std::vector<std::string> elements;
    } opening_;

    bool collecting_commitment_ = false;
    std::string commitment_label_;
    std::uint32_t commitment_count_ = 0;
    std::vector<std::string> commitment_rows_;
    std::map<std::string, std::vector<std::string>> commitments_;
    std::set<std::uint32_t> safe_generator_widths_;
    mutable std::vector<verilora_unit::UnitG1Affine> hyrax_col_cache_;
    bool awaiting_generator_width_ = false;
    std::set<std::string> opened_;
    bool opening_active_ = false;
    std::size_t verified_ = 0;

    void verify_opening();
};

class UpdateTraceVerifier {
public:
    void on_event(const std::string& tag, const std::string& value);
    void on_challenge(const std::string& request,
                      const std::vector<verilora_legacy_cpu::LegacyFr>& values);
    void finish(const OpeningTraceVerifier& openings) const;
    std::size_t verified_count() const { return proof_elements_.size(); }

private:
    bool update_seen_ = false;
    bool proofs_started_ = false;
    std::uint32_t width_ = 0;
    std::uint32_t learning_rate_ = 0;
    std::uint32_t rescale_factor_ = 0;
    std::string pending_scalar_role_;
    std::map<std::string, std::uint32_t> scalar_multipliers_;
    std::string pending_update_commitment_;
    std::set<std::string> update_commitments_;
    std::vector<std::vector<verilora_legacy_cpu::LegacyFr>> points_;
    std::map<std::string, std::string> claims_;
    std::map<std::string, std::uint32_t> proof_sizes_;
    std::map<std::string, std::vector<std::string>> proof_elements_;
};

#endif
