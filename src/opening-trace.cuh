#ifndef OPENING_TRACE_CUH
#define OPENING_TRACE_CUH

#include "multilinear-opening.cuh"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

class OpeningTraceVerifier {
public:
    void on_event(const std::string& tag, const std::string& value);
    void on_challenge(const std::string& request,
                      const std::vector<Fr_t>& values);
    void finish() const;
    std::size_t verified_count() const { return verified_; }

private:
    struct Opening {
        std::string label;
        std::uint32_t rows = 0;
        std::uint32_t cols = 0;
        std::vector<std::string> commitments;
        std::vector<std::vector<Fr_t>> challenge_parts;
        std::string claim;
        std::uint32_t proof_size = 0;
        std::vector<std::string> elements;
    } opening_;

    bool collecting_commitment_ = false;
    std::string commitment_label_;
    std::uint32_t commitment_count_ = 0;
    std::vector<std::string> commitment_rows_;
    std::map<std::string, std::vector<std::string>> commitments_;
    std::map<std::uint32_t, std::vector<Fr_t>> generators_;
    std::set<std::string> opened_;
    bool opening_active_ = false;
    std::size_t verified_ = 0;

    void verify_opening();
};

#endif
