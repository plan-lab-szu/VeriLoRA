#ifndef PROOF_TRANSCRIPT_CUH
#define PROOF_TRANSCRIPT_CUH

#include "fr-tensor.cuh"
#include "g1-tensor.cuh"

#include <cstdint>
#include <string>
#include <vector>

class Polynomial;

// SHA-256 Fiat-Shamir transcript shared by all relation checks.
struct ProofTranscript {
    std::string state_hex;

    ProofTranscript();
    void start_trace(const std::string& path);
    void finish_trace();
    void absorb(const std::string& tag, const std::string& value);
    void absorb_uint(const std::string& tag, uint value);
    void absorb_fr(const std::string& tag, const Fr_t& value);
    void absorb_g1(const std::string& tag, const G1Jacobian_t& value);
    std::vector<Fr_t> challenge_vec(const std::string& tag, uint len) const;
    std::string digest_hex() const;
};

void proof_transcript_activate(ProofTranscript& transcript);
void proof_transcript_deactivate();
bool proof_transcript_is_active();
void proof_transcript_absorb(const std::string& tag, const std::string& value);
void proof_transcript_absorb_uint(const std::string& tag, uint value);
void proof_transcript_absorb_fr(const std::string& tag, const Fr_t& value);
void proof_transcript_absorb_g1(const std::string& tag,
                             const G1Jacobian_t& value);
void proof_transcript_absorb_poly(const std::string& tag,
                                 const Polynomial& value);
void proof_transcript_absorb_tensor(const std::string& tag,
                                   const FrTensor& value);
std::vector<Fr_t> proof_transcript_challenge_vec(const std::string& tag,
                                              uint len);

#endif
