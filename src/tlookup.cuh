#ifndef TLOOKUP_CUH
#define TLOOKUP_CUH

#include "bls12-381.cuh"  // adjust this to point to the blstrs header file
#include "fr-tensor.cuh" 
#include "polynomial.cuh"
#include "proof.cuh"



class tLookup
{
    public:
    FrTensor table;
    tLookup(const FrTensor& table);
    
    // We do not directly use the values from the tensors. Instead, we assume that the tensors have been elementwisely converted to the indices of the table.
    FrTensor prep(const uint* indices, const uint D); // D - dimension of the tensor

    Fr_t prove(const FrTensor& S, const FrTensor& m, const Fr_t& alpha, const Fr_t& beta,
     const vector<Fr_t>& u, const vector<Fr_t>& v, vector<Polynomial>& proof);
};

// Checks the terminal polynomial identity using only scalar proof messages.
bool verify_lookup_terminal(
    const Fr_t& claim, const Fr_t& a, const Fr_t& s,
    const Fr_t& b, const Fr_t& t, const Fr_t& m,
    const Fr_t& alpha, const Fr_t& beta,
    const Fr_t& inverse_size_ratio, const Fr_t& alpha_square);

struct LookupProofArtifacts {
    Fr_t multiplicity_claim{};
    Fr_t final_claim{};
    Fr_t terminal_a{};
    Fr_t terminal_s{};
    Fr_t terminal_b{};
    Fr_t terminal_t{};
    Fr_t terminal_m{};
    std::vector<Fr_t> phase1_point;
    std::vector<Fr_t> phase2_point;
};

FrTensor tlookup_inverse_tensor(const FrTensor& input, const Fr_t& beta);
Fr_t tlookup_prove_prepared(
    const FrTensor& a, const FrTensor& s,
    const FrTensor& b, const FrTensor& table,
    const FrTensor& multiplicity, const Fr_t& alpha, const Fr_t& beta,
    const std::vector<Fr_t>& initial_point,
    std::vector<Polynomial>& rounds, LookupProofArtifacts* artifacts);

class tLookupRange: public tLookup
{
    public:
    const int low;
    tLookupRange(int low, uint len);
    
    FrTensor prep(const int* vals, const uint D);
    FrTensor prep(const FrTensor& vals);
    
    using tLookup::prove;
};

class tLookupRangeMapping: public tLookupRange
{
    public:
    FrTensor mapped_vals;
    tLookupRangeMapping(int low, uint len, const FrTensor& mapped_vals);

    // direclty use prep and prove from tLookup
    
    using tLookupRange::prep;
    
    pair<FrTensor, FrTensor> operator()(const int* vals, const uint D);
    pair<FrTensor, FrTensor> operator()(const FrTensor& mvals);
    
    Fr_t prove(const FrTensor& S_in, const FrTensor& S_out, const FrTensor& m, 
        const Fr_t& r, const Fr_t& alpha, const Fr_t& beta,
        const vector<Fr_t>& u, const vector<Fr_t>& v, vector<Polynomial>& proof);

    // Prove one input-to-row lookup with two mapped output columns.  The
    // columns are folded with independent verifier challenges before running
    // the ordinary lookup argument, so the multiplicity vector is shared and
    // a row's two outputs cannot be spliced from different rows.
    Fr_t prove_two_outputs(
        const FrTensor& S_in, const FrTensor& S_out_first,
        const FrTensor& S_out_second, const FrTensor& m,
        const tLookupRangeMapping& second_mapping,
        const Fr_t& r_first, const Fr_t& r_second,
        const Fr_t& alpha, const Fr_t& beta,
        const vector<Fr_t>& u, const vector<Fr_t>& v,
        vector<Polynomial>& proof);
};

#endif
