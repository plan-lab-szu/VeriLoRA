#ifndef MULTILINEAR_OPENING_CUH
#define MULTILINEAR_OPENING_CUH

#include "commitment.cuh"

#include <vector>

// Commitment-bound multilinear opening protocol. The verifier consumes only
// the public generator, row commitments, challenge point, claimed opening,
// and proof.
Fr_t prove_multilinear_opening(
    const Commitment& generator,
    const FrTensor& tensor,
    const G1TensorJacobian& commitment,
    const std::vector<Fr_t>& point,
    std::vector<G1Jacobian_t>& proof);

bool verify_multilinear_opening(
    const Commitment& generator,
    const G1TensorJacobian& commitment,
    const std::vector<Fr_t>& point,
    const Fr_t& opening,
    const std::vector<G1Jacobian_t>& proof);

#endif
