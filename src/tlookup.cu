#include "tlookup.cuh"
#include "proof-transcript.cuh"
#include "unit-bls12-381.hpp"
#include "verify-timing.cuh"
#include "proof.cuh"

namespace {

bool fr_to_unit_checked(const Fr_t& src, verilora_unit::UnitFr& out) {
    for (std::size_t i = 0; i < 8; ++i) {
        out.limbs[i] = src.val[i];
    }
    return verilora_unit::fr_is_canonical(out);
}

}  // namespace

// Pure-CPU lookup terminal equation check (zero GPU kernel launches).
bool verify_lookup_terminal(
    const Fr_t& claim, const Fr_t& a, const Fr_t& s,
    const Fr_t& b, const Fr_t& t, const Fr_t& m,
    const Fr_t& alpha, const Fr_t& beta,
    const Fr_t& inverse_size_ratio, const Fr_t& alpha_square) {
    using namespace verilora_unit;
    UnitFr u_claim{}, u_a{}, u_s{}, u_b{}, u_t{}, u_m{};
    UnitFr u_alpha{}, u_beta{}, u_inv_ratio{}, u_alpha_sq{};
    if (!fr_to_unit_checked(claim, u_claim) ||
        !fr_to_unit_checked(a, u_a) ||
        !fr_to_unit_checked(s, u_s) ||
        !fr_to_unit_checked(b, u_b) ||
        !fr_to_unit_checked(t, u_t) ||
        !fr_to_unit_checked(m, u_m) ||
        !fr_to_unit_checked(alpha, u_alpha) ||
        !fr_to_unit_checked(beta, u_beta) ||
        !fr_to_unit_checked(inverse_size_ratio, u_inv_ratio) ||
        !fr_to_unit_checked(alpha_square, u_alpha_sq)) {
        return false;
    }
    const UnitFr term1 = fr_mul(fr_mul(u_alpha, u_a), fr_add(u_s, u_beta));
    const UnitFr term2 = fr_mul(
        fr_mul(fr_mul(u_inv_ratio, u_alpha_sq), u_b), fr_add(u_t, u_beta));
    const UnitFr term3 = fr_sub(u_a, fr_mul(fr_mul(u_inv_ratio, u_m), u_b));
    const UnitFr rhs = fr_add(fr_add(term1, term2), term3);
    return u_claim == rhs;
}

// Some utils


tLookup::tLookup(const FrTensor& table): table(table) {
}

KERNEL void tlookup_add_multiplicity_kernel(Fr_t* m, uint index, uint amount)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
        m[index] = blstrs__scalar__Scalar_add(
            m[index], Fr_t{amount, 0, 0, 0, 0, 0, 0, 0});
}

FrTensor tlookup_pad_tensor(const FrTensor& input, uint target_size,
                            const Fr_t& pad_value)
{
    FrTensor out(target_size);
    cudaMemset(out.gpu_data, 0, sizeof(Fr_t) * target_size);
    out += pad_value;
    cudaMemcpy(out.gpu_data, input.gpu_data, sizeof(Fr_t) * input.size,
               cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    return out;
}

KERNEL void tlookup_kernel(const uint* indices, const uint D, const uint N,
                           uint* counts, int* invalid){
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if(tid < D){
        const uint index = indices[tid];
        if (index >= N) atomicExch(invalid, 1);
        else atomicAdd(&counts[index], 1U);
    }
}

KERNEL void count_to_m(uint* counts, Fr_t* m_ptr, uint N){
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N) m_ptr[tid] = {counts[tid], 0, 0, 0, 0, 0, 0, 0};
}

// 
FrTensor tLookup::prep(const uint* indices, const uint D){
    // //copy indices to indices_cpu
    // uint indices_cpu[D];
    // cudaMemcpy(indices_cpu, indices, sizeof(uint) * D, cudaMemcpyDeviceToHost);
    // // for (uint i=0; i < D; ++ i) cout << indices_cpu[i] << " ";
    // // cout << endl;
    
    FrTensor m(table.size);
    uint* counts;
    int* invalid;
    int invalid_host = 0;
    cudaMalloc((void **)&counts, sizeof(uint) * table.size);
    cudaMalloc((void **)&invalid, sizeof(int));
    cudaMemset(counts, 0, sizeof(uint) * table.size); // cnm
    cudaMemset(invalid, 0, sizeof(int));

    tlookup_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        indices, D, table.size, counts, invalid);
    cudaDeviceSynchronize();
    cudaMemcpy(&invalid_host, invalid, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(invalid);
    if (invalid_host) {
        cudaFree(counts);
        throw std::runtime_error("tLookup::prep: query index is outside the table");
    }
    
    // //copy counts to cpu_counts
    // uint cpu_counts[table.size];
    // cudaMemcpy(cpu_counts, counts, sizeof(uint) * table.size, cudaMemcpyDeviceToHost);
    // // for (uint i=0; i < table.size; ++ i) cout << cpu_counts[i] << " ";
    // // cout << endl;

    count_to_m<<<(table.size+FrNumThread-1)/FrNumThread,FrNumThread>>>(counts, m.gpu_data, table.size);
    cudaDeviceSynchronize();
    cudaFree(counts);
    return m;
}

KERNEL void tlookup_inv_kernel(Fr_t* in_data, Fr_t beta, Fr_t* out_data, uint N)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if(tid < N){ 
        out_data[tid] = blstrs__scalar__Scalar_unmont(
            blstrs__scalar__Scalar_inverse(
                blstrs__scalar__Scalar_mont(
                    blstrs__scalar__Scalar_add(in_data[tid], beta)
                )
            )
        );
    }
}

FrTensor tlookup_inverse_tensor(const FrTensor& input, const Fr_t& beta) {
    FrTensor result(input.size);
    tlookup_inv_kernel<<<(input.size + FrNumThread - 1) / FrNumThread,
                         FrNumThread>>>(input.gpu_data, beta,
                                         result.gpu_data, input.size);
    cudaDeviceSynchronize();
    return result;
}

KERNEL void half_tensor_kernel(const Fr_t* in_data, Fr_t* first_half_data, Fr_t* second_half_data, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        first_half_data[tid] = in_data[tid];
        second_half_data[tid] = in_data[tid + N_out];
    }
}

KERNEL void tLookup_phase1_poly_kernel(const Fr_t* A_data, const Fr_t* S_data, Fr_t alpha, Fr_t beta, Fr_t* out0, Fr_t* out1, Fr_t* out2, Fr_t* outA0, Fr_t* outA1, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        Fr_t c00 = A_data[tid];
        Fr_t c01 = blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid]);
        Fr_t c10 = blstrs__scalar__Scalar_add(S_data[tid], beta);
        Fr_t c11 = blstrs__scalar__Scalar_sub(S_data[tid + N_out], S_data[tid]);

        Fr_t alpha_mont = blstrs__scalar__Scalar_mont(alpha);
        out0[tid] = blstrs__scalar__Scalar_mul(alpha_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c00, c10)));
        out1[tid] = blstrs__scalar__Scalar_mul(alpha_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_add(blstrs__scalar__Scalar_mul(c01, c10), blstrs__scalar__Scalar_mul(c00, c11))));
        out2[tid] = blstrs__scalar__Scalar_mul(alpha_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c01, c11)));

        outA0[tid] = c00;
        outA1[tid] = c01;
    }
}

KERNEL void tLookup_phase1_reduce_kernel(const Fr_t* A_data, const Fr_t* S_data, Fr_t* new_A_data, Fr_t* new_S_data, Fr_t v, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        Fr_t v_mont = blstrs__scalar__Scalar_mont(v);
        new_A_data[tid] = blstrs__scalar__Scalar_add(A_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid])));  
        new_S_data[tid] = blstrs__scalar__Scalar_add(S_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(S_data[tid + N_out], S_data[tid])));
    }
}

// BUGGY AND TOO HARD TO DEBUG
// KERNEL void tLookup_phase2_poly_kernel(const Fr_t* A_data, const Fr_t* S_data, const Fr_t* B_data, const Fr_t* T_data, const Fr_t* m_data,
//     Fr_t alpha_, Fr_t beta, uint N, uint D, Fr_t alpha_sq,
//     Fr_t* out_eval0, Fr_t* out_eval1, Fr_t* out_eval2, Fr_t* out_sum0, Fr_t* out_sum1, Fr_t* out_sum2, uint N_out)
// {
//     const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
//     if (tid < N_out)
//     {
//         Fr_t inv_ratio_mont = blstrs__scalar__Scalar_inverse(blstrs__scalar__Scalar_mont({D / N, 0, 0, 0, 0, 0, 0, 0}));
//         Fr_t inv_ratio = blstrs__scalar__Scalar_unmont(inv_ratio_mont);
//         Fr_t alpha__mont = blstrs__scalar__Scalar_mont(alpha_);
//         Fr_t alpha_sq_mont = blstrs__scalar__Scalar_mont(alpha_sq);
//         Fr_t inv_ratio_alpha_sq_mont = blstrs__scalar__Scalar_mul(inv_ratio_mont, alpha_sq_mont);

//         Fr_t c00 = A_data[tid];
//         Fr_t c01 = blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid]);
//         Fr_t c10 = blstrs__scalar__Scalar_add(S_data[tid], beta);
//         Fr_t c11 = blstrs__scalar__Scalar_sub(S_data[tid + N_out], S_data[tid]);

//         Fr_t c00_ = B_data[tid];
//         Fr_t c01_ = blstrs__scalar__Scalar_sub(B_data[tid + N_out], B_data[tid]);
//         Fr_t c10_ = blstrs__scalar__Scalar_add(T_data[tid], beta);
//         Fr_t c11_ = blstrs__scalar__Scalar_sub(T_data[tid + N_out], T_data[tid]);

//         out_eval0[tid] = blstrs__scalar__Scalar_add(
//             blstrs__scalar__Scalar_mul(alpha__mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c00, c10))),
//             blstrs__scalar__Scalar_mul(inv_ratio_alpha_sq_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c00_, c10_)))
//         );
//         out_eval1[tid] = blstrs__scalar__Scalar_add(
//             blstrs__scalar__Scalar_mul(alpha__mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_add(blstrs__scalar__Scalar_mul(c01, c10), blstrs__scalar__Scalar_mul(c00, c11)))),
//             blstrs__scalar__Scalar_mul(inv_ratio_alpha_sq_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_add(blstrs__scalar__Scalar_mul(c01_, c10_), blstrs__scalar__Scalar_mul(c00_, c11_))))
//         );
//         out_eval2[tid] = blstrs__scalar__Scalar_add(
//             blstrs__scalar__Scalar_mul(alpha__mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c01, c11))),
//             blstrs__scalar__Scalar_mul(inv_ratio_alpha_sq_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c01_, c11_)))
//         );

//         Fr_t m0 = m_data[tid];
//         Fr_t m1 = blstrs__scalar__Scalar_sub(m_data[tid + N_out], m_data[tid]);
//         out_sum0[tid] = blstrs__scalar__Scalar_sub(
//             c00,
//             blstrs__scalar__Scalar_mul(inv_ratio_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(m0, c00_)))
//         );

//         out_sum1[tid] = blstrs__scalar__Scalar_sub(
//             c01,
//             blstrs__scalar__Scalar_mul(inv_ratio_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_add(blstrs__scalar__Scalar_mul(m0, c01_), blstrs__scalar__Scalar_mul(m1, c00_))))
//         );

//         out_sum2[tid] = blstrs__scalar__Scalar_sub(
//             {0, 0, 0, 0, 0, 0, 0, 0},
//             blstrs__scalar__Scalar_mul(inv_ratio_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(m1, c11_)))
//         );
//     }
// }

KERNEL void tLookup_phase2_reduce_kernel(const Fr_t* A_data, const Fr_t* S_data, const Fr_t* B_data, const Fr_t* T_data, const Fr_t* m_data,
    Fr_t* new_A_data, Fr_t* new_S_data, Fr_t* new_B_data, Fr_t* new_T_data, Fr_t* new_m_data,
    Fr_t v, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        Fr_t v_mont = blstrs__scalar__Scalar_mont(v);
        new_A_data[tid] = blstrs__scalar__Scalar_add(A_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid])));  
        new_S_data[tid] = blstrs__scalar__Scalar_add(S_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(S_data[tid + N_out], S_data[tid])));
        new_B_data[tid] = blstrs__scalar__Scalar_add(B_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(B_data[tid + N_out], B_data[tid])));
        new_T_data[tid] = blstrs__scalar__Scalar_add(T_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(T_data[tid + N_out], T_data[tid])));
        new_m_data[tid] = blstrs__scalar__Scalar_add(m_data[tid], blstrs__scalar__Scalar_mul(v_mont, blstrs__scalar__Scalar_sub(m_data[tid + N_out], m_data[tid])));
    }
}

// A.size == S.size == D
// u.size == ceilLog2(D)
// 0x39f6d3a994cebea4199cec0404d0ec02a9ded2017fff2dff7fffffff80000001
const Fr_t TWO_INV {2147483649, 2147483647, 2147429887, 2849952257, 80800770, 429714436, 2496577188, 972477353};
// const Fr_t TEMP_ZERO {0, 0, 0, 0, 0, 0, 0, 0};
// const Fr_t TEMP_ONE {1, 0, 0, 0, 0, 0, 0, 0};

Polynomial tLookup_phase1_step_poly(const FrTensor& A, const FrTensor& S, 
    const Fr_t& alpha, const Fr_t& beta, const Fr_t& C, const vector<Fr_t>& u)
{
    if (A.size != S.size) throw std::runtime_error("A.size != S.size");
    uint D = A.size;
    FrTensor temp0(D >> 1), temp1(D >> 1), temp2(D >> 1), tempA0(D >> 1), tempA1(D >> 1);
    tLookup_phase1_poly_kernel<<<((D >> 1)+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        A.gpu_data, S.gpu_data, alpha, beta, temp0.gpu_data, temp1.gpu_data, temp2.gpu_data, tempA0.gpu_data, tempA1.gpu_data, D >> 1
    );
    cudaDeviceSynchronize();
    vector<Fr_t> u_(u.begin(), u.end() - 1);

    Polynomial p0 ({temp0(u_), temp1(u_), temp2(u_)}); //
    Polynomial p1 ({tempA0.sum(), tempA1.sum()});
    p0 *= Polynomial::eq(u.back());
    return p0 + p1 + C * TWO_INV;
}

KERNEL void tLookup_phase2_poly_eval_kernel(const Fr_t* A_data, const Fr_t* S_data, Fr_t alpha, Fr_t beta, Fr_t* out0, Fr_t* out1, Fr_t* out2, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        Fr_t c00 = A_data[tid];
        Fr_t c01 = blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid]);
        Fr_t c10 = blstrs__scalar__Scalar_add(S_data[tid], beta);
        Fr_t c11 = blstrs__scalar__Scalar_sub(S_data[tid + N_out], S_data[tid]);

        Fr_t alpha_mont = blstrs__scalar__Scalar_mont(alpha);
        out0[tid] = blstrs__scalar__Scalar_mul(alpha_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c00, c10)));
        out1[tid] = blstrs__scalar__Scalar_mul(alpha_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_add(blstrs__scalar__Scalar_mul(c01, c10), blstrs__scalar__Scalar_mul(c00, c11))));
        out2[tid] = blstrs__scalar__Scalar_mul(alpha_mont, blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(c01, c11)));
    }
}

KERNEL void tLookup_phase2_poly_sum_kernel(const Fr_t* A_data, Fr_t* out0, Fr_t* out1, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        out0[tid] = A_data[tid];
        out1[tid] = blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid]);
    }
}

KERNEL void tLookup_phase2_poly_dotprod_kernel(const Fr_t* A_data, const Fr_t* B_data, Fr_t* out0, Fr_t* out1, Fr_t* out2, uint N_out)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N_out)
    {
        Fr_t A0 = A_data[tid];
        Fr_t A1 = blstrs__scalar__Scalar_sub(A_data[tid + N_out], A_data[tid]);
        Fr_t B0 = B_data[tid];
        Fr_t B1 = blstrs__scalar__Scalar_sub(B_data[tid + N_out], B_data[tid]);

        out0[tid] = blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(A0, B0));
        out1[tid] = blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_add(blstrs__scalar__Scalar_mul(A1, B0), blstrs__scalar__Scalar_mul(A0, B1)));
        out2[tid] = blstrs__scalar__Scalar_mont(blstrs__scalar__Scalar_mul(A1, B1));
    }
}

Polynomial tLookup_phase2_step_poly(const FrTensor& A, const FrTensor& S, const FrTensor& B, const FrTensor& T, const FrTensor& m,
    const Fr_t& alpha_, const Fr_t& beta, const Fr_t& inv_size_ratio, const Fr_t& alpha_sq,
    const vector<Fr_t>& u)
{
    uint N = m.size;
    uint N_out = N >> 1;
    vector<Fr_t> u_(u.begin(), u.end() - 1);

    FrTensor temp0(N_out), temp1(N_out), temp2(N_out);
    tLookup_phase2_poly_eval_kernel<<<(N_out+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        A.gpu_data, S.gpu_data, alpha_, beta, temp0.gpu_data, temp1.gpu_data, temp2.gpu_data, N_out
    );
    cudaDeviceSynchronize();
    Polynomial p0 ({temp0(u_), temp1(u_), temp2(u_)});
    
    Fr_t coef = inv_size_ratio * alpha_sq;
    tLookup_phase2_poly_eval_kernel<<<(N_out+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        B.gpu_data, T.gpu_data, coef, beta, temp0.gpu_data, temp1.gpu_data, temp2.gpu_data, N_out
    );
    cudaDeviceSynchronize();
    p0 += {{temp0(u_), temp1(u_), temp2(u_)}};

    tLookup_phase2_poly_sum_kernel<<<(N_out+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        A.gpu_data, temp0.gpu_data, temp1.gpu_data, N_out
    );
    cudaDeviceSynchronize();
    Polynomial p1 ({temp0.sum(), temp1.sum()});

    tLookup_phase2_poly_dotprod_kernel<<<(N_out+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        m.gpu_data, B.gpu_data, temp0.gpu_data, temp1.gpu_data, temp2.gpu_data, N_out
    );
    cudaDeviceSynchronize();
    Polynomial p2 ({temp0.sum(), temp1.sum(), temp2.sum()});
    return Polynomial::eq(u.back()) * p0 + p1 - p2 * inv_size_ratio; 
}

Fr_t tLookup_phase2(const Fr_t& claim, const FrTensor& A, const FrTensor& S, const FrTensor& B, const FrTensor& T, const FrTensor& m,
    const Fr_t& alpha_, const Fr_t& beta, const Fr_t& inv_size_ratio, const Fr_t& alpha_sq, const vector<Fr_t>& u, vector<Fr_t> v2,
    vector<Polynomial>& proof, LookupProofArtifacts* artifacts = nullptr)
{
    if (!v2.size()) {
        if (A.size != 1 || S.size != 1 || B.size != 1 ||
            T.size != 1 || m.size != 1 || !u.empty())
            throw std::runtime_error("lookup terminal shape mismatch");
        const Fr_t a = A(0), s = S(0), b = B(0), t = T(0), count = m(0);
        if (artifacts) {
            artifacts->terminal_a = a;
            artifacts->terminal_s = s;
            artifacts->terminal_b = b;
            artifacts->terminal_t = t;
            artifacts->terminal_m = count;
        }
        proof_transcript_absorb_fr("lookup.terminal-A", a);
        proof_transcript_absorb_fr("lookup.terminal-S", s);
        proof_transcript_absorb_fr("lookup.terminal-B", b);
        proof_transcript_absorb_fr("lookup.terminal-T", t);
        proof_transcript_absorb_fr("lookup.terminal-m", count);
        ImmediateVerifyTimer terminal_timer;
        if (!verify_lookup_terminal(claim, a, s, b, t, count, alpha_, beta,
                                    inv_size_ratio, alpha_sq))
            throw std::runtime_error("lookup terminal claim mismatch");
        terminal_timer.stop();
        return claim;
    }
    auto p = tLookup_phase2_step_poly(A, S, B, T, m, alpha_, beta, inv_size_ratio, alpha_sq, u);
    proof.push_back(p);
    proof_transcript_absorb_poly("lookup.phase2.round", p);
    FrTensor new_A(A.size >> 1), new_S(S.size >> 1), new_B(B.size >> 1), new_T(T.size >> 1), new_m(m.size >> 1);

    ImmediateVerifyTimer verify_round;
    if (claim != p({0, 0, 0, 0, 0, 0, 0, 0}) + p({1, 0, 0, 0, 0, 0, 0, 0})) throw std::runtime_error("tLookup_phase2: claim != p(0) + p(1)");
    verify_round.stop();
    v2.back() = random_vec(1)[0];
    if (artifacts)
        artifacts->phase2_point[v2.size() - 1] = v2.back();

    tLookup_phase2_reduce_kernel<<<((A.size >> 1)+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        A.gpu_data, S.gpu_data, B.gpu_data, T.gpu_data, m.gpu_data,
        new_A.gpu_data, new_S.gpu_data, new_B.gpu_data, new_T.gpu_data, new_m.gpu_data,
        v2.back(), A.size >> 1
    );
    cudaDeviceSynchronize();

    return tLookup_phase2(p(v2.back()), new_A, new_S, new_B, new_T, new_m, alpha_ * Polynomial::eq(u.back(), v2.back()), beta, inv_size_ratio, alpha_sq * Polynomial::eq(u.back(), v2.back()), {u.begin(), u.end() - 1}, {v2.begin(), v2.end() - 1}, proof, artifacts);
}

Fr_t tLookup_phase1(const Fr_t& claim, const FrTensor& A, const FrTensor& S, const FrTensor& B, const FrTensor& T, const FrTensor& m,
    const Fr_t& alpha, const Fr_t& beta, const Fr_t& C, const Fr_t& inv_size_ratio, const Fr_t& alpha_sq, 
    const vector<Fr_t>& u, vector<Fr_t> v1, vector<Fr_t> v2,
    vector<Polynomial>& proof, LookupProofArtifacts* artifacts = nullptr)
{
    if (!v1.size())
    {
        return tLookup_phase2(claim, A, S, B, T, m, alpha, beta, inv_size_ratio, alpha_sq, u, v2, proof, artifacts);
    }
    else{
        auto p = tLookup_phase1_step_poly(A, S, alpha, beta, C, u);
        proof.push_back(p);
        proof_transcript_absorb_poly("lookup.phase1.round", p);
        FrTensor new_A(A.size >> 1), new_S(S.size >> 1);
        
        ImmediateVerifyTimer verify_round;
        if (claim != p({0, 0, 0, 0, 0, 0, 0, 0}) + p({1, 0, 0, 0, 0, 0, 0, 0})) throw std::runtime_error("tLookup_phase1: claim != p(0) + p(1)");
        verify_round.stop();
        v1.back() = random_vec(1)[0];
        if (artifacts)
            artifacts->phase1_point[v1.size() - 1] = v1.back();
        
        tLookup_phase1_reduce_kernel<<<(A.size+FrNumThread-1)/FrNumThread,FrNumThread>>>(
            A.gpu_data, S.gpu_data, new_A.gpu_data, new_S.gpu_data, v1.back(), A.size >> 1
        );
        cudaDeviceSynchronize();
        return tLookup_phase1(p(v1.back()), new_A, new_S, B, T, m, alpha * Polynomial::eq(u.back(), v1.back()), beta, C * TWO_INV, inv_size_ratio, alpha_sq, {u.begin(), u.end() - 1}, {v1.begin(), v1.end() - 1}, v2, proof, artifacts);
    }
}



Fr_t tlookup_prove_prepared(
    const FrTensor& A, const FrTensor& S,
    const FrTensor& B, const FrTensor& T,
    const FrTensor& m, const Fr_t& alpha, const Fr_t& beta,
    const std::vector<Fr_t>& u, std::vector<Polynomial>& proof,
    LookupProofArtifacts* artifacts) {
    const uint D = S.size, N = T.size;
    if (D < N || !N || (D & (D - 1)) || (N & (N - 1)) ||
        D % N || A.size != D || B.size != N || m.size != N ||
        u.size() != ceilLog2(D))
        throw std::runtime_error("invalid prepared lookup shape");
    const uint first_rounds = ceilLog2(D / N);
    const uint second_rounds = ceilLog2(N);
    std::vector<Fr_t> v1(first_rounds), v2(second_rounds);
    if (artifacts) {
        artifacts->phase1_point.resize(first_rounds);
        artifacts->phase2_point.resize(second_rounds);
    }
    const Fr_t C = alpha * alpha - (B * m).sum();
    const Fr_t alpha_sq = alpha * alpha;
    const Fr_t claim = alpha + alpha_sq;
    const Fr_t N_fr{N, 0, 0, 0, 0, 0, 0, 0};
    const Fr_t D_fr{D, 0, 0, 0, 0, 0, 0, 0};
    proof_transcript_absorb_fr("lookup.initial-claim", claim);
    proof_transcript_absorb_fr("lookup.multiplicity-claim", C);
    const Fr_t final_claim = tLookup_phase1(
        claim, A, S, B, T, m, alpha, beta, C, N_fr / D_fr,
        alpha_sq, u, v1, v2, proof, artifacts);
    proof_transcript_absorb_fr("lookup.final-claim", final_claim);
    if (artifacts) {
        artifacts->multiplicity_claim = C;
        artifacts->final_claim = final_claim;
    }
    return final_claim;
}

Fr_t tLookup::prove(const FrTensor& S, const FrTensor& m, const Fr_t& alpha, const Fr_t& beta, const vector<Fr_t>& u, const vector<Fr_t>& v, vector<Polynomial>& proof)
{
    const uint D = S.size;
    if (m.size != table.size) {
        throw std::runtime_error("m.size != table.size");
    }
    const uint N = m.size;

    const uint D_power_two = 1U << ceilLog2(D);
    if (D != D_power_two || D < N) {
        uint target_size = D_power_two;
        while (target_size < N) target_size <<= 1;
        auto S_padded = tlookup_pad_tensor(S, target_size, table(0));
        FrTensor m_padded(m);
        tlookup_add_multiplicity_kernel<<<1, 1>>>(
            m_padded.gpu_data, 0, target_size - D);
        cudaDeviceSynchronize();
        proof_transcript_absorb_tensor("lookup.padded-multiplicity", m_padded);
        return prove(S_padded, m_padded, alpha, beta,
                     random_vec(ceilLog2(target_size)),
                     vector<Fr_t>(ceilLog2(target_size)), proof);
    }

    if (D != 1 << ceilLog2(D) || N != 1 << ceilLog2(N) || D % N != 0) {
        throw std::runtime_error("D or N is not power of 2, or D is not divisible by N");
    }


    FrTensor A(D), B(N);
    tlookup_inv_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        S.gpu_data,
        beta,
        A.gpu_data,
        D
    );
    cudaDeviceSynchronize();

    tlookup_inv_kernel<<<(N+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        table.gpu_data,
        beta,
        B.gpu_data,
        N
    );
    cudaDeviceSynchronize();

    if (v.size() != ceilLog2(D)) throw std::runtime_error("v.size() != ceilLog2(D)");
    return tlookup_prove_prepared(A, S, B, table, m, alpha, beta,
                                  u, proof, nullptr);
} 

KERNEL void tlookuprange_init_kernel(Fr_t* table_ptr, int low, uint len, uint table_size)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < table_size)
    {
        int val = (tid < len) ? static_cast<int>(tid) + low : static_cast<int>(len) + low - 1;
        table_ptr[tid] = int_to_scalar(val);
    }
}


// tLookup is a super class of tLookupRange. The length has to be padded to be a power of 2
tLookupRange::tLookupRange(int low, uint len) : low(low), tLookup(1 << ceilLog2(len))
{
    // Get the pointer to the super class's table
    Fr_t* table_ptr = table.gpu_data;
    // Initialize the table
    tlookuprange_init_kernel<<<(table.size+FrNumThread-1)/FrNumThread,FrNumThread>>>(table_ptr, low, len, table.size);
    cudaDeviceSynchronize();
}

KERNEL void lookuprange_prep_kernel(const int* vals, int low, uint* indices, uint N)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N)
    {
        indices[tid] = static_cast<uint>(vals[tid] - low);
    }
}

FrTensor tLookupRange::prep(const int* vals, const uint D){
    // assign uint indices pointer on gpu
    uint* indices;
    cudaMalloc((void **)&indices, sizeof(uint) * D);
    // convert vals (which should be on gpu) to indices
    lookuprange_prep_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(vals, low, indices, D);
    cudaDeviceSynchronize();
    auto out = tLookup::prep(indices, D);
    cudaFree(indices);
    return out;
}

KERNEL void lookuprange_tensor_prep_kernel(const Fr_t* vals, int low, uint* indices, uint N)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N)
    {
        indices[tid] = blstrs__scalar__Scalar_sub(vals[tid], int_to_scalar(low)).val[0];
    }
}

FrTensor tLookupRange::prep(const FrTensor& vals){
    // assign uint indices pointer on gpu
    uint* indices;
    cudaMalloc((void **)&indices, sizeof(uint) * vals.size);
    // convert vals (which should be on gpu) to indices
    lookuprange_tensor_prep_kernel<<<(vals.size+FrNumThread-1)/FrNumThread,FrNumThread>>>(vals.gpu_data, low, indices, vals.size);
    cudaDeviceSynchronize();
    auto out = tLookup::prep(indices, vals.size);
    cudaFree(indices);
    return out;
}

tLookupRangeMapping::tLookupRangeMapping(int low, uint len, const FrTensor& mvals):
    tLookupRange(low, len), mapped_vals(1 << ceilLog2(len))
{
    if (mvals.size != len) throw std::runtime_error("mvals.size != len");
    // fill mapp_vals with zeros
    cudaMemset(mapped_vals.gpu_data, 0, sizeof(Fr_t) * mapped_vals.size);
    mapped_vals += mvals(mvals.size - 1);
    // copy vals to mapped_vals
    cudaMemcpy(mapped_vals.gpu_data, mvals.gpu_data, sizeof(Fr_t) * mvals.size, cudaMemcpyDeviceToDevice);
}

KERNEL void lookuprangemapping_kernel(const uint* indices, const Fr_t* val_ptr, Fr_t* out_ptr, uint N)
{
    const uint tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < N)
    {
        out_ptr[tid] = val_ptr[indices[tid]];
    }
}



pair<FrTensor, FrTensor> tLookupRangeMapping::operator()(const int* vals, const uint D)
{
    uint* indices;
    cudaMalloc((void **)&indices, sizeof(uint) * D);
    // convert vals (which should be on gpu) to indices
    lookuprange_prep_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(vals, low, indices, D);
    cudaDeviceSynchronize();
    auto m = tLookup::prep(indices, D);
    
    FrTensor y(D);
    lookuprangemapping_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(indices, mapped_vals.gpu_data, y.gpu_data, D);
    cudaDeviceSynchronize();
    cudaFree(indices);
    return {y, m};   
}

pair<FrTensor, FrTensor> tLookupRangeMapping::operator()(const FrTensor& vals)
{
    uint* indices;
    cudaMalloc((void **)&indices, sizeof(uint) * vals.size);
    // convert vals (which should be on gpu) to indices
    lookuprange_tensor_prep_kernel<<<(vals.size+FrNumThread-1)/FrNumThread,FrNumThread>>>(vals.gpu_data, low, indices, vals.size);
    cudaDeviceSynchronize();
    auto m = tLookup::prep(indices, vals.size);
    FrTensor y(vals.size);
    lookuprangemapping_kernel<<<(vals.size+FrNumThread-1)/FrNumThread,FrNumThread>>>(indices, mapped_vals.gpu_data, y.gpu_data, vals.size);
    cudaDeviceSynchronize();
    cudaFree(indices);
    return {y, m};   
}

KERNEL void tlookuprange_pad_m(Fr_t* m_ptr, uint index_padded, uint num_added)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
        m_ptr[index_padded] = blstrs__scalar__Scalar_add(m_ptr[index_padded], {num_added, 0, 0, 0, 0, 0, 0, 0});
}

Fr_t tLookupRangeMapping::prove(const FrTensor& S_in, const FrTensor& S_out, const FrTensor& m, 
        const Fr_t& r, const Fr_t& alpha, const Fr_t& beta, 
        const vector<Fr_t>& u, const vector<Fr_t>& v, vector<Polynomial>& proof)
{
    const uint D = S_in.size;
    if (m.size != table.size) throw std::runtime_error("m.size != table.size");
    const uint N = m.size;

    const uint D_power_two = 1U << ceilLog2(D);
    if (D != D_power_two || D < N)
    {
        uint target_size = D_power_two;
        while (target_size < N) target_size <<= 1;
        auto S_in_ = tlookup_pad_tensor(S_in, target_size, table(0));
        auto S_out_ = tlookup_pad_tensor(S_out, target_size, mapped_vals(0));
        FrTensor m_(m);
        tlookuprange_pad_m<<<1,1>>>(m_.gpu_data, 0, target_size - D);
        cudaDeviceSynchronize();
        proof_transcript_absorb_tensor("lookup.padded-multiplicity", m_);
        return prove(S_in_, S_out_, m_, r, alpha, beta,
                     random_vec(ceilLog2(target_size)),
                     vector<Fr_t>(ceilLog2(target_size)), proof);
    }

    if (N != 1 << ceilLog2(N) || D % N != 0) {
        throw std::runtime_error("N is not power of 2, or D is not divisible by N");
    }

    FrTensor A(D), B(N);
    auto S_com = S_in + S_out * r;
    auto T_com = table + mapped_vals * r;
    tlookup_inv_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        S_com.gpu_data,
        beta,
        A.gpu_data,
        D
    );
    cudaDeviceSynchronize();

    tlookup_inv_kernel<<<(N+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        T_com.gpu_data,
        beta,
        B.gpu_data,
        N
    );
    cudaDeviceSynchronize();

    if (u.size() != ceilLog2(D)) throw std::runtime_error("u.size() != ceilLog2(D)");
    if (v.size() != ceilLog2(D)) throw std::runtime_error("v.size() != ceilLog2(D)");

    vector<Fr_t> v1 = {v.begin(), v.begin() + ceilLog2(D / N)};
    vector<Fr_t> v2 = {v.begin() + ceilLog2(D / N), v.end()};

    Fr_t C = alpha * alpha - (B * m).sum();
    
    Fr_t alpha_sq = alpha * alpha;
    Fr_t claim = alpha + alpha_sq;
    Fr_t N_Fr = {N, 0, 0, 0, 0, 0, 0, 0};
    Fr_t D_Fr = {D, 0, 0, 0, 0, 0, 0, 0};

    proof_transcript_absorb_fr("lookup.initial-claim", claim);
    proof_transcript_absorb_fr("lookup.multiplicity-claim", C);
    const Fr_t final_claim = tLookup_phase1(claim, A, S_com, B, T_com, m,
        alpha, beta, C, N_Fr / D_Fr, alpha_sq, 
        u, v1, v2, proof);
    proof_transcript_absorb_fr("lookup.final-claim", final_claim);
    return final_claim;
}

Fr_t tLookupRangeMapping::prove_two_outputs(
    const FrTensor& S_in, const FrTensor& S_out_first,
    const FrTensor& S_out_second, const FrTensor& m,
    const tLookupRangeMapping& second_mapping,
    const Fr_t& r_first, const Fr_t& r_second,
    const Fr_t& alpha, const Fr_t& beta,
    const vector<Fr_t>& u, const vector<Fr_t>& v,
    vector<Polynomial>& proof)
{
    const uint D = S_in.size;
    if (S_out_first.size != D || S_out_second.size != D)
        throw std::runtime_error("two-output lookup query size mismatch");
    if (m.size != table.size || second_mapping.table.size != table.size ||
        second_mapping.mapped_vals.size != mapped_vals.size ||
        second_mapping.low != low)
        throw std::runtime_error("two-output lookup table mismatch");
    const uint N = m.size;

    const uint D_power_two = 1U << ceilLog2(D);
    if (D != D_power_two || D < N)
    {
        uint target_size = D_power_two;
        while (target_size < N) target_size <<= 1;
        auto S_in_ = tlookup_pad_tensor(S_in, target_size, table(0));
        auto S_out_first_ = tlookup_pad_tensor(
            S_out_first, target_size, mapped_vals(0));
        auto S_out_second_ = tlookup_pad_tensor(
            S_out_second, target_size, second_mapping.mapped_vals(0));
        FrTensor m_(m);
        tlookuprange_pad_m<<<1,1>>>(m_.gpu_data, 0, target_size - D);
        cudaDeviceSynchronize();
        proof_transcript_absorb_tensor("lookup.padded-multiplicity", m_);
        return prove_two_outputs(
            S_in_, S_out_first_, S_out_second_, m_, second_mapping,
            r_first, r_second, alpha, beta,
            random_vec(ceilLog2(target_size)),
            vector<Fr_t>(ceilLog2(target_size)), proof);
    }

    if (N != 1U << ceilLog2(N) || D % N != 0)
        throw std::runtime_error(
            "two-output lookup table is not power-of-two aligned");

    FrTensor A(D), B(N);
    auto S_com = S_in + S_out_first * r_first +
                 S_out_second * r_second;
    auto T_com = table + mapped_vals * r_first +
                 second_mapping.mapped_vals * r_second;
    tlookup_inv_kernel<<<(D+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        S_com.gpu_data, beta, A.gpu_data, D);
    tlookup_inv_kernel<<<(N+FrNumThread-1)/FrNumThread,FrNumThread>>>(
        T_com.gpu_data, beta, B.gpu_data, N);
    cudaDeviceSynchronize();

    if (u.size() != ceilLog2(D) || v.size() != ceilLog2(D))
        throw std::runtime_error("two-output lookup challenge size mismatch");
    vector<Fr_t> v1 = {v.begin(), v.begin() + ceilLog2(D / N)};
    vector<Fr_t> v2 = {v.begin() + ceilLog2(D / N), v.end()};

    Fr_t C = alpha * alpha - (B * m).sum();
    Fr_t alpha_sq = alpha * alpha;
    Fr_t claim = alpha + alpha_sq;
    Fr_t N_Fr = {N, 0, 0, 0, 0, 0, 0, 0};
    Fr_t D_Fr = {D, 0, 0, 0, 0, 0, 0, 0};
    proof_transcript_absorb_fr("lookup.initial-claim", claim);
    proof_transcript_absorb_fr("lookup.multiplicity-claim", C);
    const Fr_t final_claim = tLookup_phase1(
        claim, A, S_com, B, T_com, m, alpha, beta, C,
        N_Fr / D_Fr, alpha_sq, u, v1, v2, proof);
    proof_transcript_absorb_fr("lookup.final-claim", final_claim);
    return final_claim;
}
