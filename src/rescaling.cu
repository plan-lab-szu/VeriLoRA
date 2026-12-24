#include "rescaling.cuh"
#include "proof-transcript.cuh"
#include "verify-timing.cuh"

namespace {
FrTensor pad_lookup_query(const FrTensor& input, uint minimum_size,
                          const Fr_t& pad_value)
{
    uint target_size = 1U << ceilLog2(input.size);
    while (target_size < minimum_size) target_size <<= 1;
    FrTensor out(target_size);
    cudaMemset(out.gpu_data, 0, sizeof(Fr_t) * target_size);
    out += pad_value;
    cudaMemcpy(out.gpu_data, input.gpu_data, sizeof(Fr_t) * input.size,
               cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize();
    return out;
}
}

Rescaling::Rescaling(uint scaling_factor): scaling_factor(scaling_factor), tl_rem(-static_cast<int>(scaling_factor>>1), scaling_factor), rem_tensor_ptr(nullptr)
{
}

// void decomp(const FrTensor& X, FrTensor& sign, FrTensor& abs, FrTensor& rem, FrTensor& rem_ind);
KERNEL void rescaling_kernel(Fr_t* in_ptr, Fr_t* out_ptr, Fr_t* rem_ptr, long scaling_factor, uint N)
{
    uint tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N)
    {   
        long hsf = scaling_factor >> 1;
        long x = scalar_to_long(in_ptr[tid]);
        long temp = (x + hsf) % scaling_factor;
        long x_rem = (temp < 0 ? temp + scaling_factor : temp) - hsf;
        long x_rescaled = (x - x_rem) / scaling_factor;
        out_ptr[tid] = long_to_scalar(x_rescaled);
        rem_ptr[tid] = long_to_scalar(x_rem);
    }
}

FrTensor Rescaling::operator()(const FrTensor& X)
{
    if (rem_tensor_ptr) delete rem_tensor_ptr;
    rem_tensor_ptr = new FrTensor(X.size);

    FrTensor out(X.size);
    uint block_size = 256;
    rescaling_kernel<<<(X.size + block_size - 1) / block_size, block_size>>>(X.gpu_data, out.gpu_data, rem_tensor_ptr->gpu_data, scaling_factor, X.size);
    cudaDeviceSynchronize();
    
    return out;
}

Rescaling::~Rescaling()
{
    if (rem_tensor_ptr) delete rem_tensor_ptr;
}

vector<Claim> Rescaling::prove(const FrTensor& X, const FrTensor& X_)
{
    if (X.size != X_.size)
    {
        throw std::runtime_error("Error: the size of X and X_ should be the same.");
    }

    vector<Polynomial> proof;

    auto rem = rem_tensor_ptr -> pad({rem_tensor_ptr -> size});
    auto lookup_rem = pad_lookup_query(rem, tl_rem.table.size, tl_rem.table(0));
    auto m = tl_rem.prep(lookup_rem);
    proof_transcript_absorb_tensor("rescale.input", X);
    proof_transcript_absorb_tensor("rescale.quotient", X_);
    proof_transcript_absorb_tensor("rescale.remainder", rem);
    proof_transcript_absorb_tensor("rescale.lookup-query", lookup_rem);
    proof_transcript_absorb_tensor("rescale.lookup-multiplicity", m);
    auto u = random_vec(ceilLog2(X.size));

    // cout << X << endl;
    // cout << X_ << endl;
    // cout << rem << endl;
    // cout << m << endl;
    // cout << tl_rem.table << endl;
    
    ImmediateVerifyTimer relation_timer;
    const Fr_t input_claim = X(u);
    const Fr_t quotient_claim = X_(u);
    const Fr_t remainder_claim = rem(u);
    if (input_claim != quotient_claim *
            Fr_t({scaling_factor, 0, 0, 0, 0, 0, 0, 0}) + remainder_claim)
    {
        throw std::runtime_error("Error: the rem is not correct.");
    }
    relation_timer.stop();
    proof_transcript_absorb_fr("rescale.input-claim", input_claim);
    proof_transcript_absorb_fr("rescale.quotient-claim", quotient_claim);
    proof_transcript_absorb_fr("rescale.remainder-claim", remainder_claim);
    auto rand_temp = random_vec(2);
    auto lookup_u = random_vec(ceilLog2(lookup_rem.size));
    vector<Fr_t> lookup_v(ceilLog2(lookup_rem.size));
    // cout << rem << endl;
    // cout << rem.sum() << endl;
    // cout << m << endl;
    // cout << tl_rem.table << endl;
    // cout << m*tl_rem.table << endl;
    // cout << (m*tl_rem.table).sum() << endl;
    tl_rem.prove(lookup_rem, m, rand_temp[0], rand_temp[1],
                 lookup_u, lookup_v, proof);

    
    
    return {};
}
