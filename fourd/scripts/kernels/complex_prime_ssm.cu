// M3b Fused CUDA Kernel (sm_89 Ada Lovelace — RTX 4080):
//   fourd_complex_prime_ssm_step_f32:
//     O(1)-Memory Single-Step Complex State Rotation Recurrence with Prime-Logarithmic
//     Non-Resonant Frequencies (omega_h = ln(p_h)):
//       S_h^{(t)} = gamma_h * e^{i * omega_h} * S_h^{(t-1)} + k_h^{(t)} (x) v_h^{(t)}
//       o_h^{(t)} = (1 / sqrt(hd)) * Re( (q_h^{(t)})^T S_h^{(t)} )
//     Zero KV-cache growth: state size is strictly O(H * (hd/2) * hd * 2) = 160 KB/layer (H=10, hd=64)!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__global__ void complex_prime_ssm_step_f32_k(
    const float* __restrict__ q,          // [H, hd]
    const float* __restrict__ k,          // [H, hd]
    const float* __restrict__ v,          // [H, hd]
    const float* __restrict__ gamma,      // [H]
    const float* __restrict__ cos_omega,  // [H]
    const float* __restrict__ sin_omega,  // [H]
    float* __restrict__ state_re,         // [H, hd/2, hd]
    float* __restrict__ state_im,         // [H, hd/2, hd]
    float* __restrict__ out,              // [H, hd]
    int H, int hd
) {
    int h = blockIdx.x;
    int m = threadIdx.x;
    if (h >= H || m >= hd) return;

    extern __shared__ float smem[];
    float* sq = smem;          // [hd]
    float* sk = smem + hd;     // [hd]

    sq[m] = q[h * hd + m];
    sk[m] = k[h * hd + m];
    __syncthreads();

    float vm = v[h * hd + m];
    float g = gamma[h];
    float gc = g * cos_omega[h];
    float gs = g * sin_omega[h];

    int half_d = hd >> 1;
    size_t base = (size_t)h * (size_t)half_d * (size_t)hd;
    float acc = 0.0f;

    for (int j = 0; j < half_d; ++j) {
        size_t idx = base + (size_t)j * (size_t)hd + (size_t)m;
        float sr = state_re[idx];
        float si = state_im[idx];

        float kr = sk[2 * j];
        float ki = sk[2 * j + 1];

        // Complex rotation by gamma * e^{i * omega_h} + outer product k_j * v_m
        float nsr = gc * sr - gs * si + kr * vm;
        float nsi = gs * sr + gc * si + ki * vm;

        state_re[idx] = nsr;
        state_im[idx] = nsi;

        float qr = sq[2 * j];
        float qi = sq[2 * j + 1];
        acc += qr * nsr + qi * nsi;
    }

    out[h * hd + m] = acc * rsqrtf((float)hd);
}

extern "C" {

int fourd_complex_prime_ssm_step_f32(
    const float* q, const float* k, const float* v,
    const float* gamma, const float* cos_omega, const float* sin_omega,
    float* state_re, float* state_im, float* out,
    int H, int hd
) {
    size_t smem_bytes = (size_t)(2 * hd) * sizeof(float);
    complex_prime_ssm_step_f32_k<<<(unsigned)H, (unsigned)hd, smem_bytes>>>(
        q, k, v, gamma, cos_omega, sin_omega, state_re, state_im, out, H, hd
    );
    return (int)cudaGetLastError();
}

} // extern "C"
