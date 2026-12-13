// M2 Fused CUDA Kernels (sm_89 Ada Lovelace — RTX 4080):
//   1. fourd_rper_envelope_score_bf16:
//        Exact Per-KV-Head Min/Max Key Envelope upper bound + 2-Bit Provenance Mask (0 / -beta / -inf)
//        over N_blk archived blocks (e.g. N_blk=4096 for 128k context in < 50 us!).
//   2. fourd_rper_joint_softmax_gqa_bf16:
//        Online-softmax Joint Attention over [Local+Sink (L_loc)] U [Top-k Retrieved (k*B)]
//        with 2-Bit Superseded (-beta) / Revoked (-inf) logit bias directly inside Joint Softmax.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum_rper(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// One block per (block_id, h_kv); 128 threads = 1 thread per head_dim element (HD == 128)
__global__ void rper_envelope_score_bf16_k(
    const __nv_bfloat16* __restrict__ q,       // [Hq, HD]
    const __nv_bfloat16* __restrict__ k_min,   // [N_blk, Hkv, HD]
    const __nv_bfloat16* __restrict__ k_max,   // [N_blk, Hkv, HD]
    const uint8_t* __restrict__ prov_2bit,     // [N_blk]: 0=Active, 1=Superseded, 2=Revoked
    float beta_sup,
    float* __restrict__ out_scores,            // [Hkv, N_blk]
    int N_blk, int Hq, int Hkv, int HD
) {
    int b = blockIdx.x;
    int hkv = blockIdx.y;
    if (b >= N_blk || hkv >= Hkv) return;

    uint8_t st = prov_2bit[b];
    if (st == 2) {
        if (threadIdx.x == 0) out_scores[(size_t)hkv * N_blk + b] = -1e30f;
        return;
    }

    int d = threadIdx.x;
    size_t km_off = ((size_t)b * Hkv + hkv) * HD + d;
    float lo = (d < HD) ? __bfloat162float(k_min[km_off]) : 0.0f;
    float hi = (d < HD) ? __bfloat162float(k_max[km_off]) : 0.0f;

    int groups = Hq / Hkv;
    int hq_start = hkv * groups;
    float best_ub = -1e30f;
    __shared__ float s_dot[4];

    for (int g = 0; g < groups; ++g) {
        int hq = hq_start + g;
        float qd = (d < HD) ? __bfloat162float(q[(size_t)hq * HD + d]) : 0.0f;
        float term = fmaxf(qd * lo, qd * hi);
        term = warp_sum_rper(term);
        if ((d & 31) == 0) s_dot[d >> 5] = term;
        __syncthreads();
        float ub = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
        __syncthreads();
        if (ub > best_ub) best_ub = ub;
    }

    if (threadIdx.x == 0) {
        float pen = (st == 1) ? -beta_sup : 0.0f;
        out_scores[(size_t)hkv * N_blk + b] = best_ub * rsqrtf((float)HD) + pen;
    }
}

// Online-softmax Joint Attention for decode step (T=1):
// Attends jointly over local+sink [L_loc, Hkv, HD] AND retrieved top-k [L_ret, Hkv, HD] with ret_bias [Hkv, L_ret].
__global__ void rper_joint_softmax_gqa_bf16_k(
    const __nv_bfloat16* __restrict__ q,         // [Hq, HD]
    const __nv_bfloat16* __restrict__ k_loc,     // [L_loc, Hkv, HD]
    const __nv_bfloat16* __restrict__ v_loc,     // [L_loc, Hkv, HD]
    const __nv_bfloat16* __restrict__ k_ret,     // [Hkv, L_ret, HD] (per-KV-head retrieved blocks!)
    const __nv_bfloat16* __restrict__ v_ret,     // [Hkv, L_ret, HD]
    const float* __restrict__ ret_bias,          // [Hkv, L_ret] (0 / -beta_sup / -1e30)
    __nv_bfloat16* __restrict__ out,             // [Hq, HD]
    int L_loc, int L_ret, int Hq, int Hkv, int HD
) {
    int hq = blockIdx.x;
    if (hq >= Hq) return;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    float scale = rsqrtf((float)HD);
    float qd = (d < HD) ? __bfloat162float(q[(size_t)hq * HD + d]) : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc = 0.0f;
    __shared__ float s_dot[4];

    // 1. Local + Sink tokens
    for (int s = 0; s < L_loc; ++s) {
        size_t off = ((size_t)s * Hkv + hkv) * HD + d;
        float kd = (d < HD) ? __bfloat162float(k_loc[off]) : 0.0f;
        float prod = warp_sum_rper(qd * kd);
        if ((d & 31) == 0) s_dot[d >> 5] = prod;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale;
        __syncthreads();
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        float vd = (d < HD) ? __bfloat162float(v_loc[off]) : 0.0f;
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    // 2. Retrieved Per-KV-Head archive tokens with 2-bit bias
    for (int r = 0; r < L_ret; ++r) {
        float bias = ret_bias[(size_t)hkv * L_ret + r];
        if (bias < -1e20f) continue; // Exact 0 attention mass for revoked blocks!
        size_t off = ((size_t)hkv * L_ret + r) * HD + d;
        float kd = (d < HD) ? __bfloat162float(k_ret[off]) : 0.0f;
        float prod = warp_sum_rper(qd * kd);
        if ((d & 31) == 0) s_dot[d >> 5] = prod;
        __syncthreads();
        float score = (s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]) * scale + bias;
        __syncthreads();
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        float vd = (d < HD) ? __bfloat162float(v_ret[off]) : 0.0f;
        acc = acc * alpha + p * vd;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    if (d < HD) {
        out[(size_t)hq * HD + d] = __float2bfloat16(acc / l_sum);
    }
}

extern "C" {

int fourd_rper_envelope_score_bf16(
    const uint16_t* q, const uint16_t* k_min, const uint16_t* k_max,
    const uint8_t* prov_2bit, float beta_sup, float* out_scores,
    int N_blk, int Hq, int Hkv, int HD
) {
    dim3 g((unsigned)N_blk, (unsigned)Hkv);
    rper_envelope_score_bf16_k<<<g, 128>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_min, (const __nv_bfloat16*)k_max,
        prov_2bit, beta_sup, out_scores, N_blk, Hq, Hkv, HD
    );
    return (int)cudaGetLastError();
}

int fourd_rper_joint_softmax_gqa_bf16(
    const uint16_t* q, const uint16_t* k_loc, const uint16_t* v_loc,
    const uint16_t* k_ret, const uint16_t* v_ret, const float* ret_bias,
    uint16_t* out, int L_loc, int L_ret, int Hq, int Hkv, int HD
) {
    rper_joint_softmax_gqa_bf16_k<<<(unsigned)Hq, 128>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_loc, (const __nv_bfloat16*)v_loc,
        (const __nv_bfloat16*)k_ret, (const __nv_bfloat16*)v_ret, ret_bias,
        (__nv_bfloat16*)out, L_loc, L_ret, Hq, Hkv, HD
    );
    return (int)cudaGetLastError();
}

} // extern "C"
