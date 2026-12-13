// M3 Fused CUDA Kernel (sm_89 Ada Lovelace — RTX 4080):
//   fourd_ecpbc_hybrid_su2_f32:
//     Parallel Hybrid Non-Abelian SU(2) Unit-Quaternion Product + MeanPool Concept Encoder
//     1 block per patch -> encodes thousands of adaptive E-CPBC byte patches in microseconds!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// D_half = D / 2 (e.g. 64 for D=128); N_quat = D_half / 4 (16 quaternions)
__global__ void ecpbc_hybrid_su2_f32_k(
    const uint8_t* __restrict__ bytes,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ ends,
    const float* __restrict__ e_mean,  // [256, D_half]
    const float* __restrict__ e_quat,  // [256, N_quat, 4]
    float* __restrict__ out,           // [N_patches, 2 * D_half]
    int N_patches, int D_half
) {
    int p = blockIdx.x;
    if (p >= N_patches) return;
    int s = starts[p];
    int e = ends[p];
    int len = e - s;
    int tid = threadIdx.x;
    int n_quat = D_half >> 2;
    float* dst = out + (size_t)p * (2 * D_half);

    // First D_half threads compute MeanPool half
    if (tid < D_half) {
        float acc = 0.0f;
        for (int i = s; i < e; ++i) {
            int b = (int)bytes[i];
            acc += e_mean[b * D_half + tid];
        }
        dst[tid] = (len > 0) ? (acc / (float)len) : 0.0f;
    }

    // Next n_quat threads compute Non-Abelian SU(2) unit-quaternion ordered product!
    if (tid >= D_half && tid < D_half + n_quat) {
        int q = tid - D_half;
        float w1 = 1.0f, x1 = 0.0f, y1 = 0.0f, z1 = 0.0f;
        for (int i = s; i < e; ++i) {
            int b = (int)bytes[i];
            const float* eq = e_quat + (b * n_quat + q) * 4;
            float w2 = eq[0], x2 = eq[1], y2 = eq[2], z2 = eq[3];
            float nw = w1*w2 - x1*x2 - y1*y2 - z1*z2;
            float nx = w1*x2 + x1*w2 + y1*z2 - z1*y2;
            float ny = w1*y2 - x1*z2 + y1*w2 + z1*x2;
            float nz = w1*z2 + x1*y2 - y1*x2 + z1*w2;
            w1 = nw; x1 = nx; y1 = ny; z1 = nz;
        }
        int off = D_half + q * 4;
        dst[off]     = w1;
        dst[off + 1] = x1;
        dst[off + 2] = y1;
        dst[off + 3] = z1;
    }
}

extern "C" {

int fourd_ecpbc_hybrid_su2_f32(
    const uint8_t* bytes, const int32_t* starts, const int32_t* ends,
    const float* e_mean, const float* e_quat, float* out,
    int N_patches, int D_half
) {
    int threads = D_half + (D_half >> 2);
    int block_dim = ((threads + 31) / 32) * 32;
    ecpbc_hybrid_su2_f32_k<<<(unsigned)N_patches, (unsigned)block_dim>>>(
        bytes, starts, ends, e_mean, e_quat, out, N_patches, D_half
    );
    return (int)cudaGetLastError();
}

} // extern "C"
