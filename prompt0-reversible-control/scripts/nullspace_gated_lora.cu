// M1 Fused CUDA Kernels (sm_89 Ada Lovelace — RTX 4080):
//   1. fourd_internal_gate_f32:
//        g_c(h) = sigmoid( <w_c, RMSNorm(h, eps)> + b_c )
//        Evaluated once at prompt-end hidden state h_{L-4} and latched across generated tokens.
//   2. fourd_gated_simplex_lora_add_f32:
//        y[t, o] += (scale * g_c) * sum_{r} B[o, r] * (sum_{i} A[r, i] * x[t, i])
//        Exact bit-identical bypass (y untouched, max|diff| == 0.0) when active == 0.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void internal_gate_kernel_f32(
    const float* __restrict__ h,      // [D]
    const float* __restrict__ w_c,    // [D]
    float b_c,
    float eps,
    int D,
    float* __restrict__ out_gate      // [1]
) {
    __shared__ float s_sq[32];
    __shared__ float s_dot[32];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;

    float sq = 0.0f;
    float dot = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float hv = h[i];
        sq += hv * hv;
        dot += hv * w_c[i];
    }
    sq = warp_reduce_sum(sq);
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        s_sq[warp] = sq;
        s_dot[warp] = dot;
    }
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < n_warps) ? s_sq[lane] : 0.0f;
        float total_dot = (lane < n_warps) ? s_dot[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        total_dot = warp_reduce_sum(total_dot);
        if (lane == 0) {
            float inv_rms = rsqrtf(total_sq / (float)D + eps);
            float logit = total_dot * inv_rms + b_c;
            out_gate[0] = 1.0f / (1.0f + expf(-logit));
        }
    }
}

// Stage 1: z[t, r] = sum_i x[t, i] * A[r, i]   (T x R, typically R <= 16)
__global__ void lora_proj_a_kernel_f32(
    const float* __restrict__ x,   // [T, D_in]
    const float* __restrict__ A,   // [R, D_in]
    float* __restrict__ z,         // [T, R]
    int T,
    int D_in,
    int R
) {
    int t = blockIdx.x;
    int r = blockIdx.y;
    if (t >= T || r >= R) return;

    __shared__ float s_acc[32];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int n_warps = blockDim.x >> 5;

    const float* xt = x + (size_t)t * D_in;
    const float* ar = A + (size_t)r * D_in;
    float acc = 0.0f;
    for (int i = tid; i < D_in; i += blockDim.x) {
        acc += xt[i] * ar[i];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_acc[warp] = acc;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < n_warps) ? s_acc[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) z[(size_t)t * R + r] = v;
    }
}

// Stage 2: y[t, o] += (scale * g_c) * sum_r B[o, r] * z[t, r]
__global__ void lora_proj_b_add_kernel_f32(
    const float* __restrict__ z,       // [T, R]
    const float* __restrict__ B,       // [D_out, R]
    const float* __restrict__ gate_ptr,// [1]
    float scale,
    float* __restrict__ y,             // [T, D_out] (in-place residual add)
    int T,
    int D_out,
    int R
) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || o >= D_out) return;

    float g = gate_ptr[0] * scale;
    const float* zt = z + (size_t)t * R;
    const float* bo = B + (size_t)o * R;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc += bo[r] * zt[r];
    }
    y[(size_t)t * D_out + o] += g * acc;
}

extern "C" {

int fourd_cuda_device_info(char* name_buf, int buf_len, int* sm_major, int* sm_minor, size_t* total_mem) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) return (int)err;
    snprintf(name_buf, (size_t)buf_len, "%s", prop.name);
    *sm_major = prop.major;
    *sm_minor = prop.minor;
    *total_mem = prop.totalGlobalMem;
    return 0;
}

int fourd_cuda_malloc(void** ptr, size_t bytes) {
    return (int)cudaMalloc(ptr, bytes);
}

int fourd_cuda_free(void* ptr) {
    return (int)cudaFree(ptr);
}

int fourd_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
}

int fourd_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return (int)cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost);
}

int fourd_cuda_sync(void) {
    return (int)cudaDeviceSynchronize();
}

int fourd_internal_gate_f32(
    const float* d_h,
    const float* d_w_c,
    float b_c,
    float eps,
    int D,
    float* d_out_gate
) {
    internal_gate_kernel_f32<<<1, 256>>>(d_h, d_w_c, b_c, eps, D, d_out_gate);
    return (int)cudaGetLastError();
}

int fourd_gated_simplex_lora_add_f32(
    int active,
    const float* d_x,
    const float* d_A,
    const float* d_B,
    const float* d_gate,
    float* d_z_scratch,
    float scale,
    float* d_y,
    int T,
    int D_in,
    int D_out,
    int R
) {
    // Hardware-level exact 0.0 bypass when detached (Theorem P3-4 / P4-5)
    if (active == 0) return 0;

    dim3 grid_a((unsigned)T, (unsigned)R);
    lora_proj_a_kernel_f32<<<grid_a, 256>>>(d_x, d_A, d_z_scratch, T, D_in, R);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    int threads_b = 256;
    dim3 grid_b((unsigned)((D_out + threads_b - 1) / threads_b), (unsigned)T);
    lora_proj_b_add_kernel_f32<<<grid_b, threads_b>>>(d_z_scratch, d_B, d_gate, scale, d_y, T, D_out, R);
    return (int)cudaGetLastError();
}

} // extern "C"
