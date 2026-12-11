// mouselens · CUDA GPU Kernels (Coalescing, Stride, Divergence, Bank Conflict, Compute Peak)

// 1. Coalesced 128B global memory vector add (32/32 warp, 100% sector util, mem-bw bound)
extern "C" __global__ void vec_add_coalesced(const float* __restrict__ a,
                                             const float* __restrict__ b,
                                             float* __restrict__ out,
                                             int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

// 2. Uncoalesced stride-8 global memory access (8x sector waste!)
extern "C" __global__ void vec_stride_uncoalesced(const float* __restrict__ a,
                                                  float* __restrict__ out,
                                                  int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx * 8] * 2.0f + 1.0f;
    }
}

// 3. Intra-warp branch divergence (even vs odd threads serialize 2 passes -> 50% warp util)
extern "C" __global__ void warp_divergent_kernel(const float* __restrict__ a,
                                                 const float* __restrict__ w,
                                                 float* __restrict__ out,
                                                 int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float x = a[idx];
        if ((threadIdx.x & 1) == 0) {
            out[idx] = x * w[idx] + 1.0f;
        } else {
            out[idx] = x * 0.25f - 1.0f;
        }
    }
}

// 4. Shared memory 32-way bank conflict (tile[32][32] column read)
extern "C" __global__ void shared_bank_conflict(const float* __restrict__ in,
                                                float* __restrict__ out) {
    __shared__ float tile[32][32];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    tile[ty][tx] = in[ty * 32 + tx];
    __syncthreads();
    out[ty * 32 + tx] = tile[tx][ty] * 1.5f;
}

// 5. Shared memory padded (tile[32][33] -> 1-way conflict-free!)
extern "C" __global__ void shared_bank_padded(const float* __restrict__ in,
                                              float* __restrict__ out) {
    __shared__ float tile[32][33];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    tile[ty][tx] = in[ty * 32 + tx];
    __syncthreads();
    out[ty * 32 + tx] = tile[tx][ty] * 1.5f;
}

// 6. High Arithmetic Intensity FMA loop (compute-bound, tests register count & occupancy)
extern "C" __global__ void heavy_fma_compute(const float* __restrict__ a,
                                             float* __restrict__ out,
                                             int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v0 = a[idx];
        float v1 = v0 + 0.1f;
        float v2 = v0 + 0.2f;
        float v3 = v0 + 0.3f;
        #pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            v0 = v0 * 1.001f + v1;
            v1 = v1 * 0.999f + v2;
            v2 = v2 * 1.002f + v3;
            v3 = v3 * 0.998f + v0;
        }
        out[idx] = v0 + v1 + v2 + v3;
    }
}
