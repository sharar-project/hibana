// Native GB10 (SM 12.0/12.1) CUDA kernels for NemoChonk DFly2 speculative drafting:
//   1. indexed_kxk_step1 / indexed_kxk_batched: fused Tensor-Core (mma.m16n8k16) & warp-dot
//      indexed LM-head logits (BF16 / MXFP8) with zero [B, N-1, K, D] FP32 materialization.
//   2. residual_add_rmsnorm[_w3], embed_rmsnorm, prep_fusion_in, build_fused_blocks,
//      final_norm_and_hc_quant, pack_hc0_and_quant_w3: fused RMSNorm / scatter / MXFP8 & W3 quant ops.
//   3. silu_and_mul_{mxfp8,w3}, hc_add_silu_mul, hc_add_residual: fused SwiGLU & split-HC ops.
//   4. build_dfly_reuse_topk, kxk_chain_walk: vectorized sparse KV top-k reuse & KxK chain walk.
//   5. w3_gemm_topk: fused 3-bit / 2-bit LM-head GEMM + exact online top-R (1 <= R <= 64).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace {

constexpr int kWarps = 4;
constexpr int kBlockRows = kWarps * 32;  // 128
constexpr int kChunk = 128;
constexpr int kScaleWords = 8;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename... Params, typename... Args>
cudaError_t launch_kernel(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...);
}

template <typename... Params, typename... Args>
cudaError_t launch_dependent(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kernel, static_cast<Params>(args)...);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float quad_max(float v) {
  const uint32_t mask = 0xfu << ((threadIdx.x & 31) & ~3);
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1));
  return fmaxf(v, __shfl_xor_sync(mask, v, 2));
}

template <int WARPS>
__device__ __forceinline__ float block_rstd(float ss, int D, float eps, float* s_sum, int warp, int lane) {
  ss = warp_sum(ss);
  if (lane == 0) s_sum[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = warp_sum((lane < WARPS) ? s_sum[lane] : 0.0f);
    if (lane == 0) s_sum[0] = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  return s_sum[0];
}

__device__ __forceinline__ uint8_t e8m0_from_amax(float amax) {
  const float raw = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
  return (raw == 0.0f) ? static_cast<uint8_t>(0) : static_cast<uint8_t>(min(exp + round_up, 254u));
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e) {
  return (e == 0u) ? 0.0f : __int_as_float(static_cast<int>(e) << 23);
}

__device__ __forceinline__ size_t swizzle_sf_offset(int64_t row, int grp, int n_groups) {
  const size_t n_groups_pad = static_cast<size_t>((n_groups + 3) & ~3);
  return static_cast<size_t>((grp & 3) + (grp >> 2) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4) +
         static_cast<size_t>(row >> 7) * (128 * n_groups_pad);
}

template <bool kClamp>
__device__ __forceinline__ uint2 quant_vec8_e4m3_impl(const float (&vals)[8], float inv_scale) {
  uint2 qv;
  uint8_t* qb = reinterpret_cast<uint8_t*>(&qv);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float a = vals[2 * i] * inv_scale;
    float b = vals[2 * i + 1] * inv_scale;
    if constexpr (kClamp) {
      a = fminf(fmaxf(a, -448.0f), 448.0f);
      b = fminf(fmaxf(b, -448.0f), 448.0f);
    }
    const __nv_fp8x2_storage_t two = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    qb[2 * i] = static_cast<uint8_t>(two & 0xFFu);
    qb[2 * i + 1] = static_cast<uint8_t>(two >> 8);
  }
  return qv;
}

template <bool kSwizzle>
__device__ __forceinline__ void store_mxfp8_vec8(
    const float (&vals)[8], float lmax, uint8_t* out_q, uint8_t* out_s,
    int64_t row, int out_col, int out_cols, int n_groups, int lane_id) {
  const uint8_t e8m0 = e8m0_from_amax(quad_max(lmax));
  const float inv_s = (e8m0 == 0u) ? 0.0f : __int_as_float((254 - static_cast<int>(e8m0)) << 23);
  *reinterpret_cast<uint2*>(out_q + row * out_cols + out_col) = quant_vec8_e4m3_impl<true>(vals, inv_s);
  if ((lane_id & 3) == 0) {
    const int grp = out_col >> 5;
    if constexpr (kSwizzle) out_s[swizzle_sf_offset(row, grp, n_groups)] = e8m0;
    else out_s[row * n_groups + grp] = e8m0;
  }
}

__device__ __forceinline__ void store_w3_vec8(
    const float (&vals)[8], float lmax, uint8_t* out_q, float* out_s,
    int64_t row, int col, int cols, int n_groups, int lane_id) {
  const float sc = fmaxf(quad_max(lmax) * (1.0f / 448.0f), 1e-12f);
  *reinterpret_cast<uint2*>(out_q + row * cols + col) = quant_vec8_e4m3_impl<false>(vals, 1.0f / sc);
  if ((lane_id & 3) == 0) out_s[row * n_groups + (col >> 5)] = sc;
}

template <bool kQuant, bool kSwizzle>
__device__ __forceinline__ void norm_and_store_vec8(
    const __nv_bfloat16* sb, const __nv_bfloat16* wb, float rstd,
    __nv_bfloat16* out_bf16, int64_t ob_s0, uint8_t* out_q, uint8_t* out_s,
    int64_t row, int out_col, int out_cols, int n_groups, int tid) {
  if constexpr (kQuant) {
    float vals[8], lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float yf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(sb[i]) * rstd * __bfloat162float(wb[i])));
      vals[i] = yf;
      lmax = fmaxf(lmax, fabsf(yf));
    }
    store_mxfp8_vec8<kSwizzle>(vals, lmax, out_q, out_s, row, out_col, out_cols, n_groups, tid);
  } else {
    uint4 outv;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&outv);
#pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(__bfloat162float(sb[i]) * rstd * __bfloat162float(wb[i]));
    *reinterpret_cast<uint4*>(out_bf16 + row * ob_s0 + out_col) = outv;
  }
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2(uint16_t raw2) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
  const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const uint32_t*>(&bf);
}

__device__ __forceinline__ float e4m3_to_float(uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3)));
}

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t r) { return __funnelshift_r(x, x, r); }

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ constexpr uint32_t rot(int s) { return 16u * (s >> 2) + (s & 3); }

template <int P = 3>
__device__ __forceinline__ uint32_t expand_at(int s, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t lo, uint32_t hi) {
  const uint32_t r = rot(s);
  uint32_t q = (rotr(p0, r) & 0x1111u) | (rotr(p1, r) & 0x2222u);
  if constexpr (P == 3) q |= rotr(p2, r) & 0x4444u;
  return prmt(lo, hi, q);
}

__device__ __forceinline__ void cp_async16_addr(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n = valid ? 16 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(n));
#endif
}

__device__ __forceinline__ void cp_async16_stream(uint32_t dst, const void* src) {
  asm volatile("{\n .reg .b64 p;\n createpolicy.fractional.L2::evict_first.b64 p, 1.0;\n"
               " cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, p;\n}\n" :: "r"(dst), "l"(src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldsm_x4_addr(uint32_t (&r)[4], uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* smem) {
  ldsm_x4_addr(r, static_cast<uint32_t>(__cvta_generic_to_shared(smem)));
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}
__device__ __forceinline__ float lds32f(uint32_t addr) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f));
}

// =============================================================================
// 1. Indexed KxK LM-Head Logits (BF16: kMxfp8=false, MXFP8: kMxfp8=true)
// =============================================================================

template <bool kMxfp8>
__global__ void __launch_bounds__(256) indexed_step1_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_s0,
    const int64_t* __restrict__ cand, int64_t c_s0,
    const void* __restrict__ weight, int64_t w_s0,
    const uint8_t* __restrict__ w_scale, int64_t ws_s0,
    float* __restrict__ out, int64_t o_s0, int K_cand, int D) {
  extern __shared__ float x_smem[];
  const int b = static_cast<int>(blockIdx.y), c_base = static_cast<int>(blockIdx.x) * 8;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(b) * x_s0;
  for (int c = tid * 8; c < D; c += 256 * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + c);
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
    for (int i = 0; i < 8; ++i) x_smem[c + i] = __bfloat162float(xb[i]);
  }
  __syncthreads();

  const int j = c_base + warp;
  if (j >= K_cand) return;
  const int64_t gid = cand[static_cast<int64_t>(b) * c_s0 + j];
  float acc = 0.0f;

  if constexpr (kMxfp8) {
    const uint8_t* w_row = static_cast<const uint8_t*>(weight) + gid * w_s0;
    const uint8_t* s_row = w_scale + gid * ws_s0;
    const int n_groups = D >> 5;
    for (int g0 = 0; g0 < n_groups; g0 += 4) {
      const int g_idx = g0 + (lane >> 3);
      if (g_idx < n_groups) {
        const int col = g_idx * 32 + (lane & 7) * 4;
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(w_row + col);
        const float sc = e8m0_to_f32(s_row[g_idx]);
        const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
        const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        const float4 xv = *reinterpret_cast<const float4*>(x_smem + col);
        acc = fmaf(f0.x * sc, xv.x, fmaf(f0.y * sc, xv.y, fmaf(f1.x * sc, xv.z, fmaf(f1.y * sc, xv.w, acc))));
      }
    }
  } else {
    const __nv_bfloat16* w_row = static_cast<const __nv_bfloat16*>(weight) + gid * w_s0;
    for (int col = lane * 8; col < D; col += 32 * 8) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w_row + col);
      const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
      const float4 x0 = *reinterpret_cast<const float4*>(x_smem + col);
      const float4 x1 = *reinterpret_cast<const float4*>(x_smem + col + 4);
      acc = fmaf(__bfloat162float(wb[0]), x0.x, fmaf(__bfloat162float(wb[1]), x0.y,
            fmaf(__bfloat162float(wb[2]), x0.z, fmaf(__bfloat162float(wb[3]), x0.w, acc))));
      acc = fmaf(__bfloat162float(wb[4]), x1.x, fmaf(__bfloat162float(wb[5]), x1.y,
            fmaf(__bfloat162float(wb[6]), x1.z, fmaf(__bfloat162float(wb[7]), x1.w, acc))));
    }
  }
  acc = warp_sum(acc);
  if (lane == 0) out[static_cast<int64_t>(b) * o_s0 + j] = acc;
}

template <bool kMxfp8>
__global__ void __launch_bounds__(128) indexed_batched_tc_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_sg, int64_t x_sm,
    const int64_t* __restrict__ cand, int64_t c_sg,
    const void* __restrict__ weight, int64_t w_s0,
    const uint8_t* __restrict__ w_scale, int64_t ws_s0,
    float* __restrict__ out, int64_t o_ss, int64_t o_sg, int64_t o_sm,
    int M, int N, int D, int splits) {
  constexpr int BM = 16, BN = 16, BK = 64, A_STRIDE = BK + 8, B_STRIDE = kMxfp8 ? BK : (BK + 8);
  __shared__ __align__(16) __nv_bfloat16 smem_a[2][BM * A_STRIDE];
  __shared__ __align__(16) uint8_t smem_b_raw[2][BN * B_STRIDE * (kMxfp8 ? 1 : 2)];
  __shared__ uint8_t smem_ws[2][BN * 2];
  __shared__ int64_t smem_gid[BN];
  __shared__ float smem_red[2][BM * 8];

  const int n_base = static_cast<int>(blockIdx.x) * BN, m_base = static_cast<int>(blockIdx.y) * BM;
  const int gz = static_cast<int>(blockIdx.z), g = gz / splits, sp = gz % splits;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int n_warp = warp & 1, k_warp = warp >> 1, group_id = lane >> 2, tid_in_grp = lane & 3;

  if (tid < BN) smem_gid[tid] = (n_base + tid < N) ? cand[static_cast<int64_t>(g) * c_sg + n_base + tid] : -1;
  __syncthreads();

  const int total_tiles = D / BK, tiles_per_split = (total_tiles + splits - 1) / splits;
  const int t0 = sp * tiles_per_split, n_tiles = max(0, min(total_tiles, t0 + tiles_per_split) - t0);
  if (n_tiles == 0) return;

  const __nv_bfloat16* x_grp = x + static_cast<int64_t>(g) * x_sg;
  auto load_stage = [&](int stage, int k_tile) {
    const int k_col = k_tile * BK;
    const int r = tid >> 3, c = (tid & 7) * 8;
    const bool ok_a = (m_base + r) < M;
    cp_async16(&smem_a[stage][r * A_STRIDE + c], ok_a ? (x_grp + static_cast<int64_t>(m_base + r) * x_sm + k_col + c) : x_grp, ok_a);
    if constexpr (!kMxfp8) {
      const int64_t gid = smem_gid[r];
      const bool ok_b = gid >= 0;
      const auto* wp = static_cast<const __nv_bfloat16*>(weight);
      cp_async16(reinterpret_cast<__nv_bfloat16*>(smem_b_raw[stage]) + r * B_STRIDE + c, ok_b ? (wp + gid * w_s0 + k_col + c) : wp, ok_b);
    } else {
      if (tid < 64) {
        const int rb = tid >> 2, cb = (tid & 3) * 16;
        const int64_t gid = smem_gid[rb];
        const bool ok_b = gid >= 0;
        const auto* wp = static_cast<const uint8_t*>(weight);
        cp_async16(smem_b_raw[stage] + rb * B_STRIDE + cb, ok_b ? (wp + gid * w_s0 + k_col + cb) : wp, ok_b);
      } else if (tid < 96) {
        const int s_idx = tid - 64;
        const int64_t gid = smem_gid[s_idx >> 1];
        smem_ws[stage][s_idx] = (gid >= 0) ? w_scale[gid * ws_s0 + (k_col >> 5) + (s_idx & 1)] : 0u;
      }
    }
    cp_commit();
  };

  load_stage(0, t0);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int it = 0; it < n_tiles; ++it) {
    const int stage = it & 1;
    if (it + 1 < n_tiles) { load_stage(stage ^ 1, t0 + it + 1); cp_wait<1>(); }
    else { cp_wait<0>(); }
    __syncthreads();

    const int k_base = k_warp * 32;
    if constexpr (!kMxfp8) {
      const auto* b_tile = reinterpret_cast<const __nv_bfloat16*>(smem_b_raw[stage]);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int ko = k_base + ks * 16;
        uint32_t a[4];
        ldsm_x4(a, &smem_a[stage][(lane & 15) * A_STRIDE + ko + ((lane >> 4) * 8)]);
        const __nv_bfloat16* brow = b_tile + (n_warp * 8 + group_id) * B_STRIDE + ko;
        mma_bf16_m16n8k16(acc, a, *reinterpret_cast<const uint32_t*>(brow + tid_in_grp * 2),
                          *reinterpret_cast<const uint32_t*>(brow + 8 + tid_in_grp * 2));
      }
    } else {
      const uint8_t* b_tile = smem_b_raw[stage];
      float tmp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int ko = k_base + ks * 16;
        uint32_t a[4];
        ldsm_x4(a, &smem_a[stage][(lane & 15) * A_STRIDE + ko + ((lane >> 4) * 8)]);
        const uint8_t* brow = b_tile + (n_warp * 8 + group_id) * B_STRIDE + ko;
        mma_bf16_m16n8k16(tmp, a, fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t*>(brow + tid_in_grp * 2)),
                          fp8x2_to_bf16x2(*reinterpret_cast<const uint16_t*>(brow + 8 + tid_in_grp * 2)));
      }
      const int col0 = n_warp * 8 + tid_in_grp * 2;
      const float sc0 = e8m0_to_f32(smem_ws[stage][col0 * 2 + k_warp]);
      const float sc1 = e8m0_to_f32(smem_ws[stage][(col0 + 1) * 2 + k_warp]);
      acc[0] = fmaf(tmp[0], sc0, acc[0]); acc[1] = fmaf(tmp[1], sc1, acc[1]);
      acc[2] = fmaf(tmp[2], sc0, acc[2]); acc[3] = fmaf(tmp[3], sc1, acc[3]);
    }
    __syncthreads();
  }

  const int c0 = tid_in_grp * 2, c1 = c0 + 1;
  if (k_warp == 1) {
    smem_red[n_warp][group_id * 8 + c0] = acc[0]; smem_red[n_warp][group_id * 8 + c1] = acc[1];
    smem_red[n_warp][(group_id + 8) * 8 + c0] = acc[2]; smem_red[n_warp][(group_id + 8) * 8 + c1] = acc[3];
  }
  __syncthreads();
  if (k_warp == 0) {
    acc[0] += smem_red[n_warp][group_id * 8 + c0]; acc[1] += smem_red[n_warp][group_id * 8 + c1];
    acc[2] += smem_red[n_warp][(group_id + 8) * 8 + c0]; acc[3] += smem_red[n_warp][(group_id + 8) * 8 + c1];
    float* out_base = out + static_cast<int64_t>(sp) * o_ss + static_cast<int64_t>(g) * o_sg;
    const int r0 = m_base + group_id, r1 = r0 + 8, gc0 = n_base + n_warp * 8 + c0, gc1 = gc0 + 1;
    if (r0 < M) { if (gc0 < N) out_base[static_cast<int64_t>(r0) * o_sm + gc0] = acc[0]; if (gc1 < N) out_base[static_cast<int64_t>(r0) * o_sm + gc1] = acc[1]; }
    if (r1 < M) { if (gc0 < N) out_base[static_cast<int64_t>(r1) * o_sm + gc0] = acc[2]; if (gc1 < N) out_base[static_cast<int64_t>(r1) * o_sm + gc1] = acc[3]; }
  }
}

__global__ void reduce_splits_f32_kernel(const float* __restrict__ partial, float* __restrict__ out, int64_t elems, int splits) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= elems) return;
  float s = 0.0f;
  for (int sp = 0; sp < splits; ++sp) s += partial[static_cast<int64_t>(sp) * elems + idx];
  out[idx] = s;
}

// =============================================================================
// 2. Fused RMSNorm, Gather, Fusion Prep, FinalNorm+HC, and W3 Pack Kernels
// =============================================================================

template <int THREADS, bool kHasAdd, bool kQuant, bool kSwizzle>
__global__ void __launch_bounds__(THREADS) residual_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_s0,
    __nv_bfloat16* __restrict__ residual, int64_t r_s0,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_bf16, int64_t ob_s0,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s,
    int64_t M, int D, float eps) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float s_sum[WARPS];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), n_groups = D >> 5;
  if (row >= M) {
    if constexpr (kQuant && kSwizzle)
      for (int col = tid * 8; col < D; col += THREADS * 8)
        if ((tid & 3) == 0) out_s[swizzle_sf_offset(row, col >> 5, n_groups)] = 0;
    if constexpr (kQuant) pdl_launch_dependents();
    return;
  }

  const bool single_pass = (D == THREADS * 8);
  uint4 cached_v;
  float ss = 0.0f;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    uint4 rv;
    if constexpr (kHasAdd) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + row * x_s0 + col);
      const uint4 ov = *reinterpret_cast<const uint4*>(residual + row * r_s0 + col);
      const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
      const auto* ob = reinterpret_cast<const __nv_bfloat16*>(&ov);
      auto* rb = reinterpret_cast<__nv_bfloat16*>(&rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const __nv_bfloat16 vb = __float2bfloat16_rn(__bfloat162float(ob[i]) + __bfloat162float(xb[i]));
        rb[i] = vb;
        const float vf = __bfloat162float(vb);
        ss = fmaf(vf, vf, ss);
      }
      *reinterpret_cast<uint4*>(residual + row * r_s0 + col) = rv;
    } else {
      rv = *reinterpret_cast<const uint4*>(residual + row * r_s0 + col);
      const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float vf = __bfloat162float(rb[i]); ss = fmaf(vf, vf, ss); }
    }
    if (single_pass) cached_v = rv;
  }
  const float rstd = block_rstd<WARPS>(ss, D, eps, s_sum, tid >> 5, tid & 31);
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 rv = single_pass ? cached_v : *reinterpret_cast<const uint4*>(residual + row * r_s0 + col);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + col));
    norm_and_store_vec8<kQuant, kSwizzle>(
        reinterpret_cast<const __nv_bfloat16*>(&rv), reinterpret_cast<const __nv_bfloat16*>(&wv),
        rstd, out_bf16, ob_s0, out_q, out_s, row, col, D, n_groups, tid);
  }
  if constexpr (kQuant) pdl_launch_dependents();
}

template <int THREADS, bool kHasAdd>
__global__ void __launch_bounds__(THREADS) residual_add_rmsnorm_w3_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_s0,
    __nv_bfloat16* __restrict__ residual, int64_t r_s0,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_q, float* __restrict__ out_s,
    int64_t M, int D, float eps) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float s_sum[WARPS];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x), n_groups = D >> 5;
  const bool single_pass = (D == THREADS * 8);
  uint4 cached_v;
  float ss = 0.0f;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    uint4 rv;
    if constexpr (kHasAdd) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + row * x_s0 + col);
      const uint4 ov = *reinterpret_cast<const uint4*>(residual + row * r_s0 + col);
      const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
      const auto* ob = reinterpret_cast<const __nv_bfloat16*>(&ov);
      auto* rb = reinterpret_cast<__nv_bfloat16*>(&rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const __nv_bfloat16 vb = __float2bfloat16_rn(__bfloat162float(ob[i]) + __bfloat162float(xb[i]));
        rb[i] = vb;
        const float vf = __bfloat162float(vb);
        ss = fmaf(vf, vf, ss);
      }
      *reinterpret_cast<uint4*>(residual + row * r_s0 + col) = rv;
    } else {
      rv = *reinterpret_cast<const uint4*>(residual + row * r_s0 + col);
      const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float vf = __bfloat162float(rb[i]); ss = fmaf(vf, vf, ss); }
    }
    if (single_pass) cached_v = rv;
  }
  const float rstd = block_rstd<WARPS>(ss, D, eps, s_sum, tid >> 5, tid & 31);
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 rv = single_pass ? cached_v : *reinterpret_cast<const uint4*>(residual + row * r_s0 + col);
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + col));
    const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
    const auto* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    float vals[8], lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float yf = __bfloat162float(__float2bfloat16_rn(__bfloat162float(rb[i]) * rstd * __bfloat162float(wb[i])));
      vals[i] = yf;
      lmax = fmaxf(lmax, fabsf(yf));
    }
    store_w3_vec8(vals, lmax, out_q, out_s, row, col, D, n_groups, tid);
  }
  pdl_launch_dependents();
}

template <int THREADS, bool kQuant, bool kSwizzle>
__global__ void __launch_bounds__(THREADS) embed_rmsnorm_kernel(
    const int64_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ embed, int64_t emb_s0,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out_bf16, int64_t ob_s0,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s,
    int64_t M, int D, float eps) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float s_sum[WARPS];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), n_groups = D >> 5;
  if (row >= M) {
    if constexpr (kQuant && kSwizzle)
      for (int col = tid * 8; col < D; col += THREADS * 8)
        if ((tid & 3) == 0) out_s[swizzle_sf_offset(row, col >> 5, n_groups)] = 0;
    if constexpr (kQuant) pdl_launch_dependents();
    return;
  }
  const int64_t raw_tok = ids[row];
  const int64_t tok = (raw_tok > 0) ? raw_tok : int64_t(0);
  const __nv_bfloat16* src = embed + tok * emb_s0;
  const bool single_pass = (D == THREADS * 8);
  uint4 cached_v;
  float ss = 0.0f;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(src + col));
    if (single_pass) cached_v = sv;
    const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float vf = __bfloat162float(sb[i]); ss = fmaf(vf, vf, ss); }
  }
  const float rstd = block_rstd<WARPS>(ss, D, eps, s_sum, tid >> 5, tid & 31);
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 sv = single_pass ? cached_v : __ldg(reinterpret_cast<const uint4*>(src + col));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight + col));
    norm_and_store_vec8<kQuant, kSwizzle>(
        reinterpret_cast<const __nv_bfloat16*>(&sv), reinterpret_cast<const __nv_bfloat16*>(&wv),
        rstd, out_bf16, ob_s0, out_q, out_s, row, col, D, n_groups, tid);
  }
  if constexpr (kQuant) pdl_launch_dependents();
}

template <int THREADS, bool kQuant, bool kSwizzle>
__global__ void __launch_bounds__(THREADS) prep_fusion_in_kernel(
    const int64_t* __restrict__ anchor_tokens, const int32_t* __restrict__ req_slots,
    const __nv_bfloat16* __restrict__ embed, int64_t emb_s0,
    const __nv_bfloat16* __restrict__ last_hidden, int64_t lh_s0,
    const __nv_bfloat16* __restrict__ enorm, const __nv_bfloat16* __restrict__ hnorm,
    __nv_bfloat16* __restrict__ out_anchor_embed,
    __nv_bfloat16* __restrict__ out_bf16, int64_t ob_s0,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s,
    int64_t M, int D, float eps) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float s_sum[WARPS];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int half = static_cast<int>(blockIdx.y), tid = static_cast<int>(threadIdx.x);
  const int D2 = 2 * D, n_groups = D2 >> 5, col_off = half * D;
  if (row >= M) {
    if constexpr (kQuant && kSwizzle)
      for (int col = tid * 8; col < D; col += THREADS * 8)
        if ((tid & 3) == 0) out_s[swizzle_sf_offset(row, (col_off + col) >> 5, n_groups)] = 0;
    if constexpr (kQuant) pdl_launch_dependents();
    return;
  }
  const int64_t raw_at = (half == 0) ? anchor_tokens[row] : int64_t(0);
  const __nv_bfloat16* src = (half == 0)
      ? (embed + ((raw_at > 0) ? raw_at : int64_t(0)) * emb_s0)
      : (last_hidden + static_cast<int64_t>(req_slots[row]) * lh_s0);
  const __nv_bfloat16* w_ptr = (half == 0) ? enorm : hnorm;
  const bool single_pass = (D == THREADS * 8);
  uint4 cached_v;
  float ss = 0.0f;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(src + col));
    if (half == 0) *reinterpret_cast<uint4*>(out_anchor_embed + row * D + col) = sv;
    if (single_pass) cached_v = sv;
    const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float vf = __bfloat162float(sb[i]); ss = fmaf(vf, vf, ss); }
  }
  const float rstd = block_rstd<WARPS>(ss, D, eps, s_sum, tid >> 5, tid & 31);
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 sv = single_pass ? cached_v : __ldg(reinterpret_cast<const uint4*>(src + col));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_ptr + col));
    norm_and_store_vec8<kQuant, kSwizzle>(
        reinterpret_cast<const __nv_bfloat16*>(&sv), reinterpret_cast<const __nv_bfloat16*>(&wv),
        rstd, out_bf16, ob_s0, out_q, out_s, row, col_off + col, D2, n_groups, tid);
  }
  if constexpr (kQuant) pdl_launch_dependents();
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) build_fused_blocks_kernel(
    const __nv_bfloat16* __restrict__ anchor_embed, int64_t ae_s0,
    const __nv_bfloat16* __restrict__ fused, int64_t fu_s0,
    const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ mask_embed,
    __nv_bfloat16* __restrict__ out_blocks, int64_t total_rows, int Q, int D) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= total_rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t b = row / Q, q = row % Q;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    if (q == 0) {
      const uint4 av = *reinterpret_cast<const uint4*>(anchor_embed + b * ae_s0 + col);
      const uint4 fv = *reinterpret_cast<const uint4*>(fused + b * fu_s0 + col);
      const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate + col));
      const auto* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
      const auto* fb = reinterpret_cast<const __nv_bfloat16*>(&fv);
      const auto* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
      uint4 ov;
      auto* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float prod = __bfloat162float(__float2bfloat16_rn(__bfloat162float(gb[i]) * __bfloat162float(fb[i])));
        ob[i] = __float2bfloat16_rn(__bfloat162float(ab[i]) + prod);
      }
      *reinterpret_cast<uint4*>(out_blocks + row * D + col) = ov;
    } else {
      *reinterpret_cast<uint4*>(out_blocks + row * D + col) = __ldg(reinterpret_cast<const uint4*>(mask_embed + col));
    }
  }
}

template <int THREADS, bool kQuant, bool kSwizzle>
__global__ void __launch_bounds__(THREADS) final_norm_and_hc_quant_kernel(
    const __nv_bfloat16* __restrict__ x, int64_t x_s0,
    const __nv_bfloat16* __restrict__ residual, int64_t r_s0,
    const __nv_bfloat16* __restrict__ final_w, const __nv_bfloat16* __restrict__ hc_w,
    __nv_bfloat16* __restrict__ out_h_steps, __nv_bfloat16* __restrict__ out_hc_bf16,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s,
    int64_t M_steps, int Q, int slot_offset, int num_steps, int D, float eps_final, float eps_hc) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float s_sum[WARPS];
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), n_groups = D >> 5;
  if (row >= M_steps) {
    if constexpr (kQuant && kSwizzle)
      for (int col = tid * 8; col < D; col += THREADS * 8)
        if ((tid & 3) == 0) out_s[swizzle_sf_offset(row, col >> 5, n_groups)] = 0;
    if constexpr (kQuant) pdl_launch_dependents();
    return;
  }
  const int64_t src_row = (row / num_steps) * Q + (slot_offset + (row % num_steps));
  const bool single_pass = (D == THREADS * 8);
  uint4 sum_cached, h_cached;
  float ss1 = 0.0f;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x + src_row * x_s0 + col);
    const uint4 rv = *reinterpret_cast<const uint4*>(residual + src_row * r_s0 + col);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
    uint4 sv;
    auto* sb = reinterpret_cast<__nv_bfloat16*>(&sv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      sb[i] = __float2bfloat16_rn(__bfloat162float(rb[i]) + __bfloat162float(xb[i]));
      const float vf = __bfloat162float(sb[i]);
      ss1 = fmaf(vf, vf, ss1);
    }
    if (single_pass) sum_cached = sv;
  }
  const float rstd1 = block_rstd<WARPS>(ss1, D, eps_final, s_sum, tid >> 5, tid & 31);

  float ss2 = 0.0f;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    uint4 sv;
    if (single_pass) {
      sv = sum_cached;
    } else {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + src_row * x_s0 + col);
      const uint4 rv = *reinterpret_cast<const uint4*>(residual + src_row * r_s0 + col);
      const auto* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
      const auto* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
      auto* sb = reinterpret_cast<__nv_bfloat16*>(&sv);
#pragma unroll
      for (int i = 0; i < 8; ++i) sb[i] = __float2bfloat16_rn(__bfloat162float(rb[i]) + __bfloat162float(xb[i]));
    }
    const uint4 fwv = __ldg(reinterpret_cast<const uint4*>(final_w + col));
    const auto* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
    const auto* fwb = reinterpret_cast<const __nv_bfloat16*>(&fwv);
    uint4 hv;
    auto* hb = reinterpret_cast<__nv_bfloat16*>(&hv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      hb[i] = __float2bfloat16_rn(__bfloat162float(sb[i]) * rstd1 * __bfloat162float(fwb[i]));
      const float hf = __bfloat162float(hb[i]);
      ss2 = fmaf(hf, hf, ss2);
    }
    *reinterpret_cast<uint4*>(out_h_steps + row * D + col) = hv;
    if (single_pass) h_cached = hv;
  }
  const float rstd2 = block_rstd<WARPS>(ss2, D, eps_hc, s_sum, tid >> 5, tid & 31);

  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 hv = single_pass ? h_cached : *reinterpret_cast<const uint4*>(out_h_steps + row * D + col);
    const uint4 hwv = __ldg(reinterpret_cast<const uint4*>(hc_w + col));
    norm_and_store_vec8<kQuant, kSwizzle>(
        reinterpret_cast<const __nv_bfloat16*>(&hv), reinterpret_cast<const __nv_bfloat16*>(&hwv),
        rstd2, out_hc_bf16, D, out_q, out_s, row, col, D, n_groups, tid);
  }
  if constexpr (kQuant) pdl_launch_dependents();
}

template <int THREADS, bool kWriteC0>
__global__ void __launch_bounds__(THREADS) pack_hc0_and_quant_w3_kernel(
    const __nv_bfloat16* __restrict__ delta0, int64_t d0_s0,
    const __nv_bfloat16* __restrict__ h_steps, int64_t hs_s0,
    __nv_bfloat16* __restrict__ out_c0, uint8_t* __restrict__ out_q, float* __restrict__ out_s,
    int64_t M_rows, int num_steps, int D) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= M_rows) return;
  const int tid = static_cast<int>(threadIdx.x), n_groups = D >> 5;
  const int64_t b = row / num_steps, s = row % num_steps;
  for (int col = tid * 8; col < D; col += THREADS * 8) {
    const uint4 hv = *reinterpret_cast<const uint4*>(h_steps + row * hs_s0 + col);
    const auto* hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
    float vals[8], lmax = 0.0f;
    if (s == 0) {
      const uint4 dv = *reinterpret_cast<const uint4*>(delta0 + b * d0_s0 + col);
      const auto* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
      uint4 c0v;
      auto* c0b = reinterpret_cast<__nv_bfloat16*>(&c0v);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c0b[i] = __float2bfloat16_rn(__bfloat162float(hb[i]) + __bfloat162float(db[i]));
        vals[i] = __bfloat162float(c0b[i]);
        lmax = fmaxf(lmax, fabsf(vals[i]));
      }
      if constexpr (kWriteC0) *reinterpret_cast<uint4*>(out_c0 + b * D + col) = c0v;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) { vals[i] = __bfloat162float(hb[i]); lmax = fmaxf(lmax, fabsf(vals[i])); }
    }
    store_w3_vec8(vals, lmax, out_q, out_s, row, col, D, n_groups, tid);
  }
  pdl_launch_dependents();
}

// =============================================================================
// 3. Fused SwiGLU & Split Hidden-Correction Broadcast Ops
// =============================================================================

template <bool kW3, bool kSwizzle>
__global__ void __launch_bounds__(256) silu_and_mul_quant_kernel(
    const __nv_bfloat16* __restrict__ gate_up, int64_t gu_s0,
    uint8_t* __restrict__ out_q, void* __restrict__ out_s, int64_t M, int inter) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int col = (static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x)) * 8;
  if (col >= inter) return;
  const int n_groups = inter >> 5;
  if (row >= M) {
    if constexpr (!kW3 && kSwizzle)
      if ((threadIdx.x & 3) == 0) static_cast<uint8_t*>(out_s)[swizzle_sf_offset(row, col >> 5, n_groups)] = 0;
    pdl_launch_dependents();
    return;
  }
  const __nv_bfloat16* base = gate_up + row * gu_s0;
  const uint4 gv = *reinterpret_cast<const uint4*>(base + col);
  const uint4 uv = *reinterpret_cast<const uint4*>(base + inter + col);
  const auto* gb = reinterpret_cast<const __nv_bfloat16*>(&gv);
  const auto* ub = reinterpret_cast<const __nv_bfloat16*>(&uv);
  float vals[8], lmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float g = __bfloat162float(gb[i]), u = __bfloat162float(ub[i]);
    const float sb = __bfloat162float(__float2bfloat16_rn((g / (1.0f + __expf(-g))) * u));
    vals[i] = sb;
    lmax = fmaxf(lmax, fabsf(sb));
  }
  if constexpr (kW3) {
    store_w3_vec8(vals, lmax, out_q, static_cast<float*>(out_s), row, col, inter, n_groups, threadIdx.x);
  } else {
    store_mxfp8_vec8<kSwizzle>(vals, lmax, out_q, static_cast<uint8_t*>(out_s), row, col, inter, n_groups, threadIdx.x);
  }
  pdl_launch_dependents();
}

template <int THREADS, bool kQuant, bool kSwizzle>
__global__ void __launch_bounds__(THREADS) hc_add_silu_mul_kernel(
    const __nv_bfloat16* __restrict__ e_proj, int64_t e_s0,
    const __nv_bfloat16* __restrict__ h_proj, int64_t h_sb, int64_t h_ss,
    __nv_bfloat16* __restrict__ out_bf16, int64_t ob_s0,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_s,
    int64_t M_total, int R_per_b, int K_group, int inter, bool step0_single) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int col = (static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x)) * 8;
  if (col >= inter) return;
  const int n_groups = inter >> 5;
  if (row >= M_total) {
    if constexpr (kQuant && kSwizzle)
      if ((threadIdx.x & 3) == 0) out_s[swizzle_sf_offset(row, col >> 5, n_groups)] = 0;
    if constexpr (kQuant) pdl_launch_dependents();
    return;
  }
  const int b = static_cast<int>(row / R_per_b), r = static_cast<int>(row % R_per_b);
  const int s_idx = step0_single ? ((r == 0) ? 0 : (1 + (r - 1) / K_group)) : (r / K_group);
  const __nv_bfloat16* ep = e_proj + row * e_s0;
  const __nv_bfloat16* hp = h_proj + static_cast<int64_t>(b) * h_sb + static_cast<int64_t>(s_idx) * h_ss;
  const uint4 eg = *reinterpret_cast<const uint4*>(ep + col), eu = *reinterpret_cast<const uint4*>(ep + inter + col);
  const uint4 hg = __ldg(reinterpret_cast<const uint4*>(hp + col)), hu = __ldg(reinterpret_cast<const uint4*>(hp + inter + col));
  const auto* egb = reinterpret_cast<const __nv_bfloat16*>(&eg), *eub = reinterpret_cast<const __nv_bfloat16*>(&eu);
  const auto* hgb = reinterpret_cast<const __nv_bfloat16*>(&hg), *hub = reinterpret_cast<const __nv_bfloat16*>(&hu);

  if constexpr (kQuant) {
    float vals[8], lmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g = __bfloat162float(egb[i]) + __bfloat162float(hgb[i]);
      const float u = __bfloat162float(eub[i]) + __bfloat162float(hub[i]);
      const float sb = __bfloat162float(__float2bfloat16_rn((g / (1.0f + __expf(-g))) * u));
      vals[i] = sb;
      lmax = fmaxf(lmax, fabsf(sb));
    }
    store_mxfp8_vec8<kSwizzle>(vals, lmax, out_q, out_s, row, col, inter, n_groups, threadIdx.x);
    pdl_launch_dependents();
  } else {
    uint4 outv;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&outv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g = __bfloat162float(egb[i]) + __bfloat162float(hgb[i]);
      const float u = __bfloat162float(eub[i]) + __bfloat162float(hub[i]);
      ob[i] = __float2bfloat16_rn((g / (1.0f + __expf(-g))) * u);
    }
    *reinterpret_cast<uint4*>(out_bf16 + row * ob_s0 + col) = outv;
  }
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) hc_add_residual_kernel(
    __nv_bfloat16* __restrict__ delta, int64_t d_s0,
    const __nv_bfloat16* __restrict__ h_base, int64_t h_sb, int64_t h_ss,
    int64_t M_total, int R_per_b, int K_group, int D, bool step0_single) {
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int col = (static_cast<int>(blockIdx.x) * THREADS + static_cast<int>(threadIdx.x)) * 8;
  if (row >= M_total || col >= D) return;
  const int b = static_cast<int>(row / R_per_b), r = static_cast<int>(row % R_per_b);
  const int s_idx = step0_single ? ((r == 0) ? 0 : (1 + (r - 1) / K_group)) : (r / K_group);
  const uint4 dv = *reinterpret_cast<const uint4*>(delta + row * d_s0 + col);
  const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h_base + static_cast<int64_t>(b) * h_sb + static_cast<int64_t>(s_idx) * h_ss + col));
  const auto* db = reinterpret_cast<const __nv_bfloat16*>(&dv), *hb = reinterpret_cast<const __nv_bfloat16*>(&hv);
  uint4 outv;
  auto* ob = reinterpret_cast<__nv_bfloat16*>(&outv);
#pragma unroll
  for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(__bfloat162float(db[i]) + __bfloat162float(hb[i]));
  *reinterpret_cast<uint4*>(delta + row * d_s0 + col) = outv;
}

// =============================================================================
// 4. Sparse KV Top-K Reuse Table Assembly & Single-Kernel KxK Chain Walk
// =============================================================================

__global__ void __launch_bounds__(256) build_dfly_reuse_topk_kernel(
    int32_t* __restrict__ out, int64_t out_s0, int64_t out_s1,
    const int32_t* __restrict__ target_topk, int64_t tk_s0, int64_t tk_s1,
    const int32_t* __restrict__ req_slots, const int32_t* __restrict__ query_pages, int64_t qp_s0,
    const bool* __restrict__ active, int target_topk_w, int query_width, int out_w, int hist_chunks) {
  __shared__ int32_t s_qpages[32];
  const int chunk_idx = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y), layer = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const bool act = active[b];
  const int32_t* hist_row = target_topk + static_cast<int64_t>(layer) * tk_s0 + static_cast<int64_t>(req_slots[b]) * tk_s1;
  const int32_t* q_row = query_pages + static_cast<int64_t>(b) * qp_s0;
  int32_t* out_base = out + static_cast<int64_t>(layer) * out_s0 + static_cast<int64_t>(b * query_width) * out_s1;

  if (tid < query_width) { const int32_t qp = act ? q_row[tid] : -1; s_qpages[tid] = (qp >= 0) ? qp : -1; }
  __syncthreads();

  const int cols_per_chunk = ((target_topk_w + hist_chunks - 1) / hist_chunks + 3) & ~3;
  const int c0 = chunk_idx * cols_per_chunk, c1 = min(target_topk_w, c0 + cols_per_chunk);
  const bool vec_ok = ((reinterpret_cast<uintptr_t>(hist_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_base) & 15u) == 0u) &&
                      ((out_s1 & 3) == 0) && ((c0 & 3) == 0) && ((c1 & 3) == 0);
  if (vec_ok) {
    const int64_t out_s1_v = out_s1 >> 2;
    const int4* hist_v = reinterpret_cast<const int4*>(hist_row);
    int4* out_v = reinterpret_cast<int4*>(out_base);
    for (int vi = (c0 >> 2) + tid; vi < (c1 >> 2); vi += 256) {
      int4 v = act ? __ldg(hist_v + vi) : make_int4(-1, -1, -1, -1);
      v.x = (v.x >= 0) ? v.x : -1; v.y = (v.y >= 0) ? v.y : -1;
      v.z = (v.z >= 0) ? v.z : -1; v.w = (v.w >= 0) ? v.w : -1;
      for (int q = 0; q < query_width; ++q) out_v[static_cast<int64_t>(q) * out_s1_v + vi] = v;
    }
  } else {
    for (int c = c0 + tid; c < c1; c += 256) {
      const int32_t h = act ? __ldg(hist_row + c) : -1;
      const int32_t val = (h >= 0) ? h : -1;
      for (int q = 0; q < query_width; ++q) out_base[static_cast<int64_t>(q) * out_s1 + c] = val;
    }
  }
  if (chunk_idx == hist_chunks - 1) {
    const int tail_w = out_w - target_topk_w, total_tail = query_width * tail_w;
    for (int idx = tid; idx < total_tail; idx += 256) {
      const int q = idx / tail_w, tc = idx % tail_w;
      out_base[static_cast<int64_t>(q) * out_s1 + target_topk_w + tc] = (act && tc <= q) ? s_qpages[tc] : -1;
    }
  }
}

__device__ __forceinline__ int block64_argmax(float v, int idx, float* s_v, int* s_i) {
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, off);
    const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
    if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
  }
  if (lane == 0) { s_v[warp] = v; s_i[warp] = idx; }
  __syncthreads();
  if (tid == 0 && (s_v[1] > s_v[0] || (s_v[1] == s_v[0] && s_i[1] < s_i[0]))) s_i[0] = s_i[1];
  __syncthreads();
  return s_i[0];
}

template <bool kNeedIdx>
__global__ void __launch_bounds__(64) kxk_chain_walk_kernel(
    const int64_t* __restrict__ tok0, const int64_t* __restrict__ cand_next,
    const float* __restrict__ l1, const float* __restrict__ lr,
    int64_t* __restrict__ out_toks, int64_t* __restrict__ out_idx, int N, int K) {
  __shared__ float s_v[2];
  __shared__ int s_i[2];
  const int b = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), n_m1 = N - 1, n_m2 = N - 2;
  if (tid == 0) out_toks[static_cast<int64_t>(b) * N] = tok0[b];

  float best_v = -INFINITY; int best_i = 0x7fffffff;
  const float* l1_row = l1 + static_cast<int64_t>(b) * K;
  for (int k = tid; k < K; k += 64) { const float v = l1_row[k]; if (v > best_v || (v == best_v && k < best_i)) { best_v = v; best_i = k; } }
  int cur = block64_argmax(best_v, best_i, s_v, s_i);
  if (cur >= K) cur = 0;
  const int64_t* cand_b = cand_next + static_cast<int64_t>(b) * n_m1 * K;
  if (tid == 0) out_toks[static_cast<int64_t>(b) * N + 1] = cand_b[cur];

  for (int s = 0; s < n_m2; ++s) {
    if constexpr (kNeedIdx) if (tid == 0) out_idx[static_cast<int64_t>(b) * n_m2 + s] = static_cast<int64_t>(cur);
    const float* lr_row = lr + ((static_cast<int64_t>(b) * n_m2 + s) * K + cur) * K;
    float sv = -INFINITY; int si = 0x7fffffff;
    for (int k = tid; k < K; k += 64) { const float v = lr_row[k]; if (v > sv || (v == sv && k < si)) { sv = v; si = k; } }
    cur = block64_argmax(sv, si, s_v, s_i);
    if (cur >= K) cur = 0;
    if (tid == 0) out_toks[static_cast<int64_t>(b) * N + s + 2] = cand_b[static_cast<int64_t>(s + 1) * K + cur];
  }
}

// =============================================================================
// 5. Fused 3-bit / 2-bit LM-Head GEMM + Exact Online Top-R (1 <= R <= 64)
// =============================================================================

namespace w3_topk {

__device__ __forceinline__ uint16_t bf16_to_ord(uint16_t bits) {
  if ((bits & 0x7FFFu) > 0x7F80u) return 0xFFFFu;
  if (bits == 0x8000u) bits = 0x0000u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ float ord16_to_f32(uint16_t ord) {
  const uint16_t b = (ord & 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u) : static_cast<uint16_t>(~ord);
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ float safe_thresh_f32(uint32_t ord16) {
  if (ord16 <= 0x0080u) return -__int_as_float(0x7F800000);
  if (ord16 == 0x8000u) return ord16_to_f32(0x7FFEu);
  if (ord16 == 0xFF80u) return ord16_to_f32(0xFF7Fu);
  if (ord16 > 0xFF80u) return __int_as_float(0x7F800000);
  return ord16_to_f32(static_cast<uint16_t>(ord16 - 1u));
}

__device__ __forceinline__ uint32_t pack_bf16_local(uint16_t ord16, uint32_t local_col) {
  return (static_cast<uint32_t>(ord16) << 16) | (0xFFFFu - local_col);
}

__device__ __forceinline__ uint64_t pack_ord16_global(uint16_t ord16, uint32_t global_col) {
  return (static_cast<uint64_t>(ord16) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_col);
}

template <int N>
__device__ __forceinline__ void warp_bitonic_desc(const uint32_t* __restrict__ src, uint32_t* warp_buf, int cnt, int lane) {
  for (int i = lane; i < N; i += 32) warp_buf[i] = (i < cnt) ? src[i] : 0u;
  __syncwarp();
  constexpr int kPairs = N / 64;
  for (int k = 2; k <= N; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int p = 0; p < kPairs; ++p) {
        const int pid = p * 32 + lane, lo = pid & (j - 1);
        const int i = ((pid - lo) << 1) | lo, ixj = i | j;
        const bool asc = ((i & k) != 0);
        const uint32_t a = warp_buf[i], b = warp_buf[ixj];
        if (asc ? (a > b) : (a < b)) { warp_buf[i] = b; warp_buf[ixj] = a; }
      }
      __syncwarp();
    }
  }
}

__device__ __noinline__ uint32_t compact_row_warp_u32(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t* warp_buf, int cnt, int R, int lane) {
  if (cnt <= 128) warp_bitonic_desc<128>(src, warp_buf, cnt, lane);
  else warp_bitonic_desc<256>(src, warp_buf, cnt, lane);
  const int keep = min(cnt, R);
  for (int i = lane; i < keep; i += 32) dst[i] = warp_buf[i];
  return (cnt >= R) ? warp_buf[R - 1] : 0u;
}

__device__ __noinline__ void finalize_row_warp_u32(
    const uint32_t* __restrict__ src, uint64_t* __restrict__ pout, uint32_t* warp_buf,
    int cnt, int R, uint32_t col_begin, int lane) {
  if (cnt <= 128) warp_bitonic_desc<128>(src, warp_buf, cnt, lane);
  else warp_bitonic_desc<256>(src, warp_buf, cnt, lane);
  for (int i = lane; i < R; i += 32) {
    const uint32_t pk32 = warp_buf[i];
    pout[i] = (pk32 == 0u) ? 0ull : pack_ord16_global(static_cast<uint16_t>(pk32 >> 16), col_begin + (0xFFFFu - (pk32 & 0xFFFFu)));
  }
}

__device__ __forceinline__ void block_bitonic_sort_256_desc(uint64_t* arr, int tid) {
#pragma unroll
  for (int k = 2; k <= 256; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const bool asc = ((tid & k) != 0);
        const uint64_t a = arr[tid], b = arr[ixj];
        if (asc ? (a > b) : (a < b)) { arr[tid] = b; arr[ixj] = a; }
      }
      __syncthreads();
    }
  }
}

template <int MT, int BM, int kThreads, bool HALF_M = false>
__device__ __forceinline__ void epilogue_filter_and_compact(
    const float (&acc)[MT][4][HALF_M ? 2 : 4], const float* __restrict__ row_scale,
    uint32_t* __restrict__ work_buf, uint32_t* __restrict__ g_thresh,
    uint32_t* s_thresh, float* s_thresh_f, uint32_t* s_cnt, uint32_t* warp_buf,
    int cta_id, int row0, int M, int n_base, uint32_t col_begin, int R,
    bool refresh_global, int tid, int warp, int lane, int g, int t) {
  static_assert(!HALF_M || MT == 1);
  if (refresh_global) {
    for (int m = tid; m < M; m += kThreads) {
      const uint32_t g_ord = *reinterpret_cast<const volatile uint32_t*>(g_thresh + row0 + m);
      const uint32_t g_pk = g_ord << 16;
      if (g_pk > s_thresh[m]) { s_thresh[m] = g_pk; s_thresh_f[m] = safe_thresh_f32(g_ord); }
    }
  }
  __syncthreads();

  const uint32_t local_base = static_cast<uint32_t>(n_base) - col_begin;
  float rs[4][2];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    rs[nt][0] = __ldg(row_scale + n_base + nt * 8 + 2 * t);
    rs[nt][1] = __ldg(row_scale + n_base + nt * 8 + 2 * t + 1);
  }
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int half = 0; half < (HALF_M ? 1 : 2); ++half) {
      const int m = mt * 16 + g + half * 8;
      if (m < M) {
        const float thr_f = s_thresh_f[m];
        const uint32_t thr = s_thresh[m];
        uint32_t* gbuf = work_buf + (static_cast<size_t>(cta_id) * BM + m) * 256;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const float v0 = acc[mt][nt][2 * half] * rs[nt][0];
          const float v1 = acc[mt][nt][2 * half + 1] * rs[nt][1];
          if (!(v0 < thr_f) || !(v1 < thr_f)) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(&b2);
            const uint32_t lcol = local_base + static_cast<uint32_t>(nt * 8 + 2 * t);
            const uint32_t pk0 = pack_bf16_local(bf16_to_ord(static_cast<uint16_t>(raw & 0xFFFFu)), lcol);
            if (pk0 > thr) gbuf[atomicAdd(&s_cnt[m], 1u)] = pk0;
            const uint32_t pk1 = pack_bf16_local(bf16_to_ord(static_cast<uint16_t>(raw >> 16)), lcol + 1u);
            if (pk1 > thr) gbuf[atomicAdd(&s_cnt[m], 1u)] = pk1;
          }
        }
      }
    }
  }
  __syncthreads();
  bool need_compact = false;
  for (int m = tid; m < M; m += kThreads) if (s_cnt[m] >= 128u) need_compact = true;
  if (__syncthreads_or(need_compact)) {
    for (int m = warp; m < M; m += kWarps) {
      const int cnt = static_cast<int>(s_cnt[m]);
      if (cnt >= 128) {
        uint32_t* gbuf = work_buf + (static_cast<size_t>(cta_id) * BM + m) * 256;
        const uint32_t new_thr = compact_row_warp_u32(gbuf, gbuf, warp_buf, cnt, R, lane);
        if (lane == 0) {
          const int keep = min(cnt, R);
          s_cnt[m] = static_cast<uint32_t>(keep);
          if (keep == R) {
            const uint32_t ord16 = new_thr >> 16;
            atomicMax(g_thresh + row0 + m, ord16);
            if (new_thr > s_thresh[m]) { s_thresh[m] = new_thr; s_thresh_f[m] = safe_thresh_f32(ord16); }
          }
        }
      }
    }
    __syncthreads();
  }
}

template <int MT, int C, int P, bool HALF_M = false>
__device__ __forceinline__ void narrow_group(
    float (&acc)[MT][4][HALF_M ? 2 : 4], const uint32_t* __restrict__ wd, const uint8_t* __restrict__ sb,
    const uint8_t* __restrict__ x, const float* __restrict__ xg, int M, int K, int k0, int g, int t,
    uint32_t lut_lo, uint32_t lut_hi) {
  static_assert(!HALF_M || MT == 1);
  uint32_t a[MT][4];
  float xa[MT], xb[MT];
  const int G = K / 32, grp = (k0 >> 5) + C;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r0 = mt * 16 + g;
    const uint8_t* xr = x + static_cast<size_t>(r0) * K + k0 + C * 32 + t * 4;
    const bool ok0 = r0 < M, ok1 = !HALF_M && (r0 + 8 < M);
    a[mt][0] = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xr)) : 0u;
    a[mt][1] = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(xr + static_cast<size_t>(8) * K)) : 0u;
    a[mt][2] = ok0 ? __ldg(reinterpret_cast<const uint32_t*>(xr + 16)) : 0u;
    a[mt][3] = ok1 ? __ldg(reinterpret_cast<const uint32_t*>(xr + static_cast<size_t>(8) * K + 16)) : 0u;
    xa[mt] = ok0 ? __ldg(xg + static_cast<size_t>(r0) * G + grp) : 0.f;
    xb[mt] = ok1 ? __ldg(xg + static_cast<size_t>(r0 + 8) * G + grp) : 0.f;
  }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const uint32_t p0 = wd[P * nt], p1 = wd[P * nt + 1], p2 = (P == 3) ? wd[P * nt + 2] : 0u;
    const uint32_t b0 = expand_at<P>(2 * C, p0, p1, p2, lut_lo, lut_hi);
    const uint32_t b1 = expand_at<P>(2 * C + 1, p0, p1, p2, lut_lo, lut_hi);
    const float s0 = e4m3_to_float(sb[(nt * 4 + C) * 2]), s1 = e4m3_to_float(sb[(nt * 4 + C) * 2 + 1]);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float d[4];
      mma_e4m3(d, a[mt], b0, b1);
      acc[mt][nt][0] = fmaf(d[0], s0 * xa[mt], acc[mt][nt][0]);
      acc[mt][nt][1] = fmaf(d[1], s1 * xa[mt], acc[mt][nt][1]);
      if constexpr (!HALF_M) {
        acc[mt][nt][2] = fmaf(d[2], s0 * xb[mt], acc[mt][nt][2]);
        acc[mt][nt][3] = fmaf(d[3], s1 * xb[mt], acc[mt][nt][3]);
      }
    }
  }
}

template <int MT, int P, bool HALF_M = false>
__global__ void __launch_bounds__(kWarps * 32) w3_topk_narrow_kernel(
    uint64_t* __restrict__ partial, uint32_t* __restrict__ work_buf, uint32_t* __restrict__ g_thresh,
    const uint8_t* __restrict__ x, const float* __restrict__ x_scale,
    const uint4* __restrict__ planes, const uint4* __restrict__ scales, const float* __restrict__ row_scale,
    const uint32_t lut_lo, const uint32_t lut_hi, const int M, const int N, const int K, const int R, const int splits) {
  constexpr int BM = MT * 16, kWords = P * 32, kThreads = kWarps * 32;
  __shared__ uint32_t s_thresh[BM], s_cnt[BM], s_sort[kWarps * 256];
  __shared__ float s_thresh_f[BM];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int split = blockIdx.x, total_cb = N / kBlockRows;
  const int cb_begin = (split * total_cb) / splits, cb_end = ((split + 1) * total_cb) / splits;
  const uint32_t col_begin = static_cast<uint32_t>(cb_begin * kBlockRows);
  const int KC = K / kChunk;

  for (int m = tid; m < BM; m += kThreads) { s_thresh[m] = 0u; s_thresh_f[m] = -__int_as_float(0x7F800000); s_cnt[m] = 0u; }
  __syncthreads();
  uint32_t* warp_buf = s_sort + warp * 256;

  if (cb_begin >= cb_end) {
    pdl_wait();
    for (int m = warp; m < M; m += kWarps)
      for (int i = lane; i < R; i += 32) partial[(static_cast<size_t>(m) * splits + split) * R + i] = 0ull;
    pdl_launch_dependents();
    return;
  }

  for (int cb = cb_begin; cb < cb_end; ++cb) {
    const int nb = cb * kWarps + warp;
    const uint4* wp = planes + static_cast<size_t>(nb) * KC * kWords + lane;
    const uint4* sp = scales + static_cast<size_t>(nb) * KC * kScaleWords + 2 * t;
    float acc[MT][4][HALF_M ? 2 : 4] = {};
    uint4 w[2][P], s[2][2];
    auto load = [&](int c, uint4 (&wd)[P], uint4 (&sd)[2]) {
      const uint4* p = wp + static_cast<size_t>(c) * kWords;
#pragma unroll
      for (int i = 0; i < P; ++i) wd[i] = __ldcs(p + 32 * i);
      sd[0] = __ldg(sp + static_cast<size_t>(c) * kScaleWords);
      sd[1] = __ldg(sp + static_cast<size_t>(c) * kScaleWords + 1);
    };
    load(0, w[0], s[0]);
    if (1 < KC) load(1, w[1], s[1]);
    if (cb == cb_begin) pdl_wait();

    for (int c = 0; c < KC; c += 2) {
#pragma unroll
      for (int slot = 0; slot < 2; ++slot) {
        const int cc = c + slot;
        if (cc < KC) {
          uint4 wl[P];
#pragma unroll
          for (int i = 0; i < P; ++i) wl[i] = w[slot][i];
          const uint4 sl[2] = {s[slot][0], s[slot][1]};
          if (cc + 2 < KC) load(cc + 2, w[slot], s[slot]);
          const auto* wd = reinterpret_cast<const uint32_t*>(wl);
          const auto* sb = reinterpret_cast<const uint8_t*>(sl);
          const int k0 = cc * kChunk;
          narrow_group<MT, 0, P, HALF_M>(acc, wd, sb, x, x_scale, M, K, k0, g, t, lut_lo, lut_hi);
          narrow_group<MT, 1, P, HALF_M>(acc, wd, sb, x, x_scale, M, K, k0, g, t, lut_lo, lut_hi);
          narrow_group<MT, 2, P, HALF_M>(acc, wd, sb, x, x_scale, M, K, k0, g, t, lut_lo, lut_hi);
          narrow_group<MT, 3, P, HALF_M>(acc, wd, sb, x, x_scale, M, K, k0, g, t, lut_lo, lut_hi);
        }
      }
    }
    epilogue_filter_and_compact<MT, BM, kThreads, HALF_M>(
        acc, row_scale, work_buf, g_thresh, s_thresh, s_thresh_f, s_cnt, warp_buf,
        split, 0, M, nb * 32, col_begin, R, cb > cb_begin, tid, warp, lane, g, t);
  }
  for (int m = warp; m < M; m += kWarps) {
    finalize_row_warp_u32(work_buf + (static_cast<size_t>(split) * BM + m) * 256,
                          partial + (static_cast<size_t>(m) * splits + split) * R,
                          warp_buf, static_cast<int>(s_cnt[m]), R, col_begin, lane);
  }
  pdl_launch_dependents();
}

template <int P> constexpr int kWWordsOf() { return P * 32 + kScaleWords; }
template <int MT, int WM, int WN, int P> constexpr int stage_bytes() {
  return WM * MT * 16 * kChunk + WN * kWWordsOf<P>() * 16 + WM * MT * 16 * 16;
}
template <int MT, int WM, int WN, int STAGES, int P> constexpr int wide_topk_smem_bytes() {
  return STAGES * stage_bytes<MT, WM, WN, P>() + WM * MT * 16 * 12;
}

template <int MT, int WM, int WN, int STAGES, int P>
__global__ void __launch_bounds__(WM * WN * 32, 1) w3_topk_wide_kernel(
    uint64_t* __restrict__ partial, uint32_t* __restrict__ work_buf, uint32_t* __restrict__ g_thresh,
    const uint8_t* __restrict__ x, const float* __restrict__ x_scale,
    const uint4* __restrict__ planes, const uint4* __restrict__ scales, const float* __restrict__ row_scale,
    const uint32_t lut_lo, const uint32_t lut_hi, const int M_all, const int N, const int K, const int R, const int splits) {
  static_assert(WM == 1 && WN == 4);
  constexpr int BM = MT * 16, kThreads = WN * 32, kPlaneW = P * 32, kWWords = kWWordsOf<P>();
  constexpr int kABytes = BM * kChunk, kWBytes = WN * kWWords * 16;
  constexpr int kStage = stage_bytes<MT, WM, WN, P>(), kGemmSmem = STAGES * kStage;
  static_assert(kGemmSmem >= kWarps * 256 * 4);

  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint32_t* s_thresh = reinterpret_cast<uint32_t*>(smem + kGemmSmem);
  float* s_thresh_f = reinterpret_cast<float*>(s_thresh + BM);
  uint32_t* s_cnt = reinterpret_cast<uint32_t*>(s_thresh_f + BM);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int KC = K / kChunk, G = K / 32, tiles = (M_all + BM - 1) / BM;
  const int cta_id = blockIdx.x, row0 = (cta_id % tiles) * BM, split = cta_id / tiles;
  const int M = min(BM, M_all - row0);
  x += static_cast<size_t>(row0) * K;
  x_scale += static_cast<size_t>(row0) * G;

  const int total_cb = N / (WN * 32);
  const int cb_begin = (split * total_cb) / splits, cb_end = ((split + 1) * total_cb) / splits;
  const uint32_t col_begin = static_cast<uint32_t>(cb_begin * (WN * 32));

  for (int m = tid; m < BM; m += kThreads) { s_thresh[m] = 0u; s_thresh_f[m] = -__int_as_float(0x7F800000); s_cnt[m] = 0u; }
  __syncthreads();
  uint32_t* warp_buf = reinterpret_cast<uint32_t*>(smem) + warp * 256;

  if (cb_begin >= cb_end) {
    pdl_wait();
    for (int m = warp; m < M; m += kWarps)
      for (int i = lane; i < R; i += 32) partial[(static_cast<size_t>(row0 + m) * splits + split) * R + i] = 0ull;
    pdl_launch_dependents();
    return;
  }

  const uint32_t a_row = ((lane & 7) + ((lane >> 3) & 1) * 8) * kChunk;
  const int a_half = lane >> 4;

  for (int cb = cb_begin; cb < cb_end; ++cb) {
    const int nb0 = cb * WN;
    auto load_w = [&](int c, int stage) {
      const uint32_t st = sbase + stage * kStage;
      for (int u = tid; u < WN * kWWords; u += kThreads) {
        const int b = u / kWWords, i = u % kWWords;
        cp_async16_stream(st + kABytes + u * 16,
                          i < kPlaneW ? planes + (static_cast<size_t>(nb0 + b) * KC + c) * kPlaneW + i
                                      : scales + (static_cast<size_t>(nb0 + b) * KC + c) * kScaleWords + (i - kPlaneW));
      }
    };
    auto load_a = [&](int c, int stage) {
      const uint32_t st = sbase + stage * kStage;
      for (int u = tid; u < BM * 8; u += kThreads) {
        const int r = u >> 3, k16 = u & 7;
        const bool ok = r < M;
        cp_async16_addr(st + r * kChunk + ((k16 ^ (r & 7)) << 4), x + static_cast<size_t>(ok ? r : 0) * K + c * kChunk + k16 * 16, ok);
      }
      for (int r = tid; r < BM; r += kThreads) {
        const bool ok = r < M;
        cp_async16_addr(st + kABytes + kWBytes + r * 16, x_scale + static_cast<size_t>(ok ? r : 0) * G + c * 4, ok);
      }
    };

    float acc[MT][4][4] = {};
    if (cb == cb_begin) {
#pragma unroll
      for (int s = 0; s < STAGES - 1; ++s) if (s < KC) load_w(s, s);
      pdl_wait();
#pragma unroll
      for (int s = 0; s < STAGES - 1; ++s) { if (s < KC) load_a(s, s); cp_commit(); }
    } else {
#pragma unroll
      for (int s = 0; s < STAGES - 1; ++s) { if (s < KC) { load_a(s, s); load_w(s, s); } cp_commit(); }
    }

    for (int c = 0; c < KC; ++c) {
      const int stage = c % STAGES;
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (c + STAGES - 1 < KC) { load_a(c + STAGES - 1, (c + STAGES - 1) % STAGES); load_w(c + STAGES - 1, (c + STAGES - 1) % STAGES); }
      cp_commit();
      const uint32_t st = sbase + stage * kStage, wbase = st + kABytes + warp * kWWords * 16, xbase = st + kABytes + kWBytes;
      uint32_t wd[4 * P], sw[8];
#pragma unroll
      for (int i = 0; i < P; ++i) { const uint4 v = lds128(wbase + (i * 32 + lane) * 16); wd[4 * i] = v.x; wd[4 * i + 1] = v.y; wd[4 * i + 2] = v.z; wd[4 * i + 3] = v.w; }
#pragma unroll
      for (int i = 0; i < 2; ++i) { const uint4 v = lds128(wbase + (kPlaneW + 2 * t + i) * 16); sw[4 * i] = v.x; sw[4 * i + 1] = v.y; sw[4 * i + 2] = v.z; sw[4 * i + 3] = v.w; }
#pragma unroll 1
      for (int C = 0; C < 4; ++C) {
        uint32_t b[4][2]; float s0[4], s1[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const uint32_t p0 = wd[P * nt], p1 = wd[P * nt + 1], p2 = (P == 3) ? wd[P * nt + 2] : 0u;
          b[nt][0] = expand_at<P>(2 * C, p0, p1, p2, lut_lo, lut_hi);
          b[nt][1] = expand_at<P>(2 * C + 1, p0, p1, p2, lut_lo, lut_hi);
          const uint32_t pair = ((C >> 1 ? sw[nt * 2 + 1] : sw[nt * 2]) >> ((C & 1) * 16)) & 0xFFFFu;
          uint32_t h2;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2) : "h"(static_cast<unsigned short>(pair)));
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
          s0[nt] = f.x; s1[nt] = f.y;
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t a[4];
          ldsm_x4_addr(a, st + a_row + mt * 16 * kChunk + (((2 * C + a_half) ^ (lane & 7)) << 4));
          const float xa = lds32f(xbase + ((g + mt * 16) * 4 + C) * 4);
          const float xb = lds32f(xbase + ((g + mt * 16 + 8) * 4 + C) * 4);
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            float d[4];
            mma_e4m3(d, a, b[nt][0], b[nt][1]);
            acc[mt][nt][0] = fmaf(d[0], s0[nt] * xa, acc[mt][nt][0]);
            acc[mt][nt][1] = fmaf(d[1], s1[nt] * xa, acc[mt][nt][1]);
            acc[mt][nt][2] = fmaf(d[2], s0[nt] * xb, acc[mt][nt][2]);
            acc[mt][nt][3] = fmaf(d[3], s1[nt] * xb, acc[mt][nt][3]);
          }
        }
      }
    }
    cp_wait<0>();
    epilogue_filter_and_compact<MT, BM, kThreads>(
        acc, row_scale, work_buf, g_thresh, s_thresh, s_thresh_f, s_cnt, warp_buf,
        cta_id, row0, M, (nb0 + warp) * 32, col_begin, R, cb > cb_begin, tid, warp, lane, g, t);
  }
  for (int m = warp; m < M; m += kWarps) {
    finalize_row_warp_u32(work_buf + (static_cast<size_t>(cta_id) * BM + m) * 256,
                          partial + (static_cast<size_t>(row0 + m) * splits + split) * R,
                          warp_buf, static_cast<int>(s_cnt[m]), R, col_begin, lane);
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) w3_topk_merge_kernel(
    const uint64_t* __restrict__ partial, int splits, int R, uint32_t* __restrict__ g_thresh,
    const int64_t* __restrict__ row_map, int64_t* __restrict__ out_ids, float* __restrict__ out_vals) {
  __shared__ uint64_t smem_buf[256];
  __shared__ uint32_t s_cnt;
  __shared__ uint64_t s_thresh;
  const int row = blockIdx.x, tid = threadIdx.x, total = splits * R;
  const uint64_t* p_row = partial + static_cast<int64_t>(row) * total;
  pdl_wait();
  if (tid == 0) g_thresh[row] = 0u;

  auto compact_256 = [&]() {
    if (tid >= static_cast<int>(min(s_cnt, 256u))) smem_buf[tid] = 0ull;
    __syncthreads();
    block_bitonic_sort_256_desc(smem_buf, tid);
    if (tid == 0) { s_thresh = smem_buf[R - 1]; s_cnt = static_cast<uint32_t>(R); }
    __syncthreads();
  };

  if (total <= 256) {
    smem_buf[tid] = (tid < total) ? p_row[tid] : 0ull;
    __syncthreads();
    block_bitonic_sort_256_desc(smem_buf, tid);
  } else {
    uint64_t seed_max = 0ull;
    const int k_sample = min(R, max(1, 2048 / splits));
    const int n_sample = splits * k_sample;
    for (int s = tid; s < n_sample; s += 256) {
      const uint64_t v = p_row[(s % splits) * R + (s / splits)];
      if (v > seed_max) seed_max = v;
    }
    smem_buf[tid] = seed_max;
    __syncthreads();
    block_bitonic_sort_256_desc(smem_buf, tid);
    if (tid == 0) { s_thresh = (smem_buf[R - 1] > 0ull) ? (smem_buf[R - 1] - 1ull) : 0ull; s_cnt = 0u; }
    __syncthreads();
    for (int base = 0; base < total; base += 256) {
      const int idx = base + tid;
      const uint64_t pk = (idx < total) ? p_row[idx] : 0ull;
      bool hit = (idx < total) && (pk > s_thresh);
      while (__syncthreads_or(hit)) {
        if (hit) {
          if (pk <= s_thresh) hit = false;
          else { const uint32_t slot = atomicAdd(&s_cnt, 1u); if (slot < 256u) { smem_buf[slot] = pk; hit = false; } }
        }
        __syncthreads();
        if (s_cnt >= 160u) compact_256();
      }
    }
    __syncthreads();
    compact_256();
  }

  if (tid < R) {
    const uint64_t pk = smem_buf[tid];
    const uint32_t col = 0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFu);
    out_ids[static_cast<int64_t>(row) * R + tid] = row_map ? row_map[col] : static_cast<int64_t>(col);
    if (out_vals) out_vals[static_cast<int64_t>(row) * R + tid] = ord16_to_f32(static_cast<uint16_t>(pk >> 32));
  }
}

template <int MT, int WM, int WN, int STAGES, int P>
void launch_wide(torch::Tensor partial, torch::Tensor work_buf, torch::Tensor g_thresh,
                 torch::Tensor x, torch::Tensor x_scale, torch::Tensor planes, torch::Tensor scales,
                 torch::Tensor row_scale, uint32_t lut_lo, uint32_t lut_hi,
                 int M, int N, int K, int R, int splits, cudaStream_t stream) {
  constexpr int BM = WM * MT * 16, smem = wide_topk_smem_bytes<MT, WM, WN, STAGES, P>();
  static_assert(smem <= 101376);
  auto kernel = w3_topk_wide_kernel<MT, WM, WN, STAGES, P>;
  static std::atomic<uint64_t> sized_mask{0};
  const int dev = x.get_device();
  if (dev >= 0 && dev < 64) {
    const uint64_t bit = uint64_t{1} << dev;
    if ((sized_mask.load(std::memory_order_relaxed) & bit) == 0) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      sized_mask.fetch_or(bit, std::memory_order_relaxed);
    }
  } else {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  const dim3 grid(splits * ((M + BM - 1) / BM));
  C10_CUDA_CHECK(launch_dependent(kernel, grid, dim3(WM * WN * 32), smem, stream,
      reinterpret_cast<uint64_t*>(partial.data_ptr()), reinterpret_cast<uint32_t*>(work_buf.data_ptr()),
      reinterpret_cast<uint32_t*>(g_thresh.data_ptr()), static_cast<const uint8_t*>(x.data_ptr()),
      static_cast<const float*>(x_scale.data_ptr()), static_cast<const uint4*>(planes.data_ptr()),
      static_cast<const uint4*>(scales.data_ptr()), static_cast<const float*>(row_scale.data_ptr()),
      lut_lo, lut_hi, M, N, K, R, splits));
}

}  // namespace w3_topk

// =============================================================================
// C++ Launchers
// =============================================================================

struct Mxfp8Out {
  torch::Tensor bf16, q, s;
  int64_t grid_m = 0;
  __nv_bfloat16* ob_ptr = nullptr;
  int64_t ob_s0 = 0;
  uint8_t* oq_ptr = nullptr;
  uint8_t* os_ptr = nullptr;
};

Mxfp8Out alloc_mxfp8_out(int64_t M, int64_t cols, const torch::TensorOptions& opts, bool quant, bool swizzle) {
  Mxfp8Out o;
  o.grid_m = (quant && swizzle) ? ((M + 127) / 128) * 128 : M;
  if (quant) {
    o.q = torch::empty({M, cols}, opts.dtype(torch::kFloat8_e4m3fn));
    o.s = swizzle
        ? torch::empty({o.grid_m * (((cols / 32 + 3) / 4) * 4)}, opts.dtype(torch::kUInt8))
        : torch::empty({M, cols / 32}, opts.dtype(torch::kUInt8));
    o.oq_ptr = static_cast<uint8_t*>(o.q.data_ptr());
    o.os_ptr = o.s.data_ptr<uint8_t>();
  } else {
    o.bf16 = torch::empty({M, cols}, opts.dtype(torch::kBFloat16));
    o.ob_ptr = reinterpret_cast<__nv_bfloat16*>(o.bf16.data_ptr());
    o.ob_s0 = o.bf16.stride(0);
  }
  return o;
}

bool is_mxfp8_weight(const torch::Tensor& weight, const c10::optional<torch::Tensor>& w_scale, int64_t D) {
  if (weight.dtype() == torch::kBFloat16) return false;
  TORCH_CHECK(weight.dtype() == torch::kFloat8_e4m3fn && w_scale.has_value() && w_scale->dtype() == torch::kUInt8 &&
              w_scale->dim() == 2 && w_scale->size(0) == weight.size(0) && w_scale->size(1) == D / 32,
              "dfly2_ops: weight must be BF16 or MXFP8 with uint8 [V, D/32] w_scale");
  return true;
}

template <typename Fn>
void dispatch_th(int64_t D, Fn&& fn) {
  if (D == 3072) fn(std::integral_constant<int, 384>{});
  else fn(std::integral_constant<int, 256>{});
}

template <typename Fn>
void dispatch_qsw(bool quant, bool swizzle, Fn&& fn) {
  if (quant && swizzle) fn(std::true_type{}, std::true_type{});
  else if (quant) fn(std::true_type{}, std::false_type{});
  else fn(std::false_type{}, std::false_type{});
}

}  // namespace

torch::Tensor indexed_kxk_step1(torch::Tensor x, torch::Tensor cand, torch::Tensor weight,
                                c10::optional<torch::Tensor> w_scale) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && cand.is_cuda() && weight.is_cuda() && x.dim() == 2 && cand.dim() == 2 && weight.dim() == 2);
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && cand.dtype() == torch::kInt64);
  const int64_t B = x.size(0), D = x.size(1), K_cand = cand.size(1);
  TORCH_CHECK(D > 0 && D % 64 == 0 && cand.size(0) == B && weight.size(1) == D);
  auto out = torch::empty({B, K_cand}, x.options().dtype(torch::kFloat32));
  if (B == 0 || K_cand == 0) return out;
  const bool mx = is_mxfp8_weight(weight, w_scale, D);
  const uint8_t* ws_ptr = mx ? w_scale->data_ptr<uint8_t>() : nullptr;
  const int64_t ws_s0 = mx ? w_scale->stride(0) : 0;
  const dim3 grid(static_cast<unsigned>((K_cand + 7) / 8), static_cast<unsigned>(B));
  const size_t smem = static_cast<size_t>(D) * sizeof(float);
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto run = [&](auto tag) {
    auto k = indexed_step1_kernel<decltype(tag)::value>;
    if (smem > 49152) C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    C10_CUDA_CHECK(launch_kernel(k, grid, dim3(256), smem, stream,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), cand.data_ptr<int64_t>(), cand.stride(0),
        weight.data_ptr(), weight.stride(0), ws_ptr, ws_s0, out.data_ptr<float>(), out.stride(0),
        static_cast<int>(K_cand), static_cast<int>(D)));
  };
  if (mx) run(std::true_type{}); else run(std::false_type{});
  return out;
}

torch::Tensor indexed_kxk_batched(torch::Tensor x, torch::Tensor cand, torch::Tensor weight,
                                  c10::optional<torch::Tensor> w_scale) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && cand.is_cuda() && weight.is_cuda() && x.dim() == 3 && cand.dim() == 2 && weight.dim() == 2);
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && cand.dtype() == torch::kInt64);
  const int64_t G = x.size(0), M = x.size(1), D = x.size(2), N = cand.size(1);
  TORCH_CHECK(D > 0 && D % 64 == 0 && cand.size(0) == G && weight.size(1) == D);
  auto out = torch::empty({G, M, N}, x.options().dtype(torch::kFloat32));
  if (G == 0 || M == 0 || N == 0) return out;
  const bool mx = is_mxfp8_weight(weight, w_scale, D);
  const uint8_t* ws_ptr = mx ? w_scale->data_ptr<uint8_t>() : nullptr;
  const int64_t ws_s0 = mx ? w_scale->stride(0) : 0;
  const int m_tiles = static_cast<int>((M + 15) / 16), n_tiles = static_cast<int>((N + 15) / 16);
  const int base_ctas = static_cast<int>(G) * m_tiles * n_tiles, total_k = static_cast<int>(D / 64);
  int splits = 1;
  if (base_ctas < 32) for (int s : {8, 4, 2}) if (base_ctas * s <= 96 && total_k % s == 0) { splits = s; break; }

  auto stream = c10::cuda::getCurrentCUDAStream();
  torch::Tensor target_buf = (splits > 1) ? torch::empty({splits, G, M, N}, x.options().dtype(torch::kFloat32)) : out;
  const int64_t o_ss = (splits > 1) ? target_buf.stride(0) : 0;
  const int64_t o_sg = (splits > 1) ? target_buf.stride(1) : out.stride(0);
  const int64_t o_sm = (splits > 1) ? target_buf.stride(2) : out.stride(1);
  const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(G * splits));
  auto run = [&](auto tag) {
    C10_CUDA_CHECK(launch_kernel(indexed_batched_tc_kernel<decltype(tag)::value>, grid, dim3(128), 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0), x.stride(1), cand.data_ptr<int64_t>(), cand.stride(0),
        weight.data_ptr(), weight.stride(0), ws_ptr, ws_s0, target_buf.data_ptr<float>(), o_ss, o_sg, o_sm,
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(D), splits));
  };
  if (mx) run(std::true_type{}); else run(std::false_type{});
  if (splits > 1) {
    const int64_t elems = G * M * N;
    C10_CUDA_CHECK(launch_kernel(reduce_splits_f32_kernel, dim3(static_cast<unsigned>((elems + 255) / 256)), dim3(256), 0, stream,
        target_buf.data_ptr<float>(), out.data_ptr<float>(), elems, splits));
  }
  return out;
}

std::vector<torch::Tensor> residual_add_rmsnorm(
    c10::optional<torch::Tensor> x, torch::Tensor residual, torch::Tensor weight, double eps, bool quant, bool swizzle) {
  const c10::cuda::CUDAGuard guard(residual.device());
  const int64_t M = residual.size(0), D = residual.size(1);
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kBFloat16 && D % 32 == 0);
  auto o = alloc_mxfp8_out(M, D, residual.options(), quant, swizzle);
  if (M == 0) return quant ? std::vector<torch::Tensor>{o.q, o.s} : std::vector<torch::Tensor>{o.bf16};
  const bool has_add = x.has_value();
  const auto* x_ptr = has_add ? reinterpret_cast<const __nv_bfloat16*>(x->data_ptr()) : nullptr;
  const int64_t x_s0 = has_add ? x->stride(0) : 0;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    dispatch_qsw(quant, swizzle, [&](auto Q, auto SW) {
      auto run = [&](auto HA) {
        C10_CUDA_CHECK(launch_kernel(residual_add_rmsnorm_kernel<decltype(TH)::value, decltype(HA)::value, decltype(Q)::value, decltype(SW)::value>,
            dim3(static_cast<unsigned>(o.grid_m)), dim3(decltype(TH)::value), 0, stream,
            x_ptr, x_s0, reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()), residual.stride(0),
            reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()), o.ob_ptr, o.ob_s0, o.oq_ptr, o.os_ptr,
            M, static_cast<int>(D), static_cast<float>(eps)));
      };
      if (has_add) run(std::true_type{}); else run(std::false_type{});
    });
  });
  return quant ? std::vector<torch::Tensor>{o.q, o.s} : std::vector<torch::Tensor>{o.bf16};
}

std::vector<torch::Tensor> residual_add_rmsnorm_w3(
    c10::optional<torch::Tensor> x, torch::Tensor residual, torch::Tensor weight, double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  const int64_t M = residual.size(0), D = residual.size(1);
  TORCH_CHECK(residual.is_cuda() && residual.dtype() == torch::kBFloat16 && D % 32 == 0);
  auto out_q = torch::empty({M, D}, residual.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s = torch::empty({M, D / 32}, residual.options().dtype(torch::kFloat32));
  if (M == 0) return {out_q, out_s};
  const bool has_add = x.has_value();
  const auto* x_ptr = has_add ? reinterpret_cast<const __nv_bfloat16*>(x->data_ptr()) : nullptr;
  const int64_t x_s0 = has_add ? x->stride(0) : 0;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    auto run = [&](auto HA) {
      C10_CUDA_CHECK(launch_kernel(residual_add_rmsnorm_w3_kernel<decltype(TH)::value, decltype(HA)::value>,
          dim3(static_cast<unsigned>(M)), dim3(decltype(TH)::value), 0, stream,
          x_ptr, x_s0, reinterpret_cast<__nv_bfloat16*>(residual.data_ptr()), residual.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
          static_cast<uint8_t*>(out_q.data_ptr()), out_s.data_ptr<float>(), M, static_cast<int>(D), static_cast<float>(eps)));
    };
    if (has_add) run(std::true_type{}); else run(std::false_type{});
  });
  return {out_q, out_s};
}

std::vector<torch::Tensor> silu_and_mul_mxfp8(torch::Tensor gate_up, bool swizzle) {
  const c10::cuda::CUDAGuard guard(gate_up.device());
  const int64_t M = gate_up.size(0), inter = gate_up.size(1) / 2;
  TORCH_CHECK(inter % 32 == 0);
  auto o = alloc_mxfp8_out(M, inter, gate_up.options(), true, swizzle);
  if (M == 0) return {o.q, o.s};
  const dim3 grid(static_cast<unsigned>((inter / 8 + 255) / 256), static_cast<unsigned>(o.grid_m));
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto run = [&](auto SW) {
    C10_CUDA_CHECK(launch_kernel(silu_and_mul_quant_kernel<false, decltype(SW)::value>, grid, dim3(256), 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()), gate_up.stride(0),
        o.oq_ptr, static_cast<void*>(o.os_ptr), M, static_cast<int>(inter)));
  };
  if (swizzle) run(std::true_type{}); else run(std::false_type{});
  return {o.q, o.s};
}

std::vector<torch::Tensor> silu_and_mul_w3(torch::Tensor gate_up) {
  const c10::cuda::CUDAGuard guard(gate_up.device());
  const int64_t M = gate_up.size(0), inter = gate_up.size(1) / 2;
  TORCH_CHECK(inter % 32 == 0);
  auto out_q = torch::empty({M, inter}, gate_up.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s = torch::empty({M, inter / 32}, gate_up.options().dtype(torch::kFloat32));
  if (M == 0) return {out_q, out_s};
  const dim3 grid(static_cast<unsigned>((inter / 8 + 255) / 256), static_cast<unsigned>(M));
  C10_CUDA_CHECK(launch_kernel(silu_and_mul_quant_kernel<true, false>, grid, dim3(256), 0, c10::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const __nv_bfloat16*>(gate_up.data_ptr()), gate_up.stride(0),
      static_cast<uint8_t*>(out_q.data_ptr()), out_s.data_ptr(), M, static_cast<int>(inter)));
  return {out_q, out_s};
}

std::vector<torch::Tensor> embed_rmsnorm(
    torch::Tensor ids, torch::Tensor embed, torch::Tensor weight, double eps, bool quant, bool swizzle) {
  const c10::cuda::CUDAGuard guard(embed.device());
  const int64_t M = ids.size(0), D = embed.size(1);
  TORCH_CHECK(ids.is_cuda() && embed.is_cuda() && ids.dtype() == torch::kInt64 && embed.dtype() == torch::kBFloat16 && D % 32 == 0);
  auto o = alloc_mxfp8_out(M, D, embed.options(), quant, swizzle);
  if (M == 0) return quant ? std::vector<torch::Tensor>{o.q, o.s} : std::vector<torch::Tensor>{o.bf16};
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    dispatch_qsw(quant, swizzle, [&](auto Q, auto SW) {
      C10_CUDA_CHECK(launch_kernel(embed_rmsnorm_kernel<decltype(TH)::value, decltype(Q)::value, decltype(SW)::value>,
          dim3(static_cast<unsigned>(o.grid_m)), dim3(decltype(TH)::value), 0, stream,
          ids.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(embed.data_ptr()), embed.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()), o.ob_ptr, o.ob_s0, o.oq_ptr, o.os_ptr,
          M, static_cast<int>(D), static_cast<float>(eps)));
    });
  });
  return quant ? std::vector<torch::Tensor>{o.q, o.s} : std::vector<torch::Tensor>{o.bf16};
}

std::vector<torch::Tensor> hc_add_silu_mul(
    torch::Tensor e_proj, torch::Tensor h_proj, int64_t r_per_b, int64_t k_group, bool step0_single, bool quant, bool swizzle) {
  const c10::cuda::CUDAGuard guard(e_proj.device());
  const int64_t M = e_proj.size(0), inter = e_proj.size(1) / 2;
  TORCH_CHECK(inter % 32 == 0 && h_proj.dim() == 3 && r_per_b > 0 && k_group > 0);
  auto o = alloc_mxfp8_out(M, inter, e_proj.options(), quant, swizzle);
  if (M == 0) return quant ? std::vector<torch::Tensor>{o.q, o.s} : std::vector<torch::Tensor>{o.bf16};
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(inter, [&](auto TH) {
    constexpr int th = decltype(TH)::value;
    const dim3 grid(static_cast<unsigned>((inter / 8 + th - 1) / th), static_cast<unsigned>(o.grid_m));
    dispatch_qsw(quant, swizzle, [&](auto Q, auto SW) {
      C10_CUDA_CHECK(launch_kernel(hc_add_silu_mul_kernel<th, decltype(Q)::value, decltype(SW)::value>,
          grid, dim3(th), 0, stream, reinterpret_cast<const __nv_bfloat16*>(e_proj.data_ptr()), e_proj.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(h_proj.data_ptr()), h_proj.stride(0), h_proj.stride(1),
          o.ob_ptr, o.ob_s0, o.oq_ptr, o.os_ptr, M, static_cast<int>(r_per_b), static_cast<int>(k_group),
          static_cast<int>(inter), step0_single));
    });
  });
  return quant ? std::vector<torch::Tensor>{o.q, o.s} : std::vector<torch::Tensor>{o.bf16};
}

void hc_add_residual(torch::Tensor delta, torch::Tensor h_base, int64_t r_per_b, int64_t k_group, bool step0_single) {
  const c10::cuda::CUDAGuard guard(delta.device());
  TORCH_CHECK(delta.is_cuda() && h_base.is_cuda() && delta.dtype() == torch::kBFloat16 && h_base.dtype() == torch::kBFloat16);
  const int64_t M = delta.size(0), D = delta.size(1);
  TORCH_CHECK(D % 8 == 0 && h_base.dim() == 3 && r_per_b > 0 && k_group > 0);
  if (M == 0) return;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    constexpr int th = decltype(TH)::value;
    const dim3 grid(static_cast<unsigned>((D / 8 + th - 1) / th), static_cast<unsigned>(M));
    C10_CUDA_CHECK(launch_kernel(hc_add_residual_kernel<th>, grid, dim3(th), 0, stream,
        reinterpret_cast<__nv_bfloat16*>(delta.data_ptr()), delta.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(h_base.data_ptr()), h_base.stride(0), h_base.stride(1),
        M, static_cast<int>(r_per_b), static_cast<int>(k_group), static_cast<int>(D), step0_single));
  });
}

void build_dfly_reuse_topk(
    torch::Tensor out, torch::Tensor target_topk, torch::Tensor req_slots,
    torch::Tensor query_pages, torch::Tensor active, int64_t target_topk_w, int64_t query_width) {
  const c10::cuda::CUDAGuard guard(out.device());
  const int64_t L = out.size(0), out_w = out.size(2), B = active.size(0);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kInt32 && out.stride(2) == 1 && query_width >= 1 && query_width <= 32 &&
              target_topk_w >= 0 && out_w >= target_topk_w + query_width);
  TORCH_CHECK(target_topk.is_cuda() && target_topk.dtype() == torch::kInt32 && target_topk.dim() == 3 &&
              target_topk.stride(2) == 1 && target_topk.size(0) >= L && target_topk.size(2) >= target_topk_w);
  if (B == 0 || L == 0) return;
  const int hist_chunks = (B * L <= 8 && target_topk_w >= 1024) ? 2 : 1;
  C10_CUDA_CHECK(launch_kernel(build_dfly_reuse_topk_kernel,
      dim3(static_cast<unsigned>(hist_chunks), static_cast<unsigned>(B), static_cast<unsigned>(L)), dim3(256), 0,
      c10::cuda::getCurrentCUDAStream(), out.data_ptr<int32_t>(), out.stride(0), out.stride(1),
      target_topk.data_ptr<int32_t>(), target_topk.stride(0), target_topk.stride(1),
      req_slots.data_ptr<int32_t>(), query_pages.data_ptr<int32_t>(), query_pages.stride(0),
      active.data_ptr<bool>(), static_cast<int>(target_topk_w), static_cast<int>(query_width), static_cast<int>(out_w), hist_chunks));
}

std::vector<torch::Tensor> kxk_chain_walk(
    torch::Tensor tok0, torch::Tensor cand_next, torch::Tensor l1, c10::optional<torch::Tensor> lr, bool need_indices) {
  const c10::cuda::CUDAGuard guard(tok0.device());
  const int64_t B = tok0.size(0), N = cand_next.size(1) + 1, K = cand_next.size(2);
  TORCH_CHECK(N >= 2 && K >= 1 && l1.size(0) == B && l1.size(1) == K && (N == 2 || lr.has_value()));
  auto out_toks = torch::empty({B, N}, tok0.options().dtype(torch::kInt64));
  const bool emit_idx = need_indices && (N > 2);
  torch::Tensor out_idx;
  if (emit_idx) out_idx = torch::empty({B, N - 2}, tok0.options().dtype(torch::kInt64));
  if (B == 0) return emit_idx ? std::vector<torch::Tensor>{out_toks, out_idx} : std::vector<torch::Tensor>{out_toks};
  const float* lr_ptr = (N > 2) ? lr->data_ptr<float>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto run = [&](auto NI) {
    C10_CUDA_CHECK(launch_kernel(kxk_chain_walk_kernel<decltype(NI)::value>, dim3(static_cast<unsigned>(B)), dim3(64), 0, stream,
        tok0.data_ptr<int64_t>(), cand_next.data_ptr<int64_t>(), l1.data_ptr<float>(), lr_ptr,
        out_toks.data_ptr<int64_t>(), emit_idx ? out_idx.data_ptr<int64_t>() : nullptr, static_cast<int>(N), static_cast<int>(K)));
  };
  if (emit_idx) { run(std::true_type{}); return {out_toks, out_idx}; }
  run(std::false_type{});
  return {out_toks};
}

std::vector<torch::Tensor> final_norm_and_hc_quant(
    torch::Tensor x, torch::Tensor residual, torch::Tensor final_w, torch::Tensor hc_w,
    int64_t B, int64_t Q, int64_t slot_offset, int64_t num_steps, double eps_final, double eps_hc, bool quant, bool swizzle) {
  const c10::cuda::CUDAGuard guard(residual.device());
  const int64_t D = residual.size(1), M_steps = B * num_steps;
  TORCH_CHECK(D % 32 == 0 && slot_offset >= 0 && slot_offset + num_steps <= Q);
  auto out_h = torch::empty({B, num_steps, D}, residual.options().dtype(torch::kBFloat16));
  auto o = alloc_mxfp8_out(M_steps, D, residual.options(), quant, swizzle);
  if (M_steps == 0) return quant ? std::vector<torch::Tensor>{out_h, o.q, o.s} : std::vector<torch::Tensor>{out_h, o.bf16};
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    dispatch_qsw(quant, swizzle, [&](auto QN, auto SW) {
      C10_CUDA_CHECK(launch_kernel(final_norm_and_hc_quant_kernel<decltype(TH)::value, decltype(QN)::value, decltype(SW)::value>,
          dim3(static_cast<unsigned>(o.grid_m)), dim3(decltype(TH)::value), 0, stream,
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), x.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()), residual.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(final_w.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(hc_w.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(out_h.data_ptr()), o.ob_ptr, o.oq_ptr, o.os_ptr,
          M_steps, static_cast<int>(Q), static_cast<int>(slot_offset), static_cast<int>(num_steps),
          static_cast<int>(D), static_cast<float>(eps_final), static_cast<float>(eps_hc)));
    });
  });
  return quant ? std::vector<torch::Tensor>{out_h, o.q, o.s} : std::vector<torch::Tensor>{out_h, o.bf16};
}

std::vector<torch::Tensor> pack_hc0_and_quant_w3(torch::Tensor delta0, torch::Tensor h_steps, bool return_c0) {
  const c10::cuda::CUDAGuard guard(h_steps.device());
  const int64_t B = h_steps.size(0), N = h_steps.size(1), D = h_steps.size(2), M_rows = B * N;
  TORCH_CHECK(delta0.size(0) == B && delta0.size(1) == D && D % 32 == 0);
  auto out_q = torch::empty({M_rows, D}, h_steps.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s = torch::empty({M_rows, D / 32}, h_steps.options().dtype(torch::kFloat32));
  torch::Tensor out_c0;
  if (return_c0) out_c0 = torch::empty({B, D}, h_steps.options().dtype(torch::kBFloat16));
  if (M_rows == 0) return return_c0 ? std::vector<torch::Tensor>{out_q, out_s, out_c0} : std::vector<torch::Tensor>{out_q, out_s};
  auto h_flat = h_steps.contiguous().view({M_rows, D});
  auto* c0_ptr = return_c0 ? reinterpret_cast<__nv_bfloat16*>(out_c0.data_ptr()) : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    auto run = [&](auto WC0) {
      C10_CUDA_CHECK(launch_kernel(pack_hc0_and_quant_w3_kernel<decltype(TH)::value, decltype(WC0)::value>,
          dim3(static_cast<unsigned>(M_rows)), dim3(decltype(TH)::value), 0, stream,
          reinterpret_cast<const __nv_bfloat16*>(delta0.data_ptr()), delta0.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(h_flat.data_ptr()), h_flat.stride(0),
          c0_ptr, static_cast<uint8_t*>(out_q.data_ptr()), out_s.data_ptr<float>(), M_rows, static_cast<int>(N), static_cast<int>(D)));
    };
    if (return_c0) run(std::true_type{}); else run(std::false_type{});
  });
  return return_c0 ? std::vector<torch::Tensor>{out_q, out_s, out_c0} : std::vector<torch::Tensor>{out_q, out_s};
}

std::vector<torch::Tensor> prep_fusion_in(
    torch::Tensor anchor_tokens, torch::Tensor req_slots, torch::Tensor embed, torch::Tensor last_hidden,
    torch::Tensor enorm, torch::Tensor hnorm, double eps, bool quant, bool swizzle) {
  const c10::cuda::CUDAGuard guard(embed.device());
  const int64_t M = anchor_tokens.size(0), D = embed.size(1);
  TORCH_CHECK(D % 32 == 0 && last_hidden.size(1) == D);
  auto out_anchor = torch::empty({M, D}, embed.options().dtype(torch::kBFloat16));
  auto o = alloc_mxfp8_out(M, 2 * D, embed.options(), quant, swizzle);
  if (M == 0) return quant ? std::vector<torch::Tensor>{out_anchor, o.q, o.s} : std::vector<torch::Tensor>{out_anchor, o.bf16};
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    dispatch_qsw(quant, swizzle, [&](auto QN, auto SW) {
      C10_CUDA_CHECK(launch_kernel(prep_fusion_in_kernel<decltype(TH)::value, decltype(QN)::value, decltype(SW)::value>,
          dim3(static_cast<unsigned>(o.grid_m), 2), dim3(decltype(TH)::value), 0, stream,
          anchor_tokens.data_ptr<int64_t>(), req_slots.data_ptr<int32_t>(),
          reinterpret_cast<const __nv_bfloat16*>(embed.data_ptr()), embed.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(last_hidden.data_ptr()), last_hidden.stride(0),
          reinterpret_cast<const __nv_bfloat16*>(enorm.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(hnorm.data_ptr()),
          reinterpret_cast<__nv_bfloat16*>(out_anchor.data_ptr()), o.ob_ptr, o.ob_s0, o.oq_ptr, o.os_ptr,
          M, static_cast<int>(D), static_cast<float>(eps)));
    });
  });
  return quant ? std::vector<torch::Tensor>{out_anchor, o.q, o.s} : std::vector<torch::Tensor>{out_anchor, o.bf16};
}

torch::Tensor build_fused_blocks(
    torch::Tensor anchor_embed, torch::Tensor fused, torch::Tensor gate,
    torch::Tensor embed, int64_t mask_token_id, int64_t Q) {
  const c10::cuda::CUDAGuard guard(anchor_embed.device());
  const int64_t B = anchor_embed.size(0), D = anchor_embed.size(1), total_rows = B * Q;
  TORCH_CHECK(D % 32 == 0 && Q >= 1 && mask_token_id >= 0 && mask_token_id < embed.size(0));
  auto out = torch::empty({total_rows, D}, anchor_embed.options().dtype(torch::kBFloat16));
  if (total_rows == 0) return out;
  const auto* mask_row = reinterpret_cast<const __nv_bfloat16*>(embed.data_ptr()) + mask_token_id * embed.stride(0);
  auto stream = c10::cuda::getCurrentCUDAStream();
  dispatch_th(D, [&](auto TH) {
    C10_CUDA_CHECK(launch_kernel(build_fused_blocks_kernel<decltype(TH)::value>,
        dim3(static_cast<unsigned>(total_rows)), dim3(decltype(TH)::value), 0, stream,
        reinterpret_cast<const __nv_bfloat16*>(anchor_embed.data_ptr()), anchor_embed.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(fused.data_ptr()), fused.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), mask_row,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total_rows, static_cast<int>(Q), static_cast<int>(D)));
  });
  return out;
}

std::vector<torch::Tensor> w3_gemm_topk(
    torch::Tensor x, torch::Tensor x_scale, torch::Tensor planes, torch::Tensor scales, torch::Tensor row_scale,
    int64_t lut, int64_t r, int64_t config, int64_t splits,
    torch::Tensor work_buf, torch::Tensor partial, torch::Tensor g_thresh,
    c10::optional<torch::Tensor> row_map = c10::nullopt, bool return_values = false) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.dim() == 2 && x.is_cuda() && x.dtype() == at::kFloat8_e4m3fn && x.is_contiguous() &&
              x_scale.dtype() == at::kFloat && x_scale.is_contiguous() && row_scale.dtype() == at::kFloat &&
              planes.dtype() == at::kUInt32 && scales.dtype() == at::kByte);
  const int M = x.size(0), K = x.size(1), N = row_scale.size(0), R = static_cast<int>(r);
  TORCH_CHECK(M >= 1 && M <= 128 && K > 0 && R >= 1 && R <= 64 && N % kBlockRows == 0 && K % kChunk == 0 && N >= R);
  TORCH_CHECK(x_scale.numel() == static_cast<int64_t>(M) * (K / 32) && g_thresh.numel() >= M);
  const int64_t blocks = static_cast<int64_t>(N / 32) * (K / kChunk);
  const int P = planes.numel() == blocks * 3 * 32 * 4 ? 3 : planes.numel() == blocks * 2 * 32 * 4 ? 2 : 0;
  TORCH_CHECK(P != 0 && scales.numel() == blocks * kScaleWords * 16);

  const int total_cb = N / kBlockRows, min_splits = std::max(1, (total_cb + 510) / 511);
  const int sp = std::max(min_splits, std::min(static_cast<int>(splits), total_cb));
  TORCH_CHECK(((total_cb + sp - 1) / sp) * kBlockRows <= 65535);
  const uint32_t lut_lo = static_cast<uint32_t>(lut & 0xFFFFFFFFu);
  const uint32_t lut_hi = static_cast<uint32_t>(static_cast<uint64_t>(lut) >> 32);
  auto stream = c10::cuda::getCurrentCUDAStream();

  if (config == 0) {
    TORCH_CHECK(M <= 32, "narrow w3_gemm_topk supports M <= 32");
    const int MT = (M + 15) / 16, BM = MT * 16;
    TORCH_CHECK(work_buf.numel() >= static_cast<int64_t>(sp) * BM * 256 && partial.numel() >= static_cast<int64_t>(M) * sp * R);
    auto run = [&](auto MTAG, auto PTAG, auto HTAG) {
      C10_CUDA_CHECK(launch_dependent(
          w3_topk::w3_topk_narrow_kernel<decltype(MTAG)::value, decltype(PTAG)::value, decltype(HTAG)::value>,
          dim3(sp), dim3(kWarps * 32), 0, stream,
          reinterpret_cast<uint64_t*>(partial.data_ptr()), reinterpret_cast<uint32_t*>(work_buf.data_ptr()),
          reinterpret_cast<uint32_t*>(g_thresh.data_ptr()), static_cast<const uint8_t*>(x.data_ptr()),
          static_cast<const float*>(x_scale.data_ptr()), static_cast<const uint4*>(planes.data_ptr()),
          static_cast<const uint4*>(scales.data_ptr()), static_cast<const float*>(row_scale.data_ptr()),
          lut_lo, lut_hi, M, N, K, R, sp));
    };
    if (M <= 8 && P == 3) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, std::true_type{});
    else if (M <= 8 && P == 2) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, std::true_type{});
    else if (MT == 1 && P == 3) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, std::false_type{});
    else if (MT == 2 && P == 3) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::false_type{});
    else if (MT == 1 && P == 2) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{}, std::false_type{});
    else run(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, std::false_type{});
  } else {
    bool launched = false;
    auto try_wide = [&](auto MT, auto ST, auto PTAG) {
      constexpr int mt = decltype(MT)::value, st = decltype(ST)::value, p = decltype(PTAG)::value;
      if (!launched && P == p && config == mt * 1000 + 140 + st) {
        const int bm = mt * 16, tiles = (M + bm - 1) / bm;
        TORCH_CHECK(work_buf.numel() >= static_cast<int64_t>(sp) * tiles * bm * 256 && partial.numel() >= static_cast<int64_t>(M) * sp * R);
        w3_topk::launch_wide<mt, 1, 4, st, p>(partial, work_buf, g_thresh, x, x_scale, planes, scales, row_scale,
                                              lut_lo, lut_hi, M, N, K, R, sp, stream);
        launched = true;
      }
    };
    try_wide(std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    try_wide(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    try_wide(std::integral_constant<int, 8>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 3>{});
    try_wide(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    try_wide(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    try_wide(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
    try_wide(std::integral_constant<int, 8>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    TORCH_CHECK(launched, "unknown w3_gemm_topk wide config ", config, " for P=", P);
  }

  auto out_ids = torch::empty({M, R}, x.options().dtype(at::kLong));
  torch::Tensor out_vals;
  float* vals_ptr = nullptr;
  if (return_values) { out_vals = torch::empty({M, R}, x.options().dtype(at::kFloat)); vals_ptr = out_vals.data_ptr<float>(); }
  const int64_t* rm_ptr = (row_map.has_value() && row_map->defined()) ? row_map->data_ptr<int64_t>() : nullptr;
  C10_CUDA_CHECK(launch_dependent(w3_topk::w3_topk_merge_kernel, dim3(M), dim3(256), 0, stream,
      reinterpret_cast<const uint64_t*>(partial.data_ptr()), sp, R,
      reinterpret_cast<uint32_t*>(g_thresh.data_ptr()), rm_ptr, out_ids.data_ptr<int64_t>(), vals_ptr));
  return return_values ? std::vector<torch::Tensor>{out_ids, out_vals} : std::vector<torch::Tensor>{out_ids};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("indexed_kxk_step1", &indexed_kxk_step1, "Fused indexed LM-head dot product for KxK step 1");
  m.def("indexed_kxk_batched", &indexed_kxk_batched, "Fused Tensor-Core indexed KxK LM-head logits");
  m.def("residual_add_rmsnorm", &residual_add_rmsnorm, "Fused residual add + RMSNorm + optional MXFP8 quant");
  m.def("residual_add_rmsnorm_w3", &residual_add_rmsnorm_w3, "Fused residual add + RMSNorm + W3 per-group quant");
  m.def("silu_and_mul_mxfp8", &silu_and_mul_mxfp8, "Fused SwiGLU + MXFP8 quant");
  m.def("silu_and_mul_w3", &silu_and_mul_w3, "Fused SwiGLU + W3 per-group quant");
  m.def("embed_rmsnorm", &embed_rmsnorm, "Fused embedding gather + RMSNorm + optional MXFP8 quant");
  m.def("hc_add_silu_mul", &hc_add_silu_mul, "Fused split hidden-correction bias + SwiGLU + optional MXFP8 quant");
  m.def("hc_add_residual", &hc_add_residual, "Fused split hidden-correction broadcast residual add");
  m.def("build_dfly_reuse_topk", &build_dfly_reuse_topk, "Native vectorized sparse KV top-k reuse table assembly");
  m.def("kxk_chain_walk", &kxk_chain_walk, "Single-kernel warp-parallel KxK chain walk");
  m.def("final_norm_and_hc_quant", &final_norm_and_hc_quant, "Fused final RMSNorm + step slice + HC hidden_norm (+ MXFP8)");
  m.def("pack_hc0_and_quant_w3", &pack_hc0_and_quant_w3, "Fused HC step-0 add + [c0, h_steps[1:]] pack + W3 quant + PDL");
  m.def("prep_fusion_in", &prep_fusion_in, "Fused anchor/state gather + dual RMSNorm (+ MXFP8)");
  m.def("build_fused_blocks", &build_fused_blocks, "Fused slot-0 gated residual add + mask embedding scatter");
  m.def("w3_gemm_topk", &w3_gemm_topk, "Fused 3-bit/2-bit LM-head GEMM + exact online top-R (1 <= R <= 64)",
        py::arg("x"), py::arg("x_scale"), py::arg("planes"), py::arg("scales"), py::arg("row_scale"),
        py::arg("lut"), py::arg("r"), py::arg("config"), py::arg("splits"),
        py::arg("work_buf"), py::arg("partial"), py::arg("g_thresh"),
        py::arg("row_map") = c10::nullopt, py::arg("return_values") = false);
}
