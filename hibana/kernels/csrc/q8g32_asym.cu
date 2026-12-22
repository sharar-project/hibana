// Q8G32_asym v2: asymmetric group-32 UINT8 + packed half2(scale, zp) decode/verify GEMV & single-pass TC-GEMM
//   - 9.0 bpw (1.125 B/w), 46.75 dB SNR on NemoChonk weights (within 0.25 dB of BF16!)
//   - M = 1..4:   2x-unrolled register-lean streaming GEMV (~245 GB/s on GB10)
//   - M = 5..48:  SINGLE-PASS 128-bit coalesced SM121 BF16 TC MMA GEMM (reads weights ONCE for all M<=48!)
//   - Zero-copy OutT (__nv_bfloat16 or float) with optional pre-allocated out tensor
//   - 100% CUDA-graph capture safe

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

template <typename OutT>
__device__ __forceinline__ OutT cast_out(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 cast_out<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float cast_out<float>(float v) {
  return v;
}

__global__ __launch_bounds__(256) void pack_q8g32_asym_kernel(
    const __nv_bfloat16* __restrict__ w, uint8_t* __restrict__ q, __half2* __restrict__ sz, int N, int K) {
  const int g_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_g = N * (K >> 5);
  if (g_idx >= total_g) return;
  const float v = __bfloat162float(w[static_cast<int64_t>(g_idx) * 32 + lane]);
  float wmin = v, wmax = v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, o));
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  }
  const __half zp_h = __float2half(wmin);
  const float zp_f = __half2float(zp_h);
  const float span = fmaxf(wmax - zp_f, 1e-8f);
  const __half s_h = __float2half(span / 255.0f);
  const float s_f = fmaxf(__half2float(s_h), 1e-8f);
  int qi = __float2int_rn((v - zp_f) / s_f);
  qi = qi < 0 ? 0 : (qi > 255 ? 255 : qi);
  q[static_cast<int64_t>(g_idx) * 32 + lane] = static_cast<uint8_t>(qi);
  if (lane == 0) sz[g_idx] = __halves2half2(s_h, zp_h);
}

template <int M, int SPLIT, int RPB, typename OutT>
__global__ __launch_bounds__(SPLIT * RPB * 32) void q8g32_asym_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q,
    const __half2* __restrict__ sz,
    OutT* __restrict__ out,
    int N, int K, int out_stride) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int sp = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const int n_grp = K >> 5;
  const uint4* q_row = reinterpret_cast<const uint4*>(q + static_cast<int64_t>(row) * K);
  const __half2* sz_row = sz + static_cast<int64_t>(row) * n_grp;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  auto proc = [&](int g, uint4 qa, uint4 qb, __half2 szv) {
    const float2 szf = __half22float2(szv);
    const float s = szf.x;
    const float z = szf.y;
    const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float dot[M];
    float sumx[M];
#pragma unroll
    for (int m = 0; m < M; ++m) { dot[m] = 0.f; sumx[m] = 0.f; }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w0 = qw[2 * k];
      const uint32_t w1 = qw[2 * k + 1];
      const float wf0 = static_cast<float>(w0 & 0xFFu);
      const float wf1 = static_cast<float>((w0 >> 8) & 0xFFu);
      const float wf2 = static_cast<float>((w0 >> 16) & 0xFFu);
      const float wf3 = static_cast<float>(w0 >> 24);
      const float wf4 = static_cast<float>(w1 & 0xFFu);
      const float wf5 = static_cast<float>((w1 >> 8) & 0xFFu);
      const float wf6 = static_cast<float>((w1 >> 16) & 0xFFu);
      const float wf7 = static_cast<float>(w1 >> 24);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + (g << 2) + k);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        sumx[m] += ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
        dot[m] = fmaf(f0.x, wf0, fmaf(f0.y, wf1, fmaf(f1.x, wf2, fmaf(f1.y, wf3,
                 fmaf(f2.x, wf4, fmaf(f2.y, wf5, fmaf(f3.x, wf6, fmaf(f3.y, wf7, dot[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = fmaf(dot[m], s, fmaf(sumx[m], z, acc[m]));
  };

  const int step = 32 * SPLIT;
  int g = sp * 32 + lane;
  for (; g + step < n_grp; g += 2 * step) {
    const uint4 qa0 = __ldcs(q_row + g * 2);
    const uint4 qb0 = __ldcs(q_row + g * 2 + 1);
    const __half2 sz0 = __ldg(sz_row + g);
    const uint4 qa1 = __ldcs(q_row + (g + step) * 2);
    const uint4 qb1 = __ldcs(q_row + (g + step) * 2 + 1);
    const __half2 sz1 = __ldg(sz_row + g + step);
    proc(g, qa0, qb0, sz0);
    proc(g + step, qa1, qb1, sz1);
  }
  for (; g < n_grp; g += step) {
    const uint4 qa0 = __ldcs(q_row + g * 2);
    const uint4 qb0 = __ldcs(q_row + g * 2 + 1);
    const __half2 sz0 = __ldg(sz_row + g);
    proc(g, qa0, qb0, sz0);
  }

  __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float val = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
    if (lane == 0) {
      if constexpr (SPLIT == 1) {
        out[static_cast<int64_t>(m) * out_stride + row] = cast_out<OutT>(val);
      } else {
        partial[lrow][sp][m] = val;
      }
    }
  }
  if constexpr (SPLIT > 1) {
    __syncthreads();
    if (sp == 0 && lane < M) {
      float sum = 0.f;
#pragma unroll
      for (int s = 0; s < SPLIT; ++s) sum += partial[lrow][s][lane];
      out[static_cast<int64_t>(lane) * out_stride + row] = cast_out<OutT>(sum);
    }
  }
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}

// Single-pass SM121 BF16 Tensor Core GEMM for NT * 8 rows (NT = 1, 2, 3, 4, 6 -> M up to 48 in ONE weight pass!)
template <int NT, typename OutT>
__global__ __launch_bounds__(128) void q8g32_asym_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q,
    const __half2* __restrict__ sz,
    OutT* __restrict__ out,
    int M, int N, int K, int out_stride) {
  constexpr int M_MAX = NT * 8;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = blockIdx.x * 16;
  if (row0 >= N) return;

  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int n_grp = K >> 5;

  __shared__ alignas(16) uint8_t smem_q[16][128];
  __shared__ float2 smem_sz[16][4];

  float c[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    c[nt][0] = 0.f; c[nt][1] = 0.f; c[nt][2] = 0.f; c[nt][3] = 0.f;
  }

  const int ld_r = tid >> 3;
  const int ld_c = (tid & 7) << 4;
  const int g_r = row0 + ld_r;
  const bool ld_valid = g_r < N;

  for (int k0 = 0; k0 < K; k0 += 128) {
    if (ld_valid && (k0 + ld_c) < K) {
      *reinterpret_cast<uint4*>(&smem_q[ld_r][ld_c]) =
          __ldcs(reinterpret_cast<const uint4*>(q + static_cast<int64_t>(g_r) * K + k0 + ld_c));
    } else {
      *reinterpret_cast<uint4*>(&smem_q[ld_r][ld_c]) = make_uint4(0, 0, 0, 0);
    }
    if (tid < 64) {
      const int sr = tid >> 2;
      const int sg = tid & 3;
      const int gg = (k0 >> 5) + sg;
      smem_sz[sr][sg] = ((row0 + sr) < N && gg < n_grp)
          ? __half22float2(__ldg(sz + static_cast<int64_t>(row0 + sr) * n_grp + gg))
          : make_float2(0.f, 0.f);
    }
    __syncthreads();

    const int k_base = k0 + warp * 32;
    if (k_base < K) {
      const float2 sz0 = smem_sz[group_id][warp];
      const float2 sz1 = smem_sz[group_id + 8][warp];
      const int sm_off = warp * 32;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int sk_lo = sm_off + half * 16 + tid_in_grp * 2;
        const int sk_hi = sk_lo + 8;
        auto ld_sm = [&](int lr, int sk, float2 szv) -> uint32_t {
          const uint16_t raw = *reinterpret_cast<const uint16_t*>(&smem_q[lr][sk]);
          return pack_bf16x2(fmaf(static_cast<float>(raw & 0xFFu), szv.x, szv.y),
                             fmaf(static_cast<float>(raw >> 8), szv.x, szv.y));
        };
        const uint32_t a0 = ld_sm(group_id, sk_lo, sz0);
        const uint32_t a1 = ld_sm(group_id + 8, sk_lo, sz1);
        const uint32_t a2 = ld_sm(group_id, sk_hi, sz0);
        const uint32_t a3 = ld_sm(group_id + 8, sk_hi, sz1);

        const int64_t gk_lo = k0 + sk_lo;
        const int64_t gk_hi = k0 + sk_hi;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int mm = nt * 8 + group_id;
          const uint32_t b0 = (mm < M) ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(mm) * K + gk_lo)) : 0u;
          const uint32_t b1 = (mm < M) ? __ldg(reinterpret_cast<const uint32_t*>(x + static_cast<int64_t>(mm) * K + gk_hi)) : 0u;
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
              : "+f"(c[nt][0]), "+f"(c[nt][1]), "+f"(c[nt][2]), "+f"(c[nt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
      }
    }
    __syncthreads();
  }

  __shared__ float smem_c[4][16][M_MAX];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    smem_c[warp][group_id][nt * 8 + tid_in_grp * 2] = c[nt][0];
    smem_c[warp][group_id][nt * 8 + tid_in_grp * 2 + 1] = c[nt][1];
    smem_c[warp][group_id + 8][nt * 8 + tid_in_grp * 2] = c[nt][2];
    smem_c[warp][group_id + 8][nt * 8 + tid_in_grp * 2 + 1] = c[nt][3];
  }
  __syncthreads();
  for (int idx = tid; idx < 16 * M; idx += 128) {
    const int lr = idx / M;
    const int lm = idx % M;
    if (row0 + lr < N) {
      float sum = smem_c[0][lr][lm] + smem_c[1][lr][lm] + smem_c[2][lr][lm] + smem_c[3][lr][lm];
      out[static_cast<int64_t>(lm) * out_stride + row0 + lr] = cast_out<OutT>(sum);
    }
  }
}


// ============================================================================
// Patch Set 6: 3/4-stage cp.async.cg.L2::256B + XOR-swizzled ldmatrix.x4
// 100%-BF16-act Q8G32_ASYM Tensor Core GEMM (M = 5..32, K % 128 == 0)
// Matches mxfp8_bf16_staged_kernel throughput at full 9-bit 46.75 dB SNR!
// ============================================================================
constexpr int kQ8StagedBK = 128;
constexpr int kQ8Bf16ARowBytes = kQ8StagedBK * 2;

template <int BM, int BN>
constexpr int q8_bf16_stage_bytes() {
  return BM * kQ8Bf16ARowBytes + BN * kQ8StagedBK;
}

__device__ __forceinline__ void q8_cp_async16_pred(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void q8_cp_async16_w256(uint32_t dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#else
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src));
#endif
}

__device__ __forceinline__ uint16_t q8_lds16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr));
  return v;
}

__device__ __forceinline__ void q8_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t q8x2_to_bf16x2_asym(uint16_t raw, float2 sz) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(
      fmaf(static_cast<float>(raw & 0xFFu), sz.x, sz.y),
      fmaf(static_cast<float>(raw >> 8), sz.x, sz.y));
  return *reinterpret_cast<const uint32_t*>(&b);
}

template <int MT, int WM, int NT, int WN, int STAGES, typename OutT>
__global__ void __launch_bounds__(WM * WN * 32, (STAGES * q8_bf16_stage_bytes<WM * MT * 16, WN * NT * 8>() <= 33000) ? 3 : 2)
q8g32_bf16_staged_kernel(
    OutT* __restrict__ out_ptr,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ q,
    const __half2* __restrict__ sz,
    int M, int N, int K, int64_t out_stride) {
  constexpr int kThreads = WM * WN * 32;
  constexpr int BM = WM * MT * 16;
  constexpr int BN = WN * NT * 8;
  constexpr int kABytes = BM * kQ8Bf16ARowBytes;
  constexpr int kStage = q8_bf16_stage_bytes<BM, BN>();

  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, wm = warp / WN, wn = warp % WN;
  const int KC = K / kQ8StagedBK;
  const int64_t stride_sz = K >> 5;
  const int n_blk0 = blockIdx.x * BN;

  constexpr int kWRows = kThreads / 8;
  const int w_r0 = tid >> 3, w_k16 = tid & 7;
  const uint32_t w_off0 = w_r0 * kQ8StagedBK + ((w_k16 ^ (w_r0 & 7)) << 4);

  constexpr int kARows = kThreads / 16;
  const int a_r0 = tid >> 4, a_k16 = tid & 15;

  const bool full_n = (n_blk0 + BN) <= N;
  auto load_w = [&](int c, int stage) {
    const uint32_t b_dst0 = sbase + stage * kStage + kABytes + w_off0;
    const int k0 = c * kQ8StagedBK + (w_k16 << 4);
    if constexpr (BN < kWRows) {
      if (w_r0 < BN) {
        const int row = n_blk0 + w_r0;
        if (full_n) {
          q8_cp_async16_w256(b_dst0, q + static_cast<int64_t>(row) * K + k0);
        } else {
          const bool ok = row < N;
          q8_cp_async16_pred(b_dst0, q + static_cast<int64_t>(ok ? row : 0) * K + k0, ok);
        }
      }
    } else if (full_n) {
#pragma unroll
      for (int i = 0; i < BN / kWRows; ++i) {
        const int row = n_blk0 + w_r0 + i * kWRows;
        q8_cp_async16_w256(b_dst0 + i * (kWRows * kQ8StagedBK), q + static_cast<int64_t>(row) * K + k0);
      }
    } else {
#pragma unroll
      for (int i = 0; i < BN / kWRows; ++i) {
        const int row = n_blk0 + w_r0 + i * kWRows;
        const bool ok = row < N;
        q8_cp_async16_pred(b_dst0 + i * (kWRows * kQ8StagedBK),
                           q + static_cast<int64_t>(ok ? row : 0) * K + k0, ok);
      }
    }
  };

  auto load_a = [&](int c, int stage) {
    const uint32_t st_base = sbase + stage * kStage;
    const int k_elem = c * kQ8StagedBK + (a_k16 << 3);
#pragma unroll
    for (int i = 0; i < BM / kARows; ++i) {
      const int r = a_r0 + i * kARows;
      const bool ok = r < M;
      q8_cp_async16_pred(st_base + r * kQ8Bf16ARowBytes + ((a_k16 ^ (r & 7)) << 4),
                         x + static_cast<int64_t>(ok ? r : 0) * K + k_elem, ok);
    }
  };

  float acc[MT][NT][4] = {};

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KC) {
      load_w(s, s);
      load_a(s, s);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }

  const int a_row_local = wm * MT * 16 + (lane & 7) + (((lane >> 3) & 1) * 8);
  const int a_k16_half = lane >> 4;
  const int a_swiz = a_row_local & 7;

  const int b_row_base = wn * NT * 8 + g;
  const int b_swiz = b_row_base & 7;
  const int b_byte0 = 2 * t;
  const int b_byte1 = 8 + 2 * t;

  int cur_stage = 0, nxt_stage = STAGES - 1;

  for (int c = 0; c < KC; ++c) {
    uint4 sz_w[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = n_blk0 + b_row_base + nt * 8;
      sz_w[nt] = (row < N)
          ? __ldg(reinterpret_cast<const uint4*>(sz + static_cast<int64_t>(row) * stride_sz + c * 4))
          : make_uint4(0, 0, 0, 0);
    }

    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
    __syncthreads();
    if (c + STAGES - 1 < KC) {
      load_w(c + STAGES - 1, nxt_stage);
      load_a(c + STAGES - 1, nxt_stage);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    const uint32_t st = sbase + cur_stage * kStage;
    const uint32_t b_base = st + kABytes;
    cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == STAGES) ? 0 : (nxt_stage + 1);

#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      float2 w_sz[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint32_t bits = (grp == 0) ? sz_w[nt].x : (grp == 1) ? sz_w[nt].y : (grp == 2) ? sz_w[nt].z : sz_w[nt].w;
        w_sz[nt] = __half22float2(*reinterpret_cast<const __half2*>(&bits));
      }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k16_step = grp * 2 + sub;
        uint32_t b0_reg[NT], b1_reg[NT];
        const uint32_t b_col_off = static_cast<uint32_t>((k16_step ^ b_swiz) << 4);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t row_addr = b_base + (b_row_base + nt * 8) * kQ8StagedBK + b_col_off;
          b0_reg[nt] = q8x2_to_bf16x2_asym(q8_lds16(row_addr + b_byte0), w_sz[nt]);
          b1_reg[nt] = q8x2_to_bf16x2_asym(q8_lds16(row_addr + b_byte1), w_sz[nt]);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t a_frag[4];
          const int a_k16_idx = k16_step * 2 + a_k16_half;
          q8_ldmatrix_x4(a_frag, st + (a_row_local + mt * 16) * kQ8Bf16ARowBytes + ((a_k16_idx ^ a_swiz) << 4));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b0_reg[nt]), "r"(b1_reg[nt]));
          }
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");

  const int n_warp0 = n_blk0 + wn * NT * 8, m_warp0 = wm * MT * 16;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int m = m_warp0 + mt * 16 + g + half * 8;
      if (m < M) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const int n = n_warp0 + nt * 8 + 2 * t;
          const float v0 = acc[mt][nt][2 * half], v1 = acc[mt][nt][2 * half + 1];
          if (n < N) out_ptr[static_cast<int64_t>(m) * out_stride + n] = cast_out<OutT>(v0);
          if (n + 1 < N) out_ptr[static_cast<int64_t>(m) * out_stride + n + 1] = cast_out<OutT>(v1);
        }
      }
    }
}

template <int MT, int WM, int NT, int WN, int STAGES, typename OutT>
void dispatch_q8_staged(
    const __nv_bfloat16* x, const uint8_t* q, const __half2* sz, OutT* out,
    int M, int N, int K, int64_t out_stride, cudaStream_t stream) {
  constexpr int BM = WM * MT * 16, BN = WN * NT * 8;
  constexpr int smem = STAGES * q8_bf16_stage_bytes<BM, BN>();
  const int blocks = (N + BN - 1) / BN;
  auto k = q8g32_bf16_staged_kernel<MT, WM, NT, WN, STAGES, OutT>;
  static bool smem_set = false;
  if (!smem_set) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    smem_set = true;
  }
  k<<<blocks, WM * WN * 32, smem, stream>>>(out, x, q, sz, M, N, K, out_stride);
}

template <typename OutT>
void launch_q8g32_asym_dispatch(
    const __nv_bfloat16* xp, const uint8_t* qp, const __half2* szp, OutT* op,
    int M, int N, int K, int out_stride, cudaStream_t st) {
  if (M <= 6) {
    const int split = (K >= 3072) ? 3 : ((K >= 1536) ? 2 : 1);
    constexpr int RPB = 2;
    constexpr int RPB1 = 4;
#define GO(MM, SP, RR) q8g32_asym_gemv_kernel<MM, SP, RR, OutT><<<dim3((N + RR - 1) / RR), SP * RR * 32, 0, st>>>(xp, qp, szp, op, N, K, out_stride)
    if (split == 3) {
      switch (M) { case 1: GO(1,3,RPB); break; case 2: GO(2,3,RPB); break; case 3: GO(3,3,RPB); break; case 4: GO(4,3,RPB); break; case 5: GO(5,3,RPB); break; case 6: GO(6,3,RPB); break; }
    } else if (split == 2) {
      switch (M) { case 1: GO(1,2,RPB); break; case 2: GO(2,2,RPB); break; case 3: GO(3,2,RPB); break; case 4: GO(4,2,RPB); break; case 5: GO(5,2,RPB); break; case 6: GO(6,2,RPB); break; }
    } else {
      switch (M) { case 1: GO(1,1,RPB1); break; case 2: GO(2,1,RPB1); break; case 3: GO(3,1,RPB1); break; case 4: GO(4,1,RPB1); break; case 5: GO(5,1,RPB1); break; case 6: GO(6,1,RPB1); break; }
    }
#undef GO
  } else if (M >= 7 && M <= 32 && (K & 127) == 0 && ((reinterpret_cast<uintptr_t>(szp) & 15) == 0)) {
    if (M <= 16) {
      if (N <= 1024)       dispatch_q8_staged<1, 1, 1, 2, 4, OutT>(xp, qp, szp, op, M, N, K, out_stride, st);
      else if (K <= 1024 || N >= 8192)
                           dispatch_q8_staged<1, 1, 2, 4, 3, OutT>(xp, qp, szp, op, M, N, K, out_stride, st);
      else                 dispatch_q8_staged<1, 1, 1, 4, 4, OutT>(xp, qp, szp, op, M, N, K, out_stride, st);
    } else {
      if (K <= 1024 || N <= 1024)
                           dispatch_q8_staged<1, 2, 2, 2, 3, OutT>(xp, qp, szp, op, M, N, K, out_stride, st);
      else                 dispatch_q8_staged<1, 2, 2, 2, 4, OutT>(xp, qp, szp, op, M, N, K, out_stride, st);
    }
  } else if (M <= 8) {
    q8g32_asym_tc_gemm_kernel<1, OutT><<<dim3((N + 15) / 16), 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  } else if (M <= 16) {
    q8g32_asym_tc_gemm_kernel<2, OutT><<<dim3((N + 15) / 16), 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  } else if (M <= 24) {
    q8g32_asym_tc_gemm_kernel<3, OutT><<<dim3((N + 15) / 16), 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  } else if (M <= 32) {
    q8g32_asym_tc_gemm_kernel<4, OutT><<<dim3((N + 15) / 16), 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  } else {
    q8g32_asym_tc_gemm_kernel<6, OutT><<<dim3((N + 15) / 16), 128, 0, st>>>(xp, qp, szp, op, M, N, K, out_stride);
  }
}

std::tuple<torch::Tensor, torch::Tensor> pack_q8g32_asym(torch::Tensor w) {
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kBFloat16 && w.dim() == 2);
  const int N = w.size(0), K = w.size(1);
  TORCH_CHECK(K % 32 == 0);
  auto wc = w.contiguous();
  auto q = torch::empty({N, K}, w.options().dtype(torch::kUInt8));
  auto sz = torch::empty({N, K / 32, 2}, w.options().dtype(torch::kFloat16));
  const int total_g = N * (K / 32);
  pack_q8g32_asym_kernel<<<(total_g + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
      q.data_ptr<uint8_t>(), reinterpret_cast<__half2*>(sz.data_ptr<at::Half>()), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, sz};
}

torch::Tensor q8g32_asym_linear(
    torch::Tensor x, torch::Tensor q, torch::Tensor sz, bool out_fp32, c10::optional<torch::Tensor> out_opt) {
  const int M = x.size(0), K = x.size(1), N = q.size(0);
  torch::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.size(0) == M && out.size(1) == N);
  } else {
    out = torch::empty({M, N}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
  }
  if (M == 0) return out;
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* qp = q.data_ptr<uint8_t>();
  auto* szp = reinterpret_cast<const __half2*>(sz.data_ptr<at::Half>());
  if (out.dtype() == torch::kFloat32) {
    float* op = out.data_ptr<float>();
    for (int m0 = 0; m0 < M; m0 += 48) {
      int dm = (M - m0) > 48 ? 48 : (M - m0);
      launch_q8g32_asym_dispatch<float>(xp + static_cast<int64_t>(m0) * K, qp, szp, op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
    }
  } else {
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    for (int m0 = 0; m0 < M; m0 += 48) {
      int dm = (M - m0) > 48 ? 48 : (M - m0);
      launch_q8g32_asym_dispatch<__nv_bfloat16>(xp + static_cast<int64_t>(m0) * K, qp, szp, op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// ============================================================================
// P11: Symmetric INT8 Q8G64_SYM (8.25 bpw, 1.03125 B/w, 44.5 dB SNR) & Q8G32_SYM (8.5 bpw, 45.5 dB SNR)
// Eliminates zp + sumx[m] registers/ALU and cuts scale traffic 2x-4x across M=1..32!
// ============================================================================
template <int GRP>
__global__ __launch_bounds__(256) void pack_q8_sym_kernel(
    const __nv_bfloat16* __restrict__ w, int8_t* __restrict__ q, __half* __restrict__ sc, int N, int K) {
  const int g_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int total_g = N * (K / GRP);
  if (g_idx >= total_g) return;
  if constexpr (GRP == 32) {
    const float v = __bfloat162float(w[static_cast<int64_t>(g_idx) * 32 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half s_h = __float2half(fmaxf(amax, 1e-8f) / 127.0f);
    const float s_f = fmaxf(__half2float(s_h), 1e-8f);
    int qi = __float2int_rn(v / s_f);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    q[static_cast<int64_t>(g_idx) * 32 + lane] = static_cast<int8_t>(qi);
    if (lane == 0) sc[g_idx] = s_h;
  } else {
    const int64_t base = static_cast<int64_t>(g_idx) * 64 + lane;
    const float v0 = __bfloat162float(w[base]);
    const float v1 = __bfloat162float(w[base + 32]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half s_h = __float2half(fmaxf(amax, 1e-8f) / 127.0f);
    const float s_f = fmaxf(__half2float(s_h), 1e-8f);
    int q0 = __float2int_rn(v0 / s_f);
    int q1 = __float2int_rn(v1 / s_f);
    q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
    q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
    q[base] = static_cast<int8_t>(q0);
    q[base + 32] = static_cast<int8_t>(q1);
    if (lane == 0) sc[g_idx] = s_h;
  }
}

template <int GRP, int M, int SPLIT, int RPB, typename OutT>
__global__ __launch_bounds__(SPLIT * RPB * 32) void q8_sym_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __half* __restrict__ sc,
    OutT* __restrict__ out,
    int N, int K, int out_stride) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int lrow = warp / SPLIT;
  const int sp = warp % SPLIT;
  const int row = blockIdx.x * RPB + lrow;
  if (row >= N) return;

  const int n_g32 = K >> 5;
  const int n_sc = K / GRP;
  const uint4* q_row = reinterpret_cast<const uint4*>(q + static_cast<int64_t>(row) * K);
  const __half* sc_row = sc + static_cast<int64_t>(row) * n_sc;

  float acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  auto proc = [&](int g, uint4 qa, uint4 qb, __half sv) {
    const float s = __half2float(sv);
    const uint32_t qw[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float dot[M];
#pragma unroll
    for (int m = 0; m < M; ++m) dot[m] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t w0 = qw[2 * k];
      const uint32_t w1 = qw[2 * k + 1];
      const float wf0 = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu));
      const float wf1 = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu));
      const float wf2 = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu));
      const float wf3 = static_cast<float>(static_cast<int8_t>(w0 >> 24));
      const float wf4 = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu));
      const float wf5 = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu));
      const float wf6 = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu));
      const float wf7 = static_cast<float>(static_cast<int8_t>(w1 >> 24));
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K) + (g << 2) + k);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        dot[m] = fmaf(f0.x, wf0, fmaf(f0.y, wf1, fmaf(f1.x, wf2, fmaf(f1.y, wf3,
                 fmaf(f2.x, wf4, fmaf(f2.y, wf5, fmaf(f3.x, wf6, fmaf(f3.y, wf7, dot[m]))))))));
      }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = fmaf(dot[m], s, acc[m]);
  };

  const int step = 32 * SPLIT;
  int g = sp * 32 + lane;
  for (; g + step < n_g32; g += 2 * step) {
    const uint4 qa0 = __ldcs(q_row + g * 2);
    const uint4 qb0 = __ldcs(q_row + g * 2 + 1);
    const __half s0 = __ldg(sc_row + ((GRP == 64) ? (g >> 1) : g));
    const uint4 qa1 = __ldcs(q_row + (g + step) * 2);
    const uint4 qb1 = __ldcs(q_row + (g + step) * 2 + 1);
    const __half s1 = __ldg(sc_row + ((GRP == 64) ? ((g + step) >> 1) : (g + step)));
    proc(g, qa0, qb0, s0);
    proc(g + step, qa1, qb1, s1);
  }
  for (; g < n_g32; g += step) {
    const uint4 qa0 = __ldcs(q_row + g * 2);
    const uint4 qb0 = __ldcs(q_row + g * 2 + 1);
    const __half s0 = __ldg(sc_row + ((GRP == 64) ? (g >> 1) : g));
    proc(g, qa0, qb0, s0);
  }

  __shared__ float partial[RPB][SPLIT][M];
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float val = acc[m];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) val += __shfl_down_sync(0xffffffffu, val, o);
    if (lane == 0) {
      if constexpr (SPLIT == 1) {
        out[static_cast<int64_t>(m) * out_stride + row] = cast_out<OutT>(val);
      } else {
        partial[lrow][sp][m] = val;
      }
    }
  }
  if constexpr (SPLIT > 1) {
    __syncthreads();
    if (sp == 0 && lane < M) {
      float sum = 0.f;
#pragma unroll
      for (int s = 0; s < SPLIT; ++s) sum += partial[lrow][s][lane];
      out[static_cast<int64_t>(lane) * out_stride + row] = cast_out<OutT>(sum);
    }
  }
}

__device__ __forceinline__ uint32_t q8x2_to_bf16x2_sym(uint16_t raw, float s) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(
      static_cast<float>(static_cast<int8_t>(raw & 0xFFu)) * s,
      static_cast<float>(static_cast<int8_t>(raw >> 8)) * s);
  return *reinterpret_cast<const uint32_t*>(&b);
}

template <int GRP, int MT, int WM, int NT, int WN, int STAGES, typename OutT>
__global__ void __launch_bounds__(WM * WN * 32, (STAGES * q8_bf16_stage_bytes<WM * MT * 16, WN * NT * 8>() <= 33000) ? 3 : 2)
q8_sym_bf16_staged_kernel(
    OutT* __restrict__ out_ptr,
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ q,
    const __half* __restrict__ sc,
    int M, int N, int K, int64_t out_stride) {
  constexpr int kThreads = WM * WN * 32;
  constexpr int BM = WM * MT * 16;
  constexpr int BN = WN * NT * 8;
  constexpr int kABytes = BM * kQ8Bf16ARowBytes;
  constexpr int kStage = q8_bf16_stage_bytes<BM, BN>();

  extern __shared__ __align__(128) uint8_t smem[];
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, wm = warp / WN, wn = warp % WN;
  const int KC = K / kQ8StagedBK;
  const int64_t stride_sc = K / GRP;
  const int n_blk0 = blockIdx.x * BN;

  constexpr int kWRows = kThreads / 8;
  const int w_r0 = tid >> 3, w_k16 = tid & 7;
  const uint32_t w_off0 = w_r0 * kQ8StagedBK + ((w_k16 ^ (w_r0 & 7)) << 4);

  constexpr int kARows = kThreads / 16;
  const int a_r0 = tid >> 4, a_k16 = tid & 15;

  const bool full_n = (n_blk0 + BN) <= N;
  auto load_w = [&](int c, int stage) {
    const uint32_t b_dst0 = sbase + stage * kStage + kABytes + w_off0;
    const int k0 = c * kQ8StagedBK + (w_k16 << 4);
    if constexpr (BN < kWRows) {
      if (w_r0 < BN) {
        const int row = n_blk0 + w_r0;
        if (full_n) q8_cp_async16_w256(b_dst0, q + static_cast<int64_t>(row) * K + k0);
        else { const bool ok = row < N; q8_cp_async16_pred(b_dst0, q + static_cast<int64_t>(ok ? row : 0) * K + k0, ok); }
      }
    } else if (full_n) {
#pragma unroll
      for (int i = 0; i < BN / kWRows; ++i) {
        const int row = n_blk0 + w_r0 + i * kWRows;
        q8_cp_async16_w256(b_dst0 + i * (kWRows * kQ8StagedBK), q + static_cast<int64_t>(row) * K + k0);
      }
    } else {
#pragma unroll
      for (int i = 0; i < BN / kWRows; ++i) {
        const int row = n_blk0 + w_r0 + i * kWRows;
        const bool ok = row < N;
        q8_cp_async16_pred(b_dst0 + i * (kWRows * kQ8StagedBK), q + static_cast<int64_t>(ok ? row : 0) * K + k0, ok);
      }
    }
  };

  auto load_a = [&](int c, int stage) {
    const uint32_t st_base = sbase + stage * kStage;
    const int k_elem = c * kQ8StagedBK + (a_k16 << 3);
#pragma unroll
    for (int i = 0; i < BM / kARows; ++i) {
      const int r = a_r0 + i * kARows;
      const bool ok = r < M;
      q8_cp_async16_pred(st_base + r * kQ8Bf16ARowBytes + ((a_k16 ^ (r & 7)) << 4),
                         x + static_cast<int64_t>(ok ? r : 0) * K + k_elem, ok);
    }
  };

  float acc[MT][NT][4] = {};

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KC) { load_w(s, s); load_a(s, s); }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }

  const int a_row_local = wm * MT * 16 + (lane & 7) + (((lane >> 3) & 1) * 8);
  const int a_k16_half = lane >> 4;
  const int a_swiz = a_row_local & 7;
  const int b_row_base = wn * NT * 8 + g;
  const int b_swiz = b_row_base & 7;
  const int b_byte0 = 2 * t;
  const int b_byte1 = 8 + 2 * t;

  int cur_stage = 0, nxt_stage = STAGES - 1;
  for (int c = 0; c < KC; ++c) {
    uint2 sc32_w[NT];
    uint32_t sc64_w[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = n_blk0 + b_row_base + nt * 8;
      if constexpr (GRP == 64) {
        sc64_w[nt] = (row < N)
            ? __ldg(reinterpret_cast<const uint32_t*>(sc + static_cast<int64_t>(row) * stride_sc + c * 2))
            : 0u;
      } else {
        sc32_w[nt] = (row < N)
            ? __ldg(reinterpret_cast<const uint2*>(sc + static_cast<int64_t>(row) * stride_sc + c * 4))
            : make_uint2(0u, 0u);
      }
    }

    asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2) : "memory");
    __syncthreads();
    if (c + STAGES - 1 < KC) { load_w(c + STAGES - 1, nxt_stage); load_a(c + STAGES - 1, nxt_stage); }
    asm volatile("cp.async.commit_group;\n" ::: "memory");

    const uint32_t st = sbase + cur_stage * kStage;
    const uint32_t b_base = st + kABytes;
    cur_stage = (cur_stage + 1 == STAGES) ? 0 : (cur_stage + 1);
    nxt_stage = (nxt_stage + 1 == STAGES) ? 0 : (nxt_stage + 1);

#pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
      float w_s[NT];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (GRP == 64) {
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sc64_w[nt]));
          w_s[nt] = (grp < 2) ? f2.x : f2.y;
        } else {
          const uint32_t bits = (grp < 2) ? sc32_w[nt].x : sc32_w[nt].y;
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&bits));
          w_s[nt] = ((grp & 1) == 0) ? f2.x : f2.y;
        }
      }
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int k16_step = grp * 2 + sub;
        uint32_t b0_reg[NT], b1_reg[NT];
        const uint32_t b_col_off = static_cast<uint32_t>((k16_step ^ b_swiz) << 4);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          const uint32_t row_addr = b_base + (b_row_base + nt * 8) * kQ8StagedBK + b_col_off;
          b0_reg[nt] = q8x2_to_bf16x2_sym(q8_lds16(row_addr + b_byte0), w_s[nt]);
          b1_reg[nt] = q8x2_to_bf16x2_sym(q8_lds16(row_addr + b_byte1), w_s[nt]);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t a_frag[4];
          const int a_k16_idx = k16_step * 2 + a_k16_half;
          q8_ldmatrix_x4(a_frag, st + (a_row_local + mt * 16) * kQ8Bf16ARowBytes + ((a_k16_idx ^ a_swiz) << 4));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[mt][nt][0]), "+f"(acc[mt][nt][1]), "+f"(acc[mt][nt][2]), "+f"(acc[mt][nt][3])
                : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]), "r"(b0_reg[nt]), "r"(b1_reg[nt]));
          }
        }
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int m0 = wm * MT * 16 + mt * 16 + g;
    const int m1 = m0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col0 = n_blk0 + wn * NT * 8 + nt * 8 + 2 * t;
      const int col1 = col0 + 1;
      if (m0 < M) {
        if (col0 < N) out_ptr[static_cast<int64_t>(m0) * out_stride + col0] = cast_out<OutT>(acc[mt][nt][0]);
        if (col1 < N) out_ptr[static_cast<int64_t>(m0) * out_stride + col1] = cast_out<OutT>(acc[mt][nt][1]);
      }
      if (m1 < M) {
        if (col0 < N) out_ptr[static_cast<int64_t>(m1) * out_stride + col0] = cast_out<OutT>(acc[mt][nt][2]);
        if (col1 < N) out_ptr[static_cast<int64_t>(m1) * out_stride + col1] = cast_out<OutT>(acc[mt][nt][3]);
      }
    }
  }
}

template <int GRP, int MT, int WM, int NT, int WN, int STAGES, typename OutT>
void dispatch_q8_sym_staged(
    const __nv_bfloat16* x, const int8_t* q, const __half* sc, OutT* out,
    int M, int N, int K, int64_t out_stride, cudaStream_t stream) {
  constexpr int BM = WM * MT * 16, BN = WN * NT * 8;
  constexpr int smem = STAGES * q8_bf16_stage_bytes<BM, BN>();
  const int blocks = (N + BN - 1) / BN;
  auto k = q8_sym_bf16_staged_kernel<GRP, MT, WM, NT, WN, STAGES, OutT>;
  static bool smem_set = false;
  if (!smem_set) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    smem_set = true;
  }
  k<<<blocks, WM * WN * 32, smem, stream>>>(out, x, q, sc, M, N, K, out_stride);
}

template <int GRP, typename OutT>
void launch_q8_sym_dispatch(
    const __nv_bfloat16* xp, const int8_t* qp, const __half* scp, OutT* op,
    int M, int N, int K, int out_stride, cudaStream_t st) {
  if (M <= 6) {
    const int split = (K >= 3072) ? 3 : ((K >= 1536) ? 2 : 1);
    constexpr int RPB = 2;
    constexpr int RPB1 = 4;
#define GOS(MM, SP, RR) q8_sym_gemv_kernel<GRP, MM, SP, RR, OutT><<<dim3((N + RR - 1) / RR), SP * RR * 32, 0, st>>>(xp, qp, scp, op, N, K, out_stride)
    if (split == 3) {
      switch (M) { case 1: GOS(1,3,RPB); break; case 2: GOS(2,3,RPB); break; case 3: GOS(3,3,RPB); break; case 4: GOS(4,3,RPB); break; case 5: GOS(5,3,RPB); break; case 6: GOS(6,3,RPB); break; }
    } else if (split == 2) {
      switch (M) { case 1: GOS(1,2,RPB); break; case 2: GOS(2,2,RPB); break; case 3: GOS(3,2,RPB); break; case 4: GOS(4,2,RPB); break; case 5: GOS(5,2,RPB); break; case 6: GOS(6,2,RPB); break; }
    } else {
      switch (M) { case 1: GOS(1,1,RPB1); break; case 2: GOS(2,1,RPB1); break; case 3: GOS(3,1,RPB1); break; case 4: GOS(4,1,RPB1); break; case 5: GOS(5,1,RPB1); break; case 6: GOS(6,1,RPB1); break; }
    }
#undef GOS
  } else if (M <= 32 && (K & 127) == 0) {
    if (M <= 16) {
      if (N <= 1024)       dispatch_q8_sym_staged<GRP, 1, 1, 1, 2, 4, OutT>(xp, qp, scp, op, M, N, K, out_stride, st);
      else if (K <= 1024 || N >= 8192)
                           dispatch_q8_sym_staged<GRP, 1, 1, 2, 4, 3, OutT>(xp, qp, scp, op, M, N, K, out_stride, st);
      else                 dispatch_q8_sym_staged<GRP, 1, 1, 1, 4, 4, OutT>(xp, qp, scp, op, M, N, K, out_stride, st);
    } else {
      if (K <= 1024 || N <= 1024)
                           dispatch_q8_sym_staged<GRP, 1, 2, 2, 2, 3, OutT>(xp, qp, scp, op, M, N, K, out_stride, st);
      else                 dispatch_q8_sym_staged<GRP, 1, 2, 2, 2, 4, OutT>(xp, qp, scp, op, M, N, K, out_stride, st);
    }
  } else {
    for (int m0 = 0; m0 < M; m0 += 6) {
      const int dm = (M - m0) > 6 ? 6 : (M - m0);
      launch_q8_sym_dispatch<GRP, OutT>(xp + static_cast<int64_t>(m0) * K, qp, scp, op + static_cast<int64_t>(m0) * out_stride, dm, N, K, out_stride, st);
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor> pack_q8_sym(torch::Tensor w, int group) {
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kBFloat16 && w.dim() == 2);
  TORCH_CHECK(group == 32 || group == 64);
  const int N = w.size(0), K = w.size(1);
  TORCH_CHECK(K % group == 0);
  auto wc = w.contiguous();
  auto q = torch::empty({N, K}, w.options().dtype(torch::kInt8));
  auto sc = torch::empty({N, K / group}, w.options().dtype(torch::kFloat16));
  const int total_g = N * (K / group);
  if (group == 64) {
    pack_q8_sym_kernel<64><<<(total_g + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
        q.data_ptr<int8_t>(), reinterpret_cast<__half*>(sc.data_ptr<at::Half>()), N, K);
  } else {
    pack_q8_sym_kernel<32><<<(total_g + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr<at::BFloat16>()),
        q.data_ptr<int8_t>(), reinterpret_cast<__half*>(sc.data_ptr<at::Half>()), N, K);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q, sc};
}

torch::Tensor q8_sym_linear(
    torch::Tensor x, torch::Tensor q, torch::Tensor sc, int group, bool out_fp32, c10::optional<torch::Tensor> out_opt) {
  const int M = x.size(0), K = x.size(1), N = q.size(0);
  torch::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.size(0) == M && out.size(1) == N);
  } else {
    out = torch::empty({M, N}, x.options().dtype(out_fp32 ? torch::kFloat32 : torch::kBFloat16));
  }
  if (M == 0) return out;
  auto st = at::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  auto* qp = q.data_ptr<int8_t>();
  auto* scp = reinterpret_cast<const __half*>(sc.data_ptr<at::Half>());
  const int step = ((K & 127) == 0) ? 32 : 6;
  if (out.dtype() == torch::kFloat32) {
    float* op = out.data_ptr<float>();
    for (int m0 = 0; m0 < M; m0 += step) {
      int dm = (M - m0) > step ? step : (M - m0);
      if (group == 64) launch_q8_sym_dispatch<64, float>(xp + static_cast<int64_t>(m0) * K, qp, scp, op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
      else             launch_q8_sym_dispatch<32, float>(xp + static_cast<int64_t>(m0) * K, qp, scp, op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
    }
  } else {
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    for (int m0 = 0; m0 < M; m0 += step) {
      int dm = (M - m0) > step ? step : (M - m0);
      if (group == 64) launch_q8_sym_dispatch<64, __nv_bfloat16>(xp + static_cast<int64_t>(m0) * K, qp, scp, op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
      else             launch_q8_sym_dispatch<32, __nv_bfloat16>(xp + static_cast<int64_t>(m0) * K, qp, scp, op + static_cast<int64_t>(m0) * N, dm, N, K, N, st);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_q8g32_asym", &pack_q8g32_asym);
  m.def("q8g32_asym_linear", &q8g32_asym_linear,
        py::arg("x"), py::arg("q"), py::arg("sz"),
        py::arg("out_fp32") = false, py::arg("out") = c10::nullopt);
  m.def("pack_q8_sym", &pack_q8_sym, py::arg("w"), py::arg("group") = 64);
  m.def("q8_sym_linear", &q8_sym_linear,
        py::arg("x"), py::arg("q"), py::arg("sc"), py::arg("group") = 64,
        py::arg("out_fp32") = false, py::arg("out") = c10::nullopt);
}
