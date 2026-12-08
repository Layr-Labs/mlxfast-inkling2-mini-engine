import Foundation
import MLX
import MLXLMCommon
import MLXNN

// Port of the Inkling 2 DSpark drafter (`mtp.safetensors`): an anchor plus
// mask block runs through a small dense transformer whose attention reads K/V
// built from mixed target features, then a recurrent (`rnn_hidden`) Markov
// head proposes the block's tokens one by one. Numerics follow the vLLM and
// sglang ports: fp32 math, one bf16 rounding where their kernels round.

/// fp32 RMSNorm with one rounding by the caller (MLX's fused kernel rounds
/// `x * rms` to the input type before the weight multiply).
@inline(__always)
func inkling2DSparkRMS(_ x: MLXArray, _ weight: MLXArray, eps: Float) -> MLXArray {
    MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps)
}

enum Inkling2DSparkKernels {
    static let kernelHeader =
        Inkling2Kernels.header + """
        inline uint dspark_pk2(float a, float b) {
          return uint(as_type<ushort>(static_cast<bfloat16_t>(a)))
               | (uint(as_type<ushort>(static_cast<bfloat16_t>(b))) << 16);
        }
        inline float2 dspark_ld2(const device bfloat16_t* p) {
          const uint u = *((const device uint*)p);
          return float2(as_type<float>(u << 16), as_type<float>(u & 0xFFFF0000u));
        }
        inline float4 dspark_ld4(const device bfloat16_t* p) {
          const uint2 u = *((const device uint2*)p);
          return float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xFFFF0000u),
                        as_type<float>(u.y << 16), as_type<float>(u.y & 0xFFFF0000u));
        }
        """

    static let embedBlockRMSKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_embed_rms",
        inputNames: ["anchor", "maskEmbed", "weight", "epsIn"],
        outputNames: ["xOut", "hOut"],
        source: """
        const uint tid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
        const uint lane = tid & 31u, sg = tid >> 5u, col = tid * 8u;
        const device bfloat16_t* src = (row == 0u) ? (anchor + col) : (maskEmbed + col);
        const size_t doff = size_t(row) * 2304u + col;
        *((device uint4*)(xOut + doff)) = *((const device uint4*)src);
        ink2_v8 v = ink2_load8(src);
        float ss = simd_sum(dot(v.lo, v.lo) + dot(v.hi, v.hi));
        threadgroup float tg[9];
        if (lane == 0u) tg[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = tg[0]+tg[1]+tg[2]+tg[3]+tg[4]+tg[5]+tg[6]+tg[7]+tg[8];
        float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + epsIn[0]);
        ink2_v8 w = ink2_load8(weight + col);
        float4 o0 = (v.lo * inv) * w.lo, o1 = (v.hi * inv) * w.hi;
        *((device uint4*)(hOut + doff)) = uint4(
          dspark_pk2(o0.x, o0.y), dspark_pk2(o0.z, o0.w),
          dspark_pk2(o1.x, o1.y), dspark_pk2(o1.z, o1.w));
        """,
        header: kernelHeader)

    static let addNormKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_add_rms",
        inputNames: ["x", "residual", "weight", "epsIn"],
        outputNames: ["normed", "sumOut"],
        source: """
        const uint tid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
        const uint lane = tid & 31u, sg = tid >> 5u, col = tid * 8u;
        const size_t off = size_t(row) * 2304u + col;
        ink2_v8 xv = ink2_load8(x + off), rv = ink2_load8(residual + off);
        float4 s0 = rv.lo + xv.lo, s1 = rv.hi + xv.hi;
        *((device uint4*)(sumOut + off)) = uint4(
          dspark_pk2(s0.x, s0.y), dspark_pk2(s0.z, s0.w),
          dspark_pk2(s1.x, s1.y), dspark_pk2(s1.z, s1.w));
        float ss = simd_sum(dot(s0, s0) + dot(s1, s1));
        threadgroup float tg[9];
        if (lane == 0u) tg[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = tg[0]+tg[1]+tg[2]+tg[3]+tg[4]+tg[5]+tg[6]+tg[7]+tg[8];
        float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + epsIn[0]);
        ink2_v8 w = ink2_load8(weight + col);
        float4 o0 = (s0 * inv) * w.lo, o1 = (s1 * inv) * w.hi;
        *((device uint4*)(normed + off)) = uint4(
          dspark_pk2(o0.x, o0.y), dspark_pk2(o0.z, o0.w),
          dspark_pk2(o1.x, o1.y), dspark_pk2(o1.z, o1.w));
        """,
        header: kernelHeader)

    static let swigluBF16Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_swiglu",
        inputNames: ["gu"],
        outputNames: ["out"],
        source: """
        const uint col = thread_position_in_grid.x * 8u, row = threadgroup_position_in_grid.y;
        const device bfloat16_t* b = gu + size_t(row) * 18432u + col;
        ink2_v8 g = ink2_load8(b), u = ink2_load8(b + 9216u);
        float4 a0 = (g.lo / (1.0f + metal::exp(-g.lo))) * u.lo;
        float4 a1 = (g.hi / (1.0f + metal::exp(-g.hi))) * u.hi;
        *((device uint4*)(out + size_t(row) * 9216u + col)) = uint4(
          dspark_pk2(a0.x, a0.y), dspark_pk2(a0.z, a0.w),
          dspark_pk2(a1.x, a1.y), dspark_pk2(a1.z, a1.w));
        """,
        header: kernelHeader)

    static let kvNormRopeSplitKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_kv_norm_rope",
        inputNames: ["kv", "kNorm", "invFreqs", "startPos", "epsIn"],
        outputNames: ["kOut", "vOut"],
        source: """
        const uint h_id = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup, i0 = lane * 2u, j0 = i0 + 64u;
        const uint n_rows = threadgroups_per_grid.y;
        if (h_id >= 8u) {
          const uint vh = h_id - 8u;
          const device bfloat16_t* vp = kv + size_t(row) * 2048u + 1024u + size_t(vh) * 128u;
          device bfloat16_t* vd = vOut + (size_t(vh) * n_rows + row) * 128u;
          *((device uint*)(vd + i0)) = *((const device uint*)(vp + i0));
          *((device uint*)(vd + j0)) = *((const device uint*)(vp + j0));
          return;
        }
        const device bfloat16_t* kp = kv + size_t(row) * 2048u + size_t(h_id) * 128u;
        float2 flo = dspark_ld2(kp + i0), fhi = dspark_ld2(kp + j0);
        float inv = metal::rsqrt(simd_sum(dot(flo, flo) + dot(fhi, fhi)) * (1.0f / 128.0f) + epsIn[0]);
        float2 wlo = dspark_ld2(kNorm + i0), whi = dspark_ld2(kNorm + j0);
        float2 rlo = float2(float(static_cast<bfloat16_t>((flo.x*inv)*wlo.x)), float(static_cast<bfloat16_t>((flo.y*inv)*wlo.y)));
        float2 rhi = float2(float(static_cast<bfloat16_t>((fhi.x*inv)*whi.x)), float(static_cast<bfloat16_t>((fhi.y*inv)*whi.y)));
        const float p = float(startPos[0] + int(row)), a0 = p * invFreqs[i0], a1 = p * invFreqs[i0 + 1u];
        const float c0 = metal::cos(a0), s0 = metal::sin(a0), c1 = metal::cos(a1), s1 = metal::sin(a1);
        device bfloat16_t* kd = kOut + (size_t(h_id) * n_rows + row) * 128u;
        *((device uint*)(kd + i0)) = dspark_pk2(rlo.x * c0 - rhi.x * s0, rlo.y * c1 - rhi.y * s1);
        *((device uint*)(kd + j0)) = dspark_pk2(rhi.x * c0 + rlo.x * s0, rhi.y * c1 + rlo.y * s1);
        """,
        header: kernelHeader)

    static let qkvNormRopeSplitKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_qkv_norm_rope",
        inputNames: ["qkv", "qNorm", "kNorm", "invFreqs", "startPos", "epsIn"],
        outputNames: ["qOut", "kOut", "vOut"],
        source: """
        const uint h_id = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup, i0 = lane * 2u, j0 = i0 + 64u;
        const device bfloat16_t* src = qkv + size_t(row) * 5120u + size_t(h_id) * 128u;
        if (h_id >= 32u) {
          device bfloat16_t* vd = vOut + (size_t(h_id - 32u) * 8u + row) * 128u;
          *((device uint*)(vd + i0)) = *((const device uint*)(src + i0));
          *((device uint*)(vd + j0)) = *((const device uint*)(src + j0));
          return;
        }
        float2 flo = dspark_ld2(src + i0), fhi = dspark_ld2(src + j0);
        float inv = metal::rsqrt(simd_sum(dot(flo, flo) + dot(fhi, fhi)) * (1.0f / 128.0f) + epsIn[0]);
        const device bfloat16_t* nw = (h_id < 24u) ? qNorm : kNorm;
        float2 wlo = dspark_ld2(nw + i0), whi = dspark_ld2(nw + j0);
        float2 rlo = float2(float(static_cast<bfloat16_t>((flo.x*inv)*wlo.x)), float(static_cast<bfloat16_t>((flo.y*inv)*wlo.y)));
        float2 rhi = float2(float(static_cast<bfloat16_t>((fhi.x*inv)*whi.x)), float(static_cast<bfloat16_t>((fhi.y*inv)*whi.y)));
        const float p = float(startPos[0] + int(row)), a0 = p * invFreqs[i0], a1 = p * invFreqs[i0 + 1u];
        const float c0 = metal::cos(a0), s0 = metal::sin(a0), c1 = metal::cos(a1), s1 = metal::sin(a1);
        device bfloat16_t* dst = (h_id < 24u) ? (qOut + (size_t(h_id)*8u + row)*128u) : (kOut + (size_t(h_id-24u)*8u + row)*128u);
        *((device uint*)(dst + i0)) = dspark_pk2(rlo.x * c0 - rhi.x * s0, rlo.y * c1 - rhi.y * s1);
        *((device uint*)(dst + j0)) = dspark_pk2(rhi.x * c0 + rlo.x * s0, rhi.y * c1 + rlo.y * s1);
        """,
        header: kernelHeader)

    static let qNormRopeKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_q_norm_rope",
        inputNames: ["qIn", "qNorm", "invFreqs", "startPos", "epsIn"],
        outputNames: ["qOut"],
        source: """
        const uint h_id = threadgroup_position_in_grid.x, row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup, i0 = lane * 2u, j0 = i0 + 64u;
        const uint n_rows = threadgroups_per_grid.y;
        const device bfloat16_t* src = qIn + size_t(row) * 3072u + size_t(h_id) * 128u;
        float2 flo = dspark_ld2(src + i0), fhi = dspark_ld2(src + j0);
        float inv = metal::rsqrt(simd_sum(dot(flo, flo) + dot(fhi, fhi)) * (1.0f / 128.0f) + epsIn[0]);
        float2 wlo = dspark_ld2(qNorm + i0), whi = dspark_ld2(qNorm + j0);
        float2 rlo = float2(float(static_cast<bfloat16_t>((flo.x*inv)*wlo.x)), float(static_cast<bfloat16_t>((flo.y*inv)*wlo.y)));
        float2 rhi = float2(float(static_cast<bfloat16_t>((fhi.x*inv)*whi.x)), float(static_cast<bfloat16_t>((fhi.y*inv)*whi.y)));
        const float p = float(startPos[0] + int(SHIFT) + int(row)), a0 = p * invFreqs[i0], a1 = p * invFreqs[i0 + 1u];
        const float c0 = metal::cos(a0), s0 = metal::sin(a0), c1 = metal::cos(a1), s1 = metal::sin(a1);
        device bfloat16_t* dst = qOut + (size_t(h_id) * n_rows + row) * 128u;
        *((device uint*)(dst + i0)) = dspark_pk2(rlo.x * c0 - rhi.x * s0, rlo.y * c1 - rhi.y * s1);
        *((device uint*)(dst + j0)) = dspark_pk2(rhi.x * c0 + rlo.x * s0, rhi.y * c1 + rlo.y * s1);
        """,
        header: kernelHeader)

    static let sdpaDraftBF16Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_sdpa_bf16",
        inputNames: ["q", "ck", "cv", "projK", "projV", "kCur", "vCur", "acceptedIn", "meta", "scaleIn"],
        outputNames: ["out"],
        source: """
        const uint kvh = threadgroup_position_in_grid.x, b = threadgroup_position_in_grid.y;
        const uint Q = threadgroups_per_grid.y, h0 = kvh * 3u;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, col4 = lane * 4u;
        const int existing = meta[0], CAP = meta[1], n_proj = meta[2];
        const int new_vis = (n_proj > 0) ? min(n_proj, max(0, int(acceptedIn[0]) + 1)) : 0;
        const int P = existing + new_vis, s0 = (WIN > 0) ? max(0, P - WIN) : 0;
        const int n_ctx = max(0, P - s0), tot = n_ctx + 8;
        const size_t p_str = size_t(max(1, n_proj));
        const float sc = scaleIn[0];
        float4 q0 = dspark_ld4(q + (size_t(h0) * Q + b) * 128u + col4) * sc;
        float4 q1 = dspark_ld4(q + (size_t(h0 + 1u) * Q + b) * 128u + col4) * sc;
        float4 q2 = dspark_ld4(q + (size_t(h0 + 2u) * Q + b) * 128u + col4) * sc;
        const device bfloat16_t* ck_h = ck + size_t(kvh) * size_t(CAP) * 128u + col4;
        const device bfloat16_t* cv_h = cv + size_t(kvh) * size_t(CAP) * 128u + col4;
        const device bfloat16_t* pk_h = projK + size_t(kvh) * p_str * 128u + col4;
        const device bfloat16_t* pv_h = projV + size_t(kvh) * p_str * 128u + col4;
        const device bfloat16_t* kc_h = kCur + size_t(kvh) * 8u * 128u + col4;
        const device bfloat16_t* vc_h = vCur + size_t(kvh) * 8u * 128u + col4;
        float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.0f, 0.0f, 0.0f};
        float4 ov[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
        for (int idx = int(sg); idx < tot; idx += 8) {
          const device bfloat16_t *kp, *vp;
          if (idx < n_ctx) {
            int cp = s0 + idx;
            if (cp < existing) { kp = ck_h + size_t(cp)*128u; vp = cv_h + size_t(cp)*128u; }
            else { size_t po = size_t(cp - existing)*128u; kp = pk_h + po; vp = pv_h + po; }
          } else {
            size_t bo = size_t(idx - n_ctx)*128u; kp = kc_h + bo; vp = vc_h + bo;
          }
          float4 kv4 = dspark_ld4(kp), vv4 = dspark_ld4(vp);
          float scs[3] = {simd_sum(dot(q0, kv4)), simd_sum(dot(q1, kv4)), simd_sum(dot(q2, kv4))};
          for (int g = 0; g < 3; g++) {
            float nm = max(m[g], scs[g]);
            float f = (m[g] > -INFINITY) ? metal::exp(m[g] - nm) : 0.0f, es = metal::exp(scs[g] - nm);
            m[g] = nm; l[g] = l[g] * f + es; ov[g] = ov[g] * f + es * vv4;
          }
        }
        threadgroup float tg_m[3][8], tg_l[3][8];
        threadgroup float4 tg_o[3][8][32];
        for (uint g = 0u; g < 3u; g++) {
          if (lane == 0u) { tg_m[g][sg] = m[g]; tg_l[g][sg] = l[g]; }
          tg_o[g][sg][lane] = ov[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 3u) {
          float gm = -INFINITY;
          for (uint s = 0u; s < 8u; s++) gm = max(gm, tg_m[sg][s]);
          float gl = 0.0f; float4 go = float4(0.0f);
          for (uint s = 0u; s < 8u; s++) {
            float ms = tg_m[sg][s];
            if (ms > -INFINITY) { float w = metal::exp(ms - gm); gl += w * tg_l[sg][s]; go += w * tg_o[sg][s][lane]; }
          }
          go *= (gl > 0.0f) ? (1.0f / gl) : 0.0f;
          *((device uint2*)(out + (size_t(b) * 24u + h0 + sg) * 128u + col4)) = uint2(
            dspark_pk2(go.x, go.y), dspark_pk2(go.z, go.w));
        }
        """,
        header: kernelHeader)

    static let mixRMSKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_mix_rms",
        inputNames: ["features", "alphaRow", "weight", "epsIn"],
        outputNames: ["out"],
        source: """
        const uint tid = thread_position_in_threadgroup.x, row = threadgroup_position_in_grid.y;
        const uint lane = tid & 31u, sg = tid >> 5u, col = tid * 8u;
        const float a0 = alphaRow[0], a1 = alphaRow[1], a2 = alphaRow[2], a3 = alphaRow[3];
        const device bfloat16_t* b = features + size_t(row) * 9216u + col;
        ink2_v8 t0 = ink2_load8(b), t1 = ink2_load8(b + 2304u);
        ink2_v8 t2 = ink2_load8(b + 4608u), t3 = ink2_load8(b + 6912u);
        float4 m0 = t0.lo * a0 + t1.lo * a1 + t2.lo * a2 + t3.lo * a3;
        float4 m1 = t0.hi * a0 + t1.hi * a1 + t2.hi * a2 + t3.hi * a3;
        float ss = simd_sum(dot(m0, m0) + dot(m1, m1));
        threadgroup float tg[9];
        if (lane == 0u) tg[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = tg[0]+tg[1]+tg[2]+tg[3]+tg[4]+tg[5]+tg[6]+tg[7]+tg[8];
        float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + epsIn[0]);
        ink2_v8 w = ink2_load8(weight + col);
        float4 o0 = (m0 * inv) * w.lo, o1 = (m1 * inv) * w.hi;
        *((device uint4*)(out + size_t(row) * 2304u + col)) = uint4(
          dspark_pk2(o0.x, o0.y), dspark_pk2(o0.z, o0.w),
          dspark_pk2(o1.x, o1.y), dspark_pk2(o1.z, o1.w));
        """,
        header: kernelHeader)

    static let markovContextKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_context",
        inputNames: ["rows", "feat", "wRow", "wFeat", "bias", "stepsIn"],
        outputNames: ["out"],
        source: """
        const uint tg = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u, sg = tid >> 5u, c0 = (tg * 4u + sg) * 2u, c1 = c0 + 1u;
        const uint S = uint(stepsIn[0]);
        float f0 = 0.0f, f1 = 0.0f;
        const device bfloat16_t* wf0 = wFeat + size_t(c0) * 2304u;
        const device bfloat16_t* wf1 = wFeat + size_t(c1) * 2304u;
        for (uint k = lane * 8u; k < 2304u; k += 256u) {
          ink2_v8 fv = ink2_load8(feat + k), w0 = ink2_load8(wf0 + k), w1 = ink2_load8(wf1 + k);
          f0 += dot(fv.lo, w0.lo) + dot(fv.hi, w0.hi);
          f1 += dot(fv.lo, w1.lo) + dot(fv.hi, w1.hi);
        }
        f0 = bias[c0] + simd_sum(f0); f1 = bias[c1] + simd_sum(f1);
        float r0[7] = {0,0,0,0,0,0,0}, r1[7] = {0,0,0,0,0,0,0};
        const device bfloat16_t* wr0 = wRow + size_t(c0) * 2304u;
        const device bfloat16_t* wr1 = wRow + size_t(c1) * 2304u;
        for (uint k = lane * 8u; k < 2304u; k += 256u) {
          ink2_v8 w0 = ink2_load8(wr0 + k), w1 = ink2_load8(wr1 + k);
          for (uint s = 0u; s < S; s++) {
            ink2_v8 rv = ink2_load8(rows + size_t(s) * 2304u + k);
            r0[s] += dot(rv.lo, w0.lo) + dot(rv.hi, w0.hi);
            r1[s] += dot(rv.lo, w1.lo) + dot(rv.hi, w1.hi);
          }
        }
        for (uint s = 0u; s < S; s++) {
          float s0 = simd_sum(r0[s]), s1 = simd_sum(r1[s]);
          if (lane == 0u) { out[size_t(s)*768u + c0] = f0 + s0; out[size_t(s)*768u + c1] = f1 + s1; }
        }
        """,
        header: kernelHeader)

    static let shortlistTopKBF16Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_shortlist_topk_bf16",
        inputNames: ["base", "foldBias"],
        outputNames: ["topIdx", "topBase"],
        source: """
        const uint tg = threadgroup_position_in_grid.x, s = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x, lane = tid & 31u, sg = tid >> 5u;
        const uint sp = tg * 4u + sg;
        float v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        uint idx[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}, bb[4] = {0,0,0,0};
        const size_t ro = size_t(s) * uint(N);
        const uint stride = uint(SP) * 32u;
        for (uint j = sp * 32u + lane; j < uint(V); j += stride) {
          bfloat16_t b_bf = base[ro + j];
          float sc = float(b_bf) + float(foldBias[j]);
          uint b_bits = uint(as_type<ushort>(b_bf));
          if (sc > v[3] || (sc == v[3] && j < idx[3])) {
            int p = 3;
            while (p > 0 && (sc > v[p-1] || (sc == v[p-1] && j < idx[p-1]))) {
              v[p] = v[p-1]; idx[p] = idx[p-1]; bb[p] = bb[p-1]; p--;
            }
            v[p] = sc; idx[p] = j; bb[p] = b_bits;
          }
        }
        for (uint d = 16u; d > 0u; d >>= 1u) {
          float ov[4] = {simd_shuffle_down(v[0],d), simd_shuffle_down(v[1],d), simd_shuffle_down(v[2],d), simd_shuffle_down(v[3],d)};
          uint oi[4] = {simd_shuffle_down(idx[0],d), simd_shuffle_down(idx[1],d), simd_shuffle_down(idx[2],d), simd_shuffle_down(idx[3],d)};
          uint ob[4] = {simd_shuffle_down(bb[0],d), simd_shuffle_down(bb[1],d), simd_shuffle_down(bb[2],d), simd_shuffle_down(bb[3],d)};
          float mv[4]; uint mi[4], mb[4]; int pa = 0, pb = 0;
          for (int k = 0; k < 4; k++) {
            bool tb = (ov[pb] > v[pa]) || (ov[pb] == v[pa] && oi[pb] < idx[pa]);
            mv[k] = tb ? ov[pb] : v[pa]; mi[k] = tb ? oi[pb] : idx[pa]; mb[k] = tb ? ob[pb] : bb[pa];
            if (tb) pb++; else pa++;
          }
          for (int k = 0; k < 4; k++) { v[k] = mv[k]; idx[k] = mi[k]; bb[k] = mb[k]; }
        }
        if (lane == 0u) {
          const size_t oo = size_t(s) * uint(SP * 4) + size_t(sp) * 4u;
          for (uint k = 0u; k < 4u; k++) { topIdx[oo+k] = idx[k]; topBase[oo+k] = as_type<bfloat16_t>(ushort(bb[k])); }
        }
        """)

    static let markovChainLoopQ4Kernel = MLXFast.metalKernel(
        name: "inkling2_dspark_markov_chain_loop_q4",
        inputNames: [
            "context", "seed", "w1", "rnnStateW", "topIdx", "topBase",
            "foldWQ", "foldScales", "foldBiases", "foldBias", "tokenMap", "stepsIn",
        ],
        outputNames: ["drafts"],
        source: """
        const uint tid = thread_position_in_threadgroup.x, lane = tid & 31u, sg = tid >> 5u;
        const uint STEPS = uint(stepsIn[0]);
        threadgroup float4 inp4[128], lat4[64];
        threadgroup float* inp_s = (threadgroup float*)inp4;
        threadgroup float* lat_s = (threadgroup float*)lat4;
        threadgroup float raw_s[768], sg_val[32];
        threadgroup uint sg_tok[32], prev_s;
        if (tid < 256u) inp_s[tid] = 0.0f;
        if (tid == 0u) prev_s = uint(seed[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < STEPS; step++) {
          if (tid < 256u) inp_s[256u + tid] = float(w1[size_t(prev_s) * 256u + tid]);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          {
            const uint o16 = lane * 16u, bc = sg * 24u;
            const float4 i0 = *((const threadgroup float4*)(inp_s + o16));
            const float4 i1 = *((const threadgroup float4*)(inp_s + o16 + 4u));
            const float4 i2 = *((const threadgroup float4*)(inp_s + o16 + 8u));
            const float4 i3 = *((const threadgroup float4*)(inp_s + o16 + 12u));
            const device float* cx = context + size_t(step) * 768u;
            for (uint c = 0u; c < 24u; c++) {
              const uint col = bc + c;
              const device bfloat16_t* wp = rnnStateW + size_t(col) * 512u + o16;
              ink2_v8 wa = ink2_load8(wp), wb = ink2_load8(wp + 8u);
              float s = simd_sum(dot(i0, wa.lo) + dot(i1, wa.hi) + dot(i2, wb.lo) + dot(i3, wb.hi));
              if (lane == 0u) raw_s[col] = cx[col] + s;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid < 256u) {
            float gi = float(static_cast<bfloat16_t>(raw_s[tid]));
            float ci = float(static_cast<bfloat16_t>(raw_s[256u + tid]));
            float oi = float(static_cast<bfloat16_t>(raw_s[512u + tid]));
            bfloat16_t g = static_cast<bfloat16_t>(1.0f / (1.0f + metal::exp(-gi)));
            bfloat16_t cd = static_cast<bfloat16_t>(metal::tanh(ci));
            bfloat16_t ps = static_cast<bfloat16_t>(inp_s[tid]);
            inp_s[tid] = float(g * ps + (static_cast<bfloat16_t>(1.0f) - g) * cd);
            lat_s[tid] = float(static_cast<bfloat16_t>(metal::tanh(oi)));
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          {
            const uint o8 = lane * 8u, grp = lane >> 3u;
            const float4 l0 = *((const threadgroup float4*)(lat_s + o8));
            const float4 l1 = *((const threadgroup float4*)(lat_s + o8 + 4u));
            float best = -INFINITY; uint bTok = 0xFFFFFFFFu;
            const size_t so = size_t(step) * uint(KK);
            for (uint ci = sg; ci < uint(KK); ci += 32u) {
              uint li = topIdx[so + ci];
              if (li >= uint(V)) continue;
              uint32_t wr = foldWQ[size_t(li) * 32u + lane];
              float sc = float(foldScales[size_t(li) * 4u + grp]);
              float bi = float(foldBiases[size_t(li) * 4u + grp]);
              float4 q0 = float4(float(wr&15u), float((wr>>4)&15u), float((wr>>8)&15u), float((wr>>12)&15u)) * sc + bi;
              float4 q1 = float4(float((wr>>16)&15u), float((wr>>20)&15u), float((wr>>24)&15u), float((wr>>28)&15u)) * sc + bi;
              float dv = simd_sum(dot(l0, q0) + dot(l1, q1));
              if (lane == 0u) {
                float lg = float(topBase[so + ci] + (foldBias[li] + static_cast<bfloat16_t>(dv)));
                if (lg > best || (lg == best && li < bTok)) { best = lg; bTok = li; }
              }
            }
            if (lane == 0u) { sg_val[sg] = best; sg_tok[sg] = bTok; }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0u) {
            float best = sg_val[lane]; uint win = sg_tok[lane];
            for (uint d = 16u; d > 0u; d >>= 1u) {
              float ob = simd_shuffle_down(best, d); uint ow = simd_shuffle_down(win, d);
              if (ob > best || (ob == best && ow < win)) { best = ob; win = ow; }
            }
            if (lane == 0u) {
              uint idx0 = (win != 0xFFFFFFFFu) ? win : 0u;
              uint chosen = (MAPPED != 0) ? tokenMap[idx0] : idx0;
              prev_s = chosen; drafts[step] = int(chosen);
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
        header: kernelHeader)
}

final class Inkling2DSparkAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "k_proj_ctx") var kProjContext: Linear
    @ModuleInfo(key: "v_proj_ctx") var vProjContext: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm
    @ModuleInfo(key: "k_norm_ctx") var kNormContext: RMSNorm

    init(_ c: Inkling2DSparkConfiguration) {
        let q = c.numAttentionHeads * c.headDim
        let kv = c.numKeyValueHeads * c.headDim
        _qProj.wrappedValue = Linear(c.hiddenSize, q, bias: false)
        _kProj.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _vProj.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _oProj.wrappedValue = Linear(q, c.hiddenSize, bias: false)
        _kProjContext.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _vProjContext.wrappedValue = Linear(c.hiddenSize, kv, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
        _kNormContext.wrappedValue = RMSNorm(dimensions: c.headDim, eps: c.rmsNormEps)
    }
}

final class Inkling2DSparkMLP: Module {
    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ c: Inkling2DSparkConfiguration) {
        _gateProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _upProj.wrappedValue = Linear(c.hiddenSize, c.intermediateSize, bias: false)
        _downProj.wrappedValue = Linear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gate = gateProj(x).asType(.float32)
        let up = upProj(x).asType(.float32)
        return downProj((silu(gate) * up).asType(x.dtype))
    }
}

final class Inkling2DSparkLayer: Module {
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "dflare_norm") var featureNorm: RMSNorm
    @ModuleInfo(key: "self_attn") var attention: Inkling2DSparkAttention
    @ModuleInfo(key: "mlp") var mlp: Inkling2DSparkMLP

    init(_ c: Inkling2DSparkConfiguration) {
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _featureNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
        _attention.wrappedValue = Inkling2DSparkAttention(c)
        _mlp.wrappedValue = Inkling2DSparkMLP(c)
    }
}

final class Inkling2DSparkMarkovHead: Module {
    @ModuleInfo(key: "markov_w1") var tokenEmbedding: Embedding
    @ModuleInfo(key: "rnn_proj") var rnnProjection: Linear
    @ModuleInfo(key: "hidden_out") var hiddenOut: Linear
    @ModuleInfo(key: "dflare_norm") var featureNorm: RMSNorm

    init(_ c: Inkling2DSparkConfiguration) {
        let r = c.markovRank
        _tokenEmbedding.wrappedValue = Embedding(
            embeddingCount: c.paddedVocabularySize, dimensions: r)
        _rnnProjection.wrappedValue = Linear(2 * r + 2 * c.hiddenSize, 3 * r, bias: true)
        _hiddenOut.wrappedValue = Linear(r, c.hiddenSize, bias: true)
        _featureNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsNormEps)
    }
}

public protocol Inkling2DSparkTarget: AnyObject {
    func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray
    var dsparkUnembedWeight: MLXArray { get }
    func dsparkCertifiedHead() -> Inkling2CertifiedHead?
}

extension Inkling2DSparkTarget {
    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { nil }
}

public final class Inkling2DSparkArrayTarget: Inkling2DSparkTarget {
    public let embedding: MLXArray
    public let embeddingNorm: MLXArray
    public let unembedding: MLXArray
    public let eps: Float
    public let certifiedHead: Inkling2CertifiedHead?

    public init(
        embedding: MLXArray, embeddingNorm: MLXArray, unembedding: MLXArray, eps: Float,
        certifiedHead: Inkling2CertifiedHead? = nil
    ) {
        self.embedding = embedding
        self.embeddingNorm = embeddingNorm
        self.unembedding = unembedding
        self.eps = eps
        self.certifiedHead = certifiedHead
    }

    public func dsparkCertifiedHead() -> Inkling2CertifiedHead? { certifiedHead }

    public func dsparkNormedEmbedding(_ ids: MLXArray) -> MLXArray {
        inkling2DSparkRMS(embedding[ids], embeddingNorm, eps: eps).asType(embedding.dtype)
    }

    public var dsparkUnembedWeight: MLXArray { unembedding }
}

public struct Inkling2DSparkFoldedHead {
    public let unembedding: MLXArray
    public let foldWeight: MLXArray
    public let foldBias: MLXArray
    public var foldWeightQuantized: (wq: MLXArray, scales: MLXArray, biases: MLXArray)? = nil
    public var foldQuantGroupSize: Int = 64
    public var foldQuantBits: Int = 4
    public var proxyHead: Inkling2CertifiedHead? = nil
    public var shortlist: Inkling2DSparkShortlist? = nil
    public var certified: Inkling2DSparkCertifiedUnembed? = nil
}

public struct Inkling2DSparkCertifiedUnembed {
    public let head: Inkling2CertifiedHead
    public let softcap: Inkling2CertifiedHead.Envelope
    public let identity: Inkling2CertifiedHead.Envelope
    public let vocabularySize: Int
    public static let rowLimit = 64

    static let reachKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_reach",
        inputNames: ["lower", "upper", "bias", "envLower", "envUpper"],
        outputNames: ["reachLow", "reachHigh"],
        source: """
            const uint i = thread_position_in_grid.x;
            const uint j = i % uint(N);
            if (j >= uint(V)) {
                reachLow[i] = -INFINITY;
                reachHigh[i] = -INFINITY;
                return;
            }
            const bfloat16_t b = bias[i];
            const bfloat16_t lo = static_cast<bfloat16_t>(lower[i]) + b;
            const bfloat16_t hi = static_cast<bfloat16_t>(upper[i]) + b;
            reachLow[i] = envLower[as_type<ushort>(lo)];
            reachHigh[i] = envUpper[as_type<ushort>(hi)];
            """)

    static let selectKernel = MLXFast.metalKernel(
        name: "inkling2_dspark_certified_select",
        inputNames: ["exact", "bias", "table", "reachHigh", "tau", "list", "count"],
        outputNames: ["token"],
        source: """
            const uint r = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint total = count[0];
            const float floorTau = tau[r];
            float best = -INFINITY;
            uint index = 0xFFFFFFFFu;
            uint firstNaN = 0xFFFFFFFFu;
            for (uint k = tid; k < total; k += THREADS) {
                const uint j = list[k];
                const size_t at = size_t(r) * N + j;
                if (j >= uint(V) || !(reachHigh[at] >= floorTau)) {
                    continue;
                }
                const bfloat16_t s = exact[at] + bias[at];
                const float f = table[as_type<ushort>(s)];
                if (isnan(f)) {
                    firstNaN = min(firstNaN, j);
                } else if (f > best || (f == best && j < index)) {
                    best = f;
                    index = j;
                }
            }
            threadgroup float bests[THREADS];
            threadgroup uint indices[THREADS];
            threadgroup uint nans[THREADS];
            bests[tid] = best;
            indices[tid] = index;
            nans[tid] = firstNaN;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint half_ = THREADS / 2; half_ > 0; half_ >>= 1) {
                if (tid < half_) {
                    const float ob = bests[tid + half_];
                    const uint oi = indices[tid + half_];
                    if (ob > bests[tid] || (ob == bests[tid] && oi < indices[tid])) {
                        bests[tid] = ob;
                        indices[tid] = oi;
                    }
                    nans[tid] = min(nans[tid], nans[tid + half_]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                token[r] = int(nans[0] != 0xFFFFFFFFu ? nans[0] : indices[0]);
            }
            """)

    func select(rows: MLXArray, lower: MLXArray, upper: MLXArray, bias: MLXArray) -> MLXArray {
        let (r, n) = (bias.dim(0), bias.dim(1))
        let reach = Self.reachKernel(
            [lower, upper, bias, softcap.lower, softcap.upper],
            template: [("N", n), ("V", vocabularySize)],
            grid: (r * n, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r, n], [r, n]], outputDTypes: [.float32, .float32])
        let tau = reach[0].max(axis: -1)
        let list = head.candidates(upper: reach[1], atLeast: tau)
        let exact = head.exactProducts(rows, indices: list.indices, count: list.count)
        return Self.selectKernel(
            [exact, bias, softcap.table, reach[1], tau, list.indices, list.count],
            template: [("N", n), ("V", vocabularySize), ("THREADS", 256)],
            grid: (r * 256, 1, 1), threadGroup: (256, 1, 1),
            outputShapes: [[r]], outputDTypes: [.int32])[0]
    }

    public init(head: Inkling2CertifiedHead, cap: Float, vocabularySize: Int, dtype: DType) {
        self.head = head
        self.vocabularySize = vocabularySize
        self.identity = .identity()
        self.softcap = .init { x in
            let logits = x.asType(.float32)
            let capped = cap > 0 ? tanh(logits / cap) * cap : logits
            return capped.asType(dtype)
        }
    }
}

struct Inkling2DSparkMarkovPlan {
    let baseLogits: MLXArray?
    let context: MLXArray
    var rows: MLXArray? = nil
    var lower: MLXArray? = nil
    var upper: MLXArray? = nil
    var listedLogits: MLXArray? = nil
}

public final class Inkling2DSparkModel: Module {
    public let configuration: Inkling2DSparkConfiguration

    @ModuleInfo(key: "layers") var layers: [Inkling2DSparkLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "markov_head") var markovHead: Inkling2DSparkMarkovHead
    @ParameterInfo(key: "fuse_weight") var fuseWeight: MLXArray
    @ParameterInfo(key: "mask_embed") var maskEmbedding: MLXArray

    struct FusedQuantizedProj {
        let wq: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let bits: Int

        @inline(__always)
        func apply(_ x: MLXArray) -> MLXArray {
            quantizedMM(
                x, wq, scales: scales, biases: biases,
                transpose: true, groupSize: 64, bits: bits, mode: .affine)
        }
    }

    struct FusedLayerWeights {
        let qkv: FusedQuantizedProj
        let kv: FusedQuantizedProj
        let kvCtx: FusedQuantizedProj
        let gu: FusedQuantizedProj
    }

    private(set) var fuseAlpha: MLXArray?
    private(set) var ropeFrequencies: MLXArray?
    private var ropeInvFrequencies: MLXArray?
    private var sdpaScaleScalar: MLXArray?
    private var noAcceptedScalar: MLXArray?
    private var rnnStateWeight: MLXArray?
    private var rnnContextWeight: MLXArray?
    private var rnnBias: MLXArray?
    private var fuseAlphaRows: [MLXArray]?
    private var rnnStateWeightBF16: MLXArray?
    private var rnnRowWeightBF16: MLXArray?
    private var rnnFeatWeightBF16: MLXArray?
    private var epsScalar: MLXArray?
    private var stepsScalars: [MLXArray]?
    private var dummyTokenMap: MLXArray?
    private var fusedLayers: [FusedLayerWeights]?

    var supportsFusedBlockHidden: Bool { fusedLayers != nil && ropeInvFrequencies != nil }

    public init(_ configuration: Inkling2DSparkConfiguration) {
        self.configuration = configuration
        _layers.wrappedValue = (0 ..< configuration.numHiddenLayers).map { _ in
            Inkling2DSparkLayer(configuration)
        }
        _norm.wrappedValue = RMSNorm(
            dimensions: configuration.hiddenSize, eps: configuration.rmsNormEps)
        _markovHead.wrappedValue = Inkling2DSparkMarkovHead(configuration)
        _fuseWeight.wrappedValue = MLXArray.zeros([
            configuration.numHiddenLayers + 1, configuration.featureCount,
        ])
        _maskEmbedding.wrappedValue = MLXArray.zeros([configuration.hiddenSize])
    }

    var eps: Float { configuration.rmsNormEps }
    var dtype: DType { maskEmbedding.dtype }

    // MARK: In-memory quantization

    static let dsparkQuantEnabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_QUANT"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "off", "false", "no"].contains(raw)
    }()

    static let dsparkAttnBits: Int = {
        guard let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_ATTN_BITS"],
            let v = Int(raw), (v == 4 || v == 8)
        else { return 8 }
        return v
    }()

    static let dsparkFoldQuantEnabled: Bool = {
        guard
            let raw = ProcessInfo.processInfo.environment["DARKBLOOM_INKLING2_DSPARK_FOLD_Q4"]?
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
            !raw.isEmpty
        else { return true }
        return !["0", "off", "false", "no"].contains(raw)
    }()

    func applyDSparkQuantization() {
        let attnBits = Self.dsparkAttnBits
        quantize(model: self) { path, _ in
            if path.hasSuffix("gate_proj") || path.hasSuffix("up_proj")
                || path.hasSuffix("down_proj")
            {
                return (groupSize: 64, bits: 4, mode: .affine)
            }
            if path.hasSuffix("q_proj") || path.hasSuffix("k_proj")
                || path.hasSuffix("v_proj") || path.hasSuffix("o_proj")
                || path.hasSuffix("k_proj_ctx") || path.hasSuffix("v_proj_ctx")
            {
                return (groupSize: 64, bits: attnBits, mode: .affine)
            }
            return nil
        }
    }

    public func prepareDerivedWeights() {
        let c = configuration
        let r = c.markovRank
        fuseAlpha = softmax(fuseWeight.asType(.float32), axis: -1)
        let exponents =
            MLXArray(stride(from: 0, to: c.headDim, by: 2).map { Float($0) })
            / Float(c.headDim)
        ropeFrequencies = pow(MLXArray(c.ropeTheta), exponents)
        let weight = markovHead.rnnProjection.weight.asType(.float32)
        rnnStateWeight = weight[0..., 0 ..< (2 * r)].transposed()
        rnnContextWeight = weight[0..., (2 * r)...].transposed()
        rnnBias = markovHead.rnnProjection.bias!.asType(.float32)
        if markovHead.rnnProjection.weight.dtype == .bfloat16,
            r == 256, c.hiddenSize == 2304, c.featureCount == 4
        {
            let rawW = markovHead.rnnProjection.weight
            let stateBF16 = contiguous(rawW[0..., 0 ..< 512])
            let rowBF16 = contiguous(rawW[0..., 512 ..< 2816])
            let featBF16 = contiguous(rawW[0..., 2816 ..< 5120])
            let alphaRows = (0 ..< (c.numHiddenLayers + 1)).map { contiguous(fuseAlpha![$0]) }
            let epsArr = MLXArray([c.rmsNormEps])
            let invFreqArr = Float(1.0) / ropeFrequencies!
            let scaleArr = MLXArray([1.0 / Float(c.headDim).squareRoot()])
            let noAccArr = MLXArray([Int32(-1)])
            let dummyMap = MLXArray([UInt32(0)])
            let stepArrs = (1 ... max(c.draftTokens, 7)).map { MLXArray([Int32($0)]) }
            rnnStateWeightBF16 = stateBF16
            rnnRowWeightBF16 = rowBF16
            rnnFeatWeightBF16 = featBF16
            fuseAlphaRows = alphaRows
            epsScalar = epsArr
            ropeInvFrequencies = invFreqArr
            sdpaScaleScalar = scaleArr
            noAcceptedScalar = noAccArr
            dummyTokenMap = dummyMap
            stepsScalars = stepArrs
            eval([
                fuseAlpha!, ropeFrequencies!, invFreqArr, scaleArr, noAccArr,
                rnnStateWeight!, rnnContextWeight!, rnnBias!,
                stateBF16, rowBF16, featBF16, epsArr, dummyMap,
            ] + alphaRows + stepArrs)
        } else {
            rnnStateWeightBF16 = nil; rnnRowWeightBF16 = nil; rnnFeatWeightBF16 = nil
            fuseAlphaRows = nil; epsScalar = nil; ropeInvFrequencies = nil
            sdpaScaleScalar = nil; noAcceptedScalar = nil; dummyTokenMap = nil; stepsScalars = nil
            eval(fuseAlpha!, ropeFrequencies!, rnnStateWeight!, rnnContextWeight!, rnnBias!)
        }
    }

    func prepareFusedQuantizedLayers() {
        let c = configuration
        guard c.hiddenSize == 2304, c.numAttentionHeads == 24, c.numKeyValueHeads == 8,
            c.headDim == 128, c.intermediateSize == 9216, c.blockSize == 8,
            dtype == .bfloat16
        else {
            fusedLayers = nil
            return
        }
        let attnBits = Self.dsparkAttnBits
        func pack(_ w: MLXArray, bits: Int) -> FusedQuantizedProj {
            let (wq, sc, bi) = MLX.quantized(w, groupSize: 64, bits: bits, mode: .affine)
            return FusedQuantizedProj(wq: wq, scales: sc, biases: bi!, bits: bits)
        }
        var built: [FusedLayerWeights] = []
        var toEval: [MLXArray] = []
        for layer in layers {
            let attn = layer.attention
            let mlp = layer.mlp
            let qkv = pack(
                concatenated([attn.qProj.weight, attn.kProj.weight, attn.vProj.weight], axis: 0),
                bits: attnBits)
            let kv = pack(
                concatenated([attn.kProj.weight, attn.vProj.weight], axis: 0),
                bits: attnBits)
            let kvCtx = pack(
                concatenated([attn.kProjContext.weight, attn.vProjContext.weight], axis: 0),
                bits: attnBits)
            let gu = pack(
                concatenated([mlp.gateProj.weight, mlp.upProj.weight], axis: 0),
                bits: 4)
            built.append(FusedLayerWeights(qkv: qkv, kv: kv, kvCtx: kvCtx, gu: gu))
            toEval += [
                qkv.wq, qkv.scales, qkv.biases, kv.wq, kv.scales, kv.biases,
                kvCtx.wq, kvCtx.scales, kvCtx.biases, gu.wq, gu.scales, gu.biases,
            ]
        }
        eval(toEval)
        fusedLayers = built
    }

    public func foldHead(unembedding: MLXArray, chunk: Int = 16384) -> Inkling2DSparkFoldedHead {
        let projection = markovHead.hiddenOut.weight.asType(.float32)
        let bias = markovHead.hiddenOut.bias!.asType(.float32)
        let groupSize = 64
        let bits = 4
        let quantizeFold =
            Self.dsparkQuantEnabled && Self.dsparkFoldQuantEnabled
            && projection.dim(1) >= groupSize
            && projection.dim(1) % groupSize == 0
        var weights: [MLXArray] = []
        var wqs: [MLXArray] = []
        var scalesList: [MLXArray] = []
        var biasesList: [MLXArray] = []
        var biases: [MLXArray] = []
        let rows = unembedding.dim(0)
        for start in stride(from: 0, to: rows, by: chunk) {
            let head = unembedding[start ..< min(start + chunk, rows)].asType(.float32)
            let w = matmul(head, projection).asType(unembedding.dtype)
            let b = matmul(head, bias).asType(unembedding.dtype)
            if quantizeFold {
                let (wq, sc, bi) = MLX.quantized(
                    w, groupSize: groupSize, bits: bits, mode: .affine)
                eval(wq, sc, bi!, b)
                wqs.append(wq)
                scalesList.append(sc)
                biasesList.append(bi!)
                biases.append(b)
            } else {
                eval(w, b)
                weights.append(w)
                biases.append(b)
            }
        }
        let foldBias = concatenated(biases, axis: 0)
        if quantizeFold {
            let foldWQ = concatenated(wqs, axis: 0)
            let foldScales = concatenated(scalesList, axis: 0)
            let foldBiases = concatenated(biasesList, axis: 0)
            eval(foldWQ, foldScales, foldBiases, foldBias)
            return .init(
                unembedding: unembedding,
                foldWeight: MLXArray.zeros([0, 0], dtype: unembedding.dtype),
                foldBias: foldBias,
                foldWeightQuantized: (foldWQ, foldScales, foldBiases),
                foldQuantGroupSize: groupSize,
                foldQuantBits: bits)
        }
        let foldWeight = concatenated(weights, axis: 0)
        eval(foldWeight, foldBias)
        return .init(unembedding: unembedding, foldWeight: foldWeight, foldBias: foldBias)
    }

    // MARK: Features

    func mixFeatures(_ features: MLXArray, row: Int, weight: MLXArray) -> MLXArray {
        let c = configuration
        let n = features.dim(0)
        if n > 0, c.featureCount == 4, c.hiddenSize == 2304,
            features.ndim == 2, features.dim(1) == 9216,
            features.dtype == .bfloat16, weight.dtype == .bfloat16, weight.shape == [2304],
            let alphaRows = fuseAlphaRows, row < alphaRows.count, let epsArr = epsScalar
        {
            return Inkling2DSparkKernels.mixRMSKernel(
                [features, alphaRows[row], weight, epsArr],
                grid: (288, n, 1), threadGroup: (288, 1, 1),
                outputShapes: [[n, 2304]], outputDTypes: [.bfloat16])[0]
        }
        let taps = features.reshaped(n, c.featureCount, c.hiddenSize).asType(.float32)
        let alpha = fuseAlpha![row]
        var mixed = taps[0..., 0, 0...] * alpha[0]
        for tap in 1 ..< c.featureCount {
            mixed = mixed + taps[0..., tap, 0...] * alpha[tap]
        }
        return inkling2DSparkRMS(mixed, weight, eps: eps).asType(dtype)
    }

    func rope(_ x: MLXArray, offset: Int) -> MLXArray {
        MLXFast.RoPE(
            x.asType(.float32), dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offset, freqs: ropeFrequencies!
        ).asType(dtype)
    }

    func rope(_ x: MLXArray, offsets: MLXArray) -> MLXArray {
        MLXFast.RoPE(
            x.asType(.float32), dimensions: configuration.headDim, traditional: false,
            base: nil, scale: 1, offset: offsets, freqs: ropeFrequencies!
        ).asType(dtype)
    }

    public func contextKV(layer index: Int, features: MLXArray, start: Int) -> (
        keys: MLXArray, values: MLXArray
    ) {
        contextKV(layer: index, features: features, start: start, startScalar: nil)
    }

    func contextKV(
        layer index: Int, features: MLXArray, start: Int, startScalar: MLXArray?
    ) -> (keys: MLXArray, values: MLXArray) {
        let c = configuration
        let layer = layers[index]
        let n = features.dim(0)
        let context = mixFeatures(features, row: index, weight: layer.featureNorm.weight)
        if n > 0, let fused = fusedLayers, index < fused.count,
            let invFreqs = ropeInvFrequencies, let epsArr = epsScalar,
            context.dtype == .bfloat16, layer.attention.kNormContext.weight.dtype == .bfloat16
        {
            let kv = fused[index].kvCtx.apply(context)
            let startArr = startScalar ?? MLXArray([Int32(start)])
            let split = Inkling2DSparkKernels.kvNormRopeSplitKernel(
                [kv, layer.attention.kNormContext.weight, invFreqs, startArr, epsArr],
                grid: (16 * 32, n, 1), threadGroup: (32, 1, 1),
                outputShapes: [[1, 8, n, 128], [1, 8, n, 128]],
                outputDTypes: [.bfloat16, .bfloat16])
            return (split[0], split[1])
        }
        var keys = layer.attention.kProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim)
        let values = layer.attention.vProjContext(context)
            .reshaped(1, n, c.numKeyValueHeads, c.headDim).transposed(0, 2, 1, 3)
        keys = inkling2DSparkRMS(keys, layer.attention.kNormContext.weight, eps: eps)
            .asType(dtype).transposed(0, 2, 1, 3)
        return (rope(keys, offset: start), values)
    }

    // MARK: Block

    private func addNorm(_ x: MLXArray, _ residual: MLXArray, _ weight: MLXArray) -> (
        MLXArray, MLXArray
    ) {
        if x.ndim == 3, x.dim(0) == 1, x.dim(1) > 0, x.dim(2) == 2304,
            residual.shape == x.shape, x.dtype == .bfloat16, residual.dtype == .bfloat16,
            weight.dtype == .bfloat16, weight.shape == [2304], let epsArr = epsScalar
        {
            let n = x.dim(1)
            let out = Inkling2DSparkKernels.addNormKernel(
                [x, residual, weight, epsArr],
                grid: (288, n, 1), threadGroup: (288, 1, 1),
                outputShapes: [[1, n, 2304], [1, n, 2304]],
                outputDTypes: [.bfloat16, .bfloat16])
            return (out[0], out[1])
        }
        let sum = residual.asType(.float32) + x.asType(.float32)
        return (inkling2DSparkRMS(sum, weight, eps: eps).asType(dtype), sum.asType(dtype))
    }

    func blockHidden(
        anchors: MLXArray, positions: [Int],
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        contextLength: Int? = nil,
        projectedContexts: [(keys: MLXArray, values: MLXArray)]? = nil,
        acceptedNew: MLXArray? = nil,
        lastPositions: Range<Int>? = nil, devicePositions: MLXArray? = nil
    ) -> MLXArray {
        let c = configuration
        let batch = anchors.dim(0)
        let block = c.blockSize
        precondition(
            lastPositions.map { $0.lowerBound >= 0 && $0.upperBound <= block } ?? true,
            "blockHidden last rows \(String(describing: lastPositions)) exceed the block")

        if batch == 1, positions.count == 1,
            let fused = fusedLayers, fused.count == layers.count,
            let invFreqs = ropeInvFrequencies, let epsArr = epsScalar,
            let scaleArr = sdpaScaleScalar, let noAccArr = noAcceptedScalar,
            anchors.dtype == .bfloat16, maskEmbedding.dtype == .bfloat16,
            contexts.allSatisfy({ $0.mask == nil && $0.keys.dtype == .bfloat16 })
        {
            let posScalar =
                devicePositions?.reshaped(1).asType(.int32)
                ?? MLXArray([Int32(positions[0])])
            let emb = Inkling2DSparkKernels.embedBlockRMSKernel(
                [anchors, maskEmbedding, layers[0].inputNorm.weight, epsArr],
                grid: (288, 8, 1), threadGroup: (288, 1, 1),
                outputShapes: [[1, 8, 2304], [1, 8, 2304]],
                outputDTypes: [.bfloat16, .bfloat16])
            var residual = emb[0]
            var h = emb[1]
            var x = residual
            let cap0 = contexts[0].keys.dim(2)
            let existing0 = min(contextLength ?? cap0, cap0)
            let hasProj = (projectedContexts != nil && acceptedNew != nil)
            let nProj0 = hasProj ? projectedContexts![0].keys.dim(2) : 0
            let accScalar = hasProj ? acceptedNew!.reshaped(1).asType(.int32) : noAccArr
            let sdpaMeta0 = MLXArray([Int32(existing0), Int32(cap0), Int32(nProj0)])

            for (index, layer) in layers.enumerated() {
                let fullRows = 0 ..< 8
                let rows = index == layers.count - 1 ? (lastPositions ?? fullRows) : fullRows
                let partial = rows.count != 8
                let n = rows.count
                if index > 0 {
                    (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
                }
                let fl = fused[index]
                let attn = layer.attention
                let q: MLXArray
                let k: MLXArray
                let v: MLXArray
                if !partial {
                    let qkv = fl.qkv.apply(h)
                    let split = Inkling2DSparkKernels.qkvNormRopeSplitKernel(
                        [qkv, attn.qNorm.weight, attn.kNorm.weight, invFreqs, posScalar, epsArr],
                        grid: (40 * 32, 8, 1), threadGroup: (32, 1, 1),
                        outputShapes: [[1, 24, 8, 128], [1, 8, 8, 128], [1, 8, 8, 128]],
                        outputDTypes: [.bfloat16, .bfloat16, .bfloat16])
                    q = split[0]; k = split[1]; v = split[2]
                } else {
                    let qRaw = attn.qProj(h[0..., rows, 0...])
                    q = Inkling2DSparkKernels.qNormRopeKernel(
                        [qRaw, attn.qNorm.weight, invFreqs, posScalar, epsArr],
                        template: [("SHIFT", rows.lowerBound)],
                        grid: (24 * 32, n, 1), threadGroup: (32, 1, 1),
                        outputShapes: [[1, 24, n, 128]], outputDTypes: [.bfloat16])[0]
                    let kvRaw = fl.kv.apply(h)
                    let kvSplit = Inkling2DSparkKernels.kvNormRopeSplitKernel(
                        [kvRaw, attn.kNorm.weight, invFreqs, posScalar, epsArr],
                        grid: (16 * 32, 8, 1), threadGroup: (32, 1, 1),
                        outputShapes: [[1, 8, 8, 128], [1, 8, 8, 128]],
                        outputDTypes: [.bfloat16, .bfloat16])
                    k = kvSplit[0]; v = kvSplit[1]
                }
                let ctx = contexts[index]
                let cap = ctx.keys.dim(2)
                let existing = min(contextLength ?? cap, cap)
                let pK = hasProj ? projectedContexts![index].keys : k
                let pV = hasProj ? projectedContexts![index].values : v
                let nProj = hasProj ? pK.dim(2) : 0
                let sdpaMeta =
                    (cap == cap0 && existing == existing0 && nProj == nProj0)
                    ? sdpaMeta0 : MLXArray([Int32(existing), Int32(cap), Int32(nProj)])
                let win = c.isLocal(layer: index) ? c.slidingWindowSize : 0
                let sdpaOut = Inkling2DSparkKernels.sdpaDraftBF16Kernel(
                    [q, ctx.keys, ctx.values, pK, pV, k, v, accScalar, sdpaMeta, scaleArr],
                    template: [("WIN", win)],
                    grid: (8 * 256, n, 1), threadGroup: (256, 1, 1),
                    outputShapes: [[1, n, 3072]], outputDTypes: [.bfloat16])[0]
                let attended = attn.oProj(sdpaOut)
                (h, residual) = addNorm(
                    attended, partial ? residual[0..., rows, 0...] : residual,
                    layer.postAttentionNorm.weight)
                let gu = fl.gu.apply(h)
                let act = Inkling2DSparkKernels.swigluBF16Kernel(
                    [gu],
                    grid: (1152, n, 1), threadGroup: (128, 1, 1),
                    outputShapes: [[1, n, 9216]], outputDTypes: [.bfloat16])[0]
                let mlpOut = layer.mlp.downProj(act)
                if index == layers.count - 1, partial {
                    return addNorm(mlpOut, residual, norm.weight).0
                }
                x = mlpOut
            }
            return addNorm(x, residual, norm.weight).0
        }

        let masks = broadcast(
            maskEmbedding.reshaped(1, 1, c.hiddenSize),
            to: [batch, block - 1, c.hiddenSize])
        var x = concatenated(
            [anchors.reshaped(batch, 1, c.hiddenSize).asType(dtype), masks], axis: 1)
        var residual = x
        var h = inkling2DSparkRMS(x, layers[0].inputNorm.weight, eps: eps).asType(dtype)
        let offsets =
            devicePositions?.reshaped(batch).asType(.int32)
            ?? MLXArray(positions.map { Int32($0) })
        let scale = 1 / Float(c.headDim).squareRoot()
        for (index, layer) in layers.enumerated() {
            let fullRows = 0 ..< block
            let rows = index == layers.count - 1 ? (lastPositions ?? fullRows) : fullRows
            let partial = rows.count != block
            let n = rows.count
            if index > 0 {
                (h, residual) = addNorm(x, residual, layer.inputNorm.weight)
            }
            let attention = layer.attention
            var q = attention.qProj(partial ? h[0..., rows, 0...] : h)
                .reshaped(batch, n, c.numAttentionHeads, c.headDim)
            var k = attention.kProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
            let v = attention.vProj(h).reshaped(batch, block, c.numKeyValueHeads, c.headDim)
                .transposed(0, 2, 1, 3)
            q = inkling2DSparkRMS(q, attention.qNorm.weight, eps: eps).asType(dtype)
                .transposed(0, 2, 1, 3)
            k = inkling2DSparkRMS(k, attention.kNorm.weight, eps: eps).asType(dtype)
                .transposed(0, 2, 1, 3)
            let shift = rows.lowerBound
            if batch == 1, devicePositions == nil {
                q = rope(q, offset: positions[0] + shift)
                k = rope(k, offset: positions[0])
            } else {
                q = rope(q, offsets: offsets + MLXArray(Int32(shift)))
                k = rope(k, offsets: offsets)
            }
            let context = contexts[index]
            let keys = concatenated([context.keys, k], axis: 2)
            let values = concatenated([context.values, v], axis: 2)
            var mask = context.mask
            if partial, let m = mask, m.ndim == 4, m.dim(2) == block {
                mask = m[0..., 0..., rows, 0...]
            }
            let output = MLXFast.scaledDotProductAttention(
                queries: q, keys: keys, values: values, scale: scale, mask: mask)
            let attended = attention.oProj(
                output.transposed(0, 2, 1, 3).reshaped(batch, n, -1))
            (h, residual) = addNorm(
                attended, partial ? residual[0..., rows, 0...] : residual,
                layer.postAttentionNorm.weight)
            if index == layers.count - 1, partial {
                return addNorm(layer.mlp(h), residual, norm.weight).0
            }
            x = layer.mlp(h)
        }
        return addNorm(x, residual, norm.weight).0
    }

    // MARK: Markov head

    func markovFeatures(_ features: MLXArray) -> MLXArray {
        mixFeatures(
            features, row: configuration.numHiddenLayers,
            weight: markovHead.featureNorm.weight)
    }

    func markovPlan(rows: MLXArray, markovFeatures: MLXArray, head: Inkling2DSparkFoldedHead)
        -> Inkling2DSparkMarkovPlan
    {
        let (batch, steps, hidden) = (rows.dim(0), rows.dim(1), rows.dim(2))
        let flat = rows.reshaped(batch * steps, hidden)
        let context: MLXArray
        if batch == 1, (1 ... 7).contains(steps), hidden == 2304,
            rows.dtype == .bfloat16, markovFeatures.dtype == .bfloat16,
            let wRow = rnnRowWeightBF16, let wFeat = rnnFeatWeightBF16,
            let bias = rnnBias, let stepArrs = stepsScalars, steps <= stepArrs.count
        {
            context = Inkling2DSparkKernels.markovContextKernel(
                [rows, markovFeatures, wRow, wFeat, bias, stepArrs[steps - 1]],
                grid: (96 * 128, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, steps, 768]], outputDTypes: [.float32])[0]
        } else {
            let f = broadcast(
                markovFeatures.reshaped(batch, 1, hidden), to: [batch, steps, hidden])
            let inputs = concatenated([rows, f], axis: -1).asType(.float32)
            context = rnnBias! + matmul(inputs, rnnContextWeight!)
        }
        if let certified = head.certified, flat.dtype == .bfloat16,
            batch * steps <= Inkling2DSparkCertifiedUnembed.rowLimit,
            certified.head.columns == hidden, certified.head.rows == head.unembedding.dim(0)
        {
            let bounds = certified.head.proxyBounds(
                flat, proxy: .int6, envelope: certified.identity)
            return .init(
                baseLogits: nil, context: context, rows: rows,
                lower: bounds.lower.reshaped(batch, steps, -1),
                upper: bounds.upper.reshaped(batch, steps, -1))
        }
        let base: MLXArray
        if let proxyHead = head.proxyHead, flat.dtype == .bfloat16,
            (1 ... 64).contains(batch * steps),
            proxyHead.columns == hidden, proxyHead.rows == head.unembedding.dim(0)
        {
            if let shortlist = head.shortlist {
                let listed = proxyHead.proxyDot(flat, rows: shortlist.rows)
                return .init(
                    baseLogits: nil, context: context,
                    listedLogits: listed.reshaped(batch, steps, -1))
            }
            base = proxyHead.proxyDot(flat).reshaped(batch, steps, -1)
        } else {
            base = Self.baseProduct(flat, head.unembedding).reshaped(batch, steps, -1)
        }
        return .init(baseLogits: base, context: context)
    }

    func proposeShortlistMarkovChain(
        rows: MLXArray, lastFeatures: MLXArray, seed: MLXArray, head: Inkling2DSparkFoldedHead
    ) -> MLXArray? {
        let c = configuration
        let steps = rows.dim(1)
        guard rows.ndim == 3, rows.dim(0) == 1, (1 ... 7).contains(steps),
            rows.dim(2) == 2304, rows.dtype == .bfloat16,
            c.markovRank == 256, c.vocabularySize >= 4096,
            head.certified == nil,
            markovHead.tokenEmbedding.weight.dtype == .bfloat16,
            let rnnStateW = rnnStateWeightBF16,
            let wRow = rnnRowWeightBF16, let wFeat = rnnFeatWeightBF16,
            let bias = rnnBias, let dummyMap = dummyTokenMap,
            let stepArrs = stepsScalars, steps <= stepArrs.count
        else { return nil }

        let feat = markovFeatures(lastFeatures)
        let stepScalar = stepArrs[steps - 1]
        let context = Inkling2DSparkKernels.markovContextKernel(
            [rows, feat, wRow, wFeat, bias, stepScalar],
            grid: (96 * 128, 1, 1), threadGroup: (128, 1, 1),
            outputShapes: [[1, steps, 768]], outputDTypes: [.float32])[0]
        let flat = rows.reshaped(steps, 2304)

        if let sl = head.shortlist, let proxyHead = head.proxyHead,
            proxyHead.columns == 2304, proxyHead.rows == head.unembedding.dim(0),
            sl.groupSize == 64, sl.bits == 4,
            sl.foldScales.dtype == .bfloat16, sl.foldBiases.dtype == .bfloat16,
            sl.foldBias.dtype == .bfloat16
        {
            let listed = proxyHead.proxyDot(flat, rows: sl.rows)
            let m = listed.dim(1)
            let sp = 256
            let kk = sp * 4
            let top = Inkling2DSparkKernels.shortlistTopKBF16Kernel(
                [listed, sl.foldBias],
                template: [("N", m), ("V", m), ("SP", sp)],
                grid: ((sp / 4) * 128, steps, 1), threadGroup: (128, 1, 1),
                outputShapes: [[steps, kk], [steps, kk]],
                outputDTypes: [.uint32, .bfloat16])
            return Inkling2DSparkKernels.markovChainLoopQ4Kernel(
                [
                    context, seed.reshaped(1).asType(.int32),
                    markovHead.tokenEmbedding.weight, rnnStateW,
                    top[0], top[1],
                    sl.foldWeight, sl.foldScales, sl.foldBiases, sl.foldBias,
                    sl.rows, stepScalar,
                ],
                template: [("V", m), ("KK", kk), ("MAPPED", 1)],
                grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
                outputShapes: [[1, steps]], outputDTypes: [.int32])[0]
        }

        guard let q = head.foldWeightQuantized,
            head.foldQuantGroupSize == 64, head.foldQuantBits == 4,
            q.scales.dtype == .bfloat16, q.biases.dtype == .bfloat16,
            head.foldBias.dtype == .bfloat16
        else { return nil }
        let base =
            (head.proxyHead?.columns == 2304 && head.proxyHead?.rows == head.unembedding.dim(0))
            ? head.proxyHead!.proxyDot(flat) : Self.baseProduct(flat, head.unembedding)
        guard base.dtype == .bfloat16 else { return nil }
        let n = base.dim(1)
        let sp = 512
        let kk = sp * 4
        let top = Inkling2DSparkKernels.shortlistTopKBF16Kernel(
            [base, head.foldBias],
            template: [("N", n), ("V", c.vocabularySize), ("SP", sp)],
            grid: ((sp / 4) * 128, steps, 1), threadGroup: (128, 1, 1),
            outputShapes: [[steps, kk], [steps, kk]],
            outputDTypes: [.uint32, .bfloat16])
        return Inkling2DSparkKernels.markovChainLoopQ4Kernel(
            [
                context, seed.reshaped(1).asType(.int32),
                markovHead.tokenEmbedding.weight, rnnStateW,
                top[0], top[1],
                q.wq, q.scales, q.biases, head.foldBias,
                dummyMap, stepScalar,
            ],
            template: [("V", c.vocabularySize), ("KK", kk), ("MAPPED", 0)],
            grid: (1024, 1, 1), threadGroup: (1024, 1, 1),
            outputShapes: [[1, steps]], outputDTypes: [.int32])[0]
    }

    func warmShortlistMarkov(head: Inkling2DSparkFoldedHead) {
        let c = configuration
        let dummyRows = MLXArray.zeros([1, 1, c.hiddenSize], dtype: dtype)
        let dummyFeat = MLXArray.zeros([1, c.featureWidth], dtype: dtype)
        let dummySeed = MLXArray([Int32(0)])
        if let out = proposeShortlistMarkovChain(
            rows: dummyRows, lastFeatures: dummyFeat, seed: dummySeed, head: head)
        {
            eval(out)
        }
        if fusedLayers != nil {
            let dummyAnchor = MLXArray.zeros([1, c.hiddenSize], dtype: dtype)
            let dummyCtxK = MLXArray.zeros([1, c.numKeyValueHeads, 16, c.headDim], dtype: dtype)
            let dummyCtxV = MLXArray.zeros([1, c.numKeyValueHeads, 16, c.headDim], dtype: dtype)
            let (pk, pv) = contextKV(layer: 0, features: dummyFeat, start: 0)
            let bh = blockHidden(
                anchors: dummyAnchor, positions: [1],
                contexts: (0 ..< c.numHiddenLayers).map { _ in
                    (keys: dummyCtxK, values: dummyCtxV, mask: nil)
                },
                contextLength: 1,
                projectedContexts: (0 ..< c.numHiddenLayers).map { _ in (keys: pk, values: pv) },
                acceptedNew: dummySeed, lastPositions: 1 ..< 2, devicePositions: dummySeed)
            eval(bh)
        }
    }

    static func baseProduct(_ rows: MLXArray, _ unembedding: MLXArray) -> MLXArray {
        Inkling2Kernels.rowProduct(rows, transposedWeight: unembedding)
            ?? matmul(rows, unembedding.transposed())
    }

    func markovStep(state: MLXArray, previous: MLXArray, context: MLXArray) -> (
        state: MLXArray, latent: MLXArray
    ) {
        let r = configuration.markovRank
        let embedded = markovHead.tokenEmbedding(previous.reshaped(-1))
        let inputs = concatenated([state, embedded], axis: -1).asType(.float32)
        let raw = context + matmul(inputs, rnnStateWeight!)
        let gate = sigmoid(raw[0..., 0 ..< r].asType(dtype))
        let candidate = tanh(raw[0..., r ..< (2 * r)].asType(dtype))
        let out = raw[0..., (2 * r)...].asType(dtype)
        let next = gate * state + (1 - gate) * candidate
        return (next, tanh(out))
    }

    @inline(__always)
    private func foldBiasProduct(_ latent: MLXArray, head: Inkling2DSparkFoldedHead) -> MLXArray {
        if let q = head.foldWeightQuantized {
            return head.foldBias
                + quantizedMM(
                    latent.asType(q.scales.dtype), q.wq, scales: q.scales, biases: q.biases,
                    transpose: true, groupSize: head.foldQuantGroupSize, bits: head.foldQuantBits,
                    mode: .affine)
        }
        return addMM(head.foldBias, latent, head.foldWeight.transposed())
    }

    func draftLogits(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let c = configuration
        let bias = foldBiasProduct(latent, head: head)
        var logits = (base + bias).asType(.float32)
        if c.finalLogitSoftcapping > 0 {
            let cap = c.finalLogitSoftcapping
            logits = tanh(logits / cap) * cap
        }
        return logits.asType(dtype)[0..., 0 ..< c.vocabularySize]
    }

    func draftTokens(base: MLXArray, latent: MLXArray, head: Inkling2DSparkFoldedHead)
        -> MLXArray
    {
        let logits = base + foldBiasProduct(latent, head: head)
        let vocab = configuration.vocabularySize
        let sliced = logits.dim(1) == vocab ? logits : logits[0..., 0 ..< vocab]
        return argMax(sliced, axis: -1).asType(.int32)
    }

    func draftTokens(
        plan: Inkling2DSparkMarkovPlan, step: Int, latent: MLXArray,
        head: Inkling2DSparkFoldedHead
    ) -> MLXArray {
        if let shortlist = head.shortlist, let listed = plan.listedLogits {
            return shortlist.draftTokens(base: listed[0..., step, 0...], latent: latent)
        }
        guard let certified = head.certified, let lower = plan.lower, let upper = plan.upper,
            let rows = plan.rows
        else {
            return draftTokens(base: plan.baseLogits![0..., step, 0...], latent: latent, head: head)
        }
        let bias = foldBiasProduct(latent, head: head)
        return certified.select(
            rows: rows[0..., step, 0...], lower: lower[0..., step, 0...],
            upper: upper[0..., step, 0...], bias: bias)
    }

    func initialMarkovState(batch: Int) -> MLXArray {
        MLXArray.zeros([batch, configuration.markovRank], dtype: dtype)
    }

    // MARK: Whole proposal (reference path)

    func propose(
        anchor: MLXArray, position: Int, lastFeatures: MLXArray,
        contexts: [(keys: MLXArray, values: MLXArray, mask: MLXArray?)],
        target: any Inkling2DSparkTarget, head: Inkling2DSparkFoldedHead, depth: Int
    ) -> (drafts: MLXArray, hidden: MLXArray) {
        let anchors = target.dsparkNormedEmbedding(anchor.reshaped(1, 1)).reshaped(1, -1)
        let hidden = blockHidden(anchors: anchors, positions: [position], contexts: contexts)
        let plan = markovPlan(
            rows: hidden[0..., 1 ... depth, 0...], markovFeatures: markovFeatures(lastFeatures),
            head: head)
        var state = initialMarkovState(batch: 1)
        var previous = anchor.reshaped(1).asType(.int32)
        var drafts: [MLXArray] = []
        for step in 0 ..< depth {
            let next = markovStep(
                state: state, previous: previous, context: plan.context[0..., step, 0...])
            state = next.state
            previous = draftTokens(plan: plan, step: step, latent: next.latent, head: head)
            drafts.append(previous)
        }
        return (concatenated(drafts, axis: 0), hidden)
    }

    // MARK: Loading

    public func load(weights: [String: MLXArray]) throws {
        let expected = Set(parameters().flattened().map(\.0))
        let provided = Set(weights.keys)
        let missing = expected.subtracting(provided)
        let unexpected = provided.subtracting(expected)
        guard missing.isEmpty, unexpected.isEmpty else {
            throw Inkling2DSparkError.weights(
                "missing \(missing.sorted().prefix(8)), unexpected \(unexpected.sorted().prefix(8))"
            )
        }
        try update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
        eval(self)
        prepareDerivedWeights()
    }

    public static func load(directory: URL) throws -> Inkling2DSparkModel {
        let configuration = try Inkling2DSparkConfiguration.read(
            configURL: directory.appending(component: "config.json"))
        let model = Inkling2DSparkModel(configuration)
        let weights = try loadArrays(url: directory.appending(component: "mtp.safetensors"))
        try model.load(weights: weights)
        if Self.dsparkQuantEnabled {
            model.prepareFusedQuantizedLayers()
            model.applyDSparkQuantization()
            eval(model.parameters())
        }
        return model
    }
}
