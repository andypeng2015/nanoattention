// Parakeet's Metal kernels: the conformer encoder's operations over frame
// rows. Parameters arrive as one PK block at buffer index 8; buffers are
// bound whole (0: the mapped checkpoint, 1: the float32 arena, 2: constants
// folded at load) and every array is addressed by an offset from the block:
// bytes into the checkpoint, words into the arena and the constants.
//
// Activations are frame-major float32: row t of an array is frame t, `xs`
// words apart. Arrays are allocated in whole tiles of 32 rows; rows past
// `rows` hold nothing a real row reads.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct PK {
    ulong w;        // weights: u8 codes, or f16 values
    ulong s;        // affine scales (f16), one per 32 inputs of each output row
    ulong b;        // affine biases (f16), likewise
    ulong bias;     // f32 bias per output (PK_BIAS), or LayerNorm's gamma
    ulong beta;     // LayerNorm's beta; pos_bias_v for the scores
    uint rows;      // rows computed
    uint x;         // input, words into the arena
    uint xs;        // input row stride
    uint y;         // output
    uint ys;        // output row stride
    uint n;         // input width
    uint m;         // output width
    uint flags;
    uint z;         // a second input (keys; the conv's constants)
    uint zs;
    uint v;         // a third input (the position projections)
    uint vs;
    uint heads;
    uint dim;
    float scale;
    float eps;
};

constant uint PK_BIAS = 1;      // add the f32 bias vector
constant uint PK_SILU = 2;      // then x * sigmoid(x)
constant uint PK_ADD = 4;       // y += scale * result, instead of y = result
constant uint PK_RELU = 8;      // then max(x, 0)
constant uint PK_SCALE = 16;    // then x * scale (without PK_ADD)

inline float pk_silu(float x) { return x / (1.0f + exp(-x)); }

// One word: proves the library compiles and a launch reaches the GPU.
kernel void pk_probe(device float *arena [[buffer(0)]], constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    if (id < p.rows) arena[p.y + id] = float(id) * p.scale;
}

// ---- linear: y[t] = W x[t] (+ bias, silu, residual) ------------------------
//
// One threadgroup of 128 (four SIMD groups) computes a tile of 32 rows by 64
// outputs with the matrix units. Per block of 32 inputs the group stages the
// tile's 64 x 32 weights as float32 in threadgroup memory (each thread 16 of
// them: halves widened or float32 elements copied).
// each SIMD group then accumulates its 32 x 16 outputs from x, read straight
// from the arena, in 8 x 8 x 8 steps.
constant uint PK_K = 32;
constant uint PK_LD = PK_K + 8;     // staged tile's row pitch
constant uint PK_N = 64;
constant uint PK_M = 32;

template <uint DT>
inline void pk_linear_tile(const device uchar *wbuf, device float *arena, constant PK &p,
                           uint group, uint tid, uint simd, uint lane, threadgroup float *wt) {
    const uint tiles = p.m / PK_N;
    const uint r0 = group / tiles * PK_M, c0 = group % tiles * PK_N;
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    // This thread's share of the staging: 16 inputs of one output row.
    const uint to = tid / 2, tk = (tid % 2) * 16;
    const ulong orow = ulong(c0 + to);
    for (uint k = 0; k < p.n; k += PK_K) {
        threadgroup float *dst = wt + to * PK_LD + tk;
        if (DT == 1) {
            const device half *hw = reinterpret_cast<const device half *>(wbuf + p.w) + orow * p.n + k + tk;
            #pragma unroll
            for (uint e = 0; e < 16; ++e) dst[e] = float(hw[e]);
        } else {
            const device float *fw = reinterpret_cast<const device float *>(wbuf + p.w) + orow * p.n + k + tk;
            #pragma unroll
            for (uint e = 0; e < 16; ++e) dst[e] = fw[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kf = 0; kf < PK_K; kf += 8) {
            simdgroup_float8x8 af[4], bf[2];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], arena + p.x + ulong(r0 + i * 8) * p.xs + k + kf, p.xs);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], wt + (simd * 16 + j * 8) * PK_LD + kf, PK_LD, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j)
                simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // A thread holds two neighbouring outputs of each 8 x 8 result.
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const device float *bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = r0 + i * 8 + fr;
        if (row >= p.rows) continue;
        #pragma unroll
        for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e) {
            const uint col = c0 + simd * 16 + j * 8 + fc + e;
            float value = acc[i][j].thread_elements()[e];
            if (p.flags & PK_BIAS) value += bias[col];
            if (p.flags & PK_SILU) value = pk_silu(value);
            if (p.flags & PK_RELU) value = max(value, 0.0f);
            device float *out = arena + p.y + ulong(row) * p.ys + col;
            if (p.flags & PK_ADD) *out = *out + p.scale * value;
            else *out = (p.flags & PK_SCALE) ? value * p.scale : value;
        }
    }
}

#define PK_LINEAR(NAME, DT) \
    kernel void NAME(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]], \
                     constant PK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]], \
                     uint tid [[thread_index_in_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]], \
                     uint lane [[thread_index_in_simdgroup]]) { \
        threadgroup float wt[PK_N * PK_LD]; \
        pk_linear_tile<DT>(wbuf, arena, p, group.x, tid, simd, lane, wt); \
    }
PK_LINEAR(pk_linear_f16, 1)
PK_LINEAR(pk_linear_f32, 2)

// Q8 projections use an 8-frame by 32-output threadgroup. Each SIMD group
// computes one 8x8 result. A lane owns two neighboring output columns, so
// it can dequantize the matching two weights straight into the matrix
// fragment. Their scales and biases stay in registers for a full group of 32.
// This avoids a threadgroup-memory round trip and both barriers per K block.
kernel void pk_linear_q8(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                         constant PK &p [[buffer(8)]], uint3 group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint tiles = p.m / 32;
    const uint tile_row = group.x / tiles * 8;
    const uint tile_col = group.x % tiles * 32 + simd * 8;
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    const uint col = tile_col + fc;
    const device uchar *codes = wbuf + p.w + ulong(col) * p.n;
    const uint groups_per_row = p.n / 32;
    const device half *scales = reinterpret_cast<const device half *>(wbuf + p.s) + ulong(col) * groups_per_row;
    const device half *biases = reinterpret_cast<const device half *>(wbuf + p.b) + ulong(col) * groups_per_row;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < p.n; k += 32) {
        const uint g = k / 32;
        const float2 scale(scales[g], scales[g + groups_per_row]);
        const float2 bias(biases[g], biases[g + groups_per_row]);
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 x, w;
            simdgroup_load(x, arena + p.x + ulong(tile_row) * p.xs + k + kk, p.xs);
            const uint offset = k + kk + fr;
            const float2 value = float2(codes[offset], codes[p.n + offset]) * scale + bias;
            w.thread_elements()[0] = value.x;
            w.thread_elements()[1] = value.y;
            simdgroup_multiply_accumulate(acc, x, w, acc);
        }
    }
    const uint row = tile_row + fr;
    if (row >= p.rows) return;
    const device float *output_bias = reinterpret_cast<const device float *>(wbuf + p.bias);
    #pragma unroll
    for (uint e = 0; e < 2; ++e) {
        float value = acc.thread_elements()[e];
        if (p.flags & PK_BIAS) value += output_bias[col + e];
        if (p.flags & PK_SILU) value = pk_silu(value);
        if (p.flags & PK_RELU) value = max(value, 0.0f);
        device float *out = arena + p.y + ulong(row) * p.ys + col + e;
        if (p.flags & PK_ADD) *out += p.scale * value;
        else *out = (p.flags & PK_SCALE) ? value * p.scale : value;
    }
}

// ---- subsampling: the mel image to frames ------------------------------------
// Images are pixel-major: pixel (t, f) of an [T, F] image is row t * F + f,
// its channels the row's columns.
//
// The first two stages in one launch: conv 3x3 stride 2 of one channel to
// `m` (bias, relu), then depthwise 3x3 stride 2 (bias). Each output needs
// nine values of the first stage, each of them nine mel values, so the
// first stage's image (the largest array of the model) is never stored.
// Both stages pad with zeros: a first-stage pixel outside its image is 0.
// x: mel [zs frames, vs bins]; y: [rows, n] pixels of m channels;
// w: stage one's [m, 9], bias its [m]; s: stage two's [m, 9], b its [m].
kernel void pk_subsample_in(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                            constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint C = p.m;
    const uint ch = id % C, pix = id / C;
    const uint f = pix % p.n, t = pix / p.n;
    if (t >= p.rows) return;
    const int T0 = int(p.zs), F0 = int(p.vs);       // the mel image
    const int T1 = (T0 - 1) / 2 + 1, F1 = (F0 - 1) / 2 + 1;   // stage one's
    const device float *w0 = reinterpret_cast<const device float *>(wbuf + p.w) + ch * 9;
    const device float *w1 = reinterpret_cast<const device float *>(wbuf + p.s) + ch * 9;
    const float b0 = reinterpret_cast<const device float *>(wbuf + p.bias)[ch];
    float sum = reinterpret_cast<const device float *>(wbuf + p.b)[ch];
    for (int kh = 0; kh < 3; ++kh) for (int kw = 0; kw < 3; ++kw) {
        const int t1 = 2 * int(t) + kh - 1, f1 = 2 * int(f) + kw - 1;
        if (t1 < 0 || t1 >= T1 || f1 < 0 || f1 >= F1) continue;
        float a = b0;
        for (int ih = 0; ih < 3; ++ih) for (int iw = 0; iw < 3; ++iw) {
            const int t0 = 2 * t1 + ih - 1, f0 = 2 * f1 + iw - 1;
            if (t0 < 0 || t0 >= T0 || f0 < 0 || f0 >= F0) continue;
            a += w0[ih * 3 + iw] * arena[p.x + ulong(t0) * F0 + f0];
        }
        sum += w1[kh * 3 + kw] * max(a, 0.0f);
    }
    arena[p.y + ulong(pix) * C + ch] = sum;
}

// Depthwise 3x3 stride 2 (bias): x [zs, vs] pixels of m channels to
// y [rows, n] pixels. w: [m, 9]; bias: [m].
kernel void pk_dwconv2d(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                        constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint C = p.m;
    const uint ch = id % C, pix = id / C;
    const uint f = pix % p.n, t = pix / p.n;
    if (t >= p.rows) return;
    const int Ti = int(p.zs), Fi = int(p.vs);
    const device float *w = reinterpret_cast<const device float *>(wbuf + p.w) + ch * 9;
    float sum = reinterpret_cast<const device float *>(wbuf + p.bias)[ch];
    for (int kh = 0; kh < 3; ++kh) for (int kw = 0; kw < 3; ++kw) {
        const int ti = 2 * int(t) + kh - 1, fi = 2 * int(f) + kw - 1;
        if (ti < 0 || ti >= Ti || fi < 0 || fi >= Fi) continue;
        sum += w[kh * 3 + kw] * arena[p.x + (ulong(ti) * Fi + fi) * C + ch];
    }
    arena[p.y + ulong(pix) * C + ch] = sum;
}

// Each frame's [n bins, m channels] pixels as one channel-major vector:
// y[t, c * n + f] = x[t * n + f, c].
kernel void pk_flatten(device float *arena [[buffer(1)]], constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint width = p.n * p.m;
    const uint t = id / width, at = id % width;
    if (t >= p.rows) return;
    const uint ch = at / p.n, f = at % p.n;
    arena[p.y + ulong(t) * p.ys + at] = arena[p.x + (ulong(t) * p.n + f) * p.m + ch];
}

// ---- LayerNorm: y = gamma * (x - mean) / sqrt(var + eps) + beta ------------
// One SIMD group per row; lane L owns elements L, L + 32, ...
kernel void pk_layernorm(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                         constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint row = id / 32;
    if (row >= p.rows) return;
    const device float *x = arena + p.x + ulong(row) * p.xs;
    float sum = 0;
    for (uint i = lane; i < p.n; i += 32) sum += x[i];
    const float mean = simd_sum(sum) / float(p.n);
    float sq = 0;
    for (uint i = lane; i < p.n; i += 32) { const float d = x[i] - mean; sq += d * d; }
    const float inv = rsqrt(simd_sum(sq) / float(p.n) + p.eps);
    const device float *gamma = reinterpret_cast<const device float *>(wbuf + p.bias);
    const device float *beta = reinterpret_cast<const device float *>(wbuf + p.beta);
    device float *y = arena + p.y + ulong(row) * p.ys;
    for (uint i = lane; i < p.n; i += 32) y[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
}

// ---- GLU: y = x[:n] * sigmoid(x[n:]) ---------------------------------------
kernel void pk_glu(device float *arena [[buffer(1)]], constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint row = id / p.n, col = id % p.n;
    if (row >= p.rows) return;
    const device float *x = arena + p.x + ulong(row) * p.xs;
    arena[p.y + ulong(row) * p.ys + col] = x[col] / (1.0f + exp(-x[p.n + col]));
}

// ---- depthwise conv over time, batch norm folded in, then silu -------------
// consts at p.z: taps [n, m] then shift [n]; m taps centred on the frame,
// frames outside [0, rows) read as zero.
kernel void pk_dwconv(device float *arena [[buffer(1)]], const device float *consts [[buffer(2)]],
                      constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint row = id / p.n, col = id % p.n;
    if (row >= p.rows) return;
    const device float *taps = consts + p.z + ulong(col) * p.m;
    float sum = consts[p.z + ulong(p.n) * p.m + col];
    for (uint k = 0; k < p.m; ++k) {
        const int src = int(row) + int(k) - int(p.m / 2);
        if (src < 0 || src >= int(p.rows)) continue;
        sum += taps[k] * arena[p.x + ulong(src) * p.xs + col];
    }
    arena[p.y + ulong(row) * p.ys + col] = pk_silu(sum);
}

// ---- relative-position attention --------------------------------------------
// For head h, query i and key j:
//   s = ((q_i + u_h) . k_j + (q_i + v_h) . pos_(j - i + T - 1)) * scale
// with pos the projected position table, row r for the offset (T - 1) - r;
// then softmax over j, and y_i = sum_j a_ij v_j. Both dot products and the
// mix are matrix products over a head's 128 columns, so they run on the
// matrix units as the linear kernel does; the shift and the softmax are
// one pass over each score row.

// QU = Q + u and QV = Q + v, for every row of whole tiles: y at p.y and
// p.z, rows p.rows (padded), n wide; u at p.bias, v at p.beta.
kernel void pk_attn_bias(const device uchar *wbuf [[buffer(0)]], device float *arena [[buffer(1)]],
                         constant PK &p [[buffer(8)]], uint id [[thread_position_in_grid]]) {
    const uint row = id / p.n, col = id % p.n;
    if (row >= p.rows) return;
    const float q = arena[p.x + ulong(row) * p.xs + col];
    arena[p.y + ulong(row) * p.n + col] = q + reinterpret_cast<const device float *>(wbuf + p.bias)[col];
    arena[p.z + ulong(row) * p.n + col] = q + reinterpret_cast<const device float *>(wbuf + p.beta)[col];
}

// Dots: y[h, i, j] = x[i, h * dim ..] . z[j, h * dim ..] for i < rows
// (padded to tiles) and j < m (padded to tiles). One threadgroup of 64
// (two SIMD groups) computes 32 queries by 32 keys of one head, both sides
// read straight from the arena: the keys' side transposed.
// y is [heads][rows padded][m]; aux fields: n = padded rows.
kernel void pk_attn_dots(device float *arena [[buffer(1)]], constant PK &p [[buffer(8)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row_tiles = p.n / 32, col_tiles = p.m / 32;
    const uint per_head = row_tiles * col_tiles;
    const uint h = group.x / per_head, tile = group.x % per_head;
    if (h >= p.heads) return;
    const uint r0 = tile / col_tiles * 32, c0 = tile % col_tiles * 32 + simd * 16;
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device float *a = arena + p.x + ulong(r0) * p.xs + h * p.dim;
    const device float *b = arena + p.z + ulong(c0) * p.zs + h * p.dim;
    for (uint d = 0; d < p.dim; d += 8) {
        simdgroup_float8x8 af[4], bf[2];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], a + ulong(i * 8) * p.xs + d, p.xs);
        #pragma unroll
        for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], b + ulong(j * 8) * p.zs + d, p.zs, ulong2(0), true);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j)
            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    device float *y = arena + p.y + (ulong(h) * p.n + r0) * p.m + c0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e)
        y[ulong(i * 8 + fr) * p.m + j * 8 + fc + e] = acc[i][j].thread_elements()[e];
}

// Scores and softmax of each (head, query) row, in place in the content
// dots: a[h, i, j] = softmax_j((content[h, i, j] + position[h, i, j - i + T - 1]) * scale).
// Keys past the utterance, and whole rows past it, become zeros, so the mix
// can run over whole tiles. One SIMD group per row; lane L owns keys L, L + 32, ...
// y: content [heads][n][m]; z: position [heads][n][zs]; rows = T.
kernel void pk_attn_softmax(device float *arena [[buffer(1)]], constant PK &p [[buffer(8)]],
                            uint id [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint T = p.rows;
    const uint row = id / 32;
    const uint h = row / p.n, i = row % p.n;
    if (h >= p.heads) return;
    device float *s = arena + p.y + ulong(row) * p.m;
    if (i >= T) {
        for (uint j = lane; j < p.m; j += 32) s[j] = 0;
        return;
    }
    const device float *pos = arena + p.z + ulong(row) * p.zs + (T - 1 - i);
    float top = -INFINITY;
    for (uint j = lane; j < T; j += 32) {
        const float v = (s[j] + pos[j]) * p.scale;
        s[j] = v;
        top = max(top, v);
    }
    top = simd_max(top);
    float sum = 0;
    for (uint j = lane; j < T; j += 32) { const float e = exp(s[j] - top); s[j] = e; sum += e; }
    const float inv = 1.0f / simd_sum(sum);
    for (uint j = lane; j < p.m; j += 32) s[j] = j < T ? s[j] * inv : 0.0f;
}

// Mix: y[i, h * dim + c] = sum_j a[h, i, j] * z[j, h * dim + c], over whole
// tiles of queries and keys (the weights of keys past the utterance are
// zeros, and their values must be finite). One threadgroup of 64 computes
// 32 queries by 32 of a head's columns. x: a [heads][n][m]; z: values.
kernel void pk_attn_mix(device float *arena [[buffer(1)]], constant PK &p [[buffer(8)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint row_tiles = p.n / 32, col_tiles = p.dim / 32;
    const uint per_head = row_tiles * col_tiles;
    const uint h = group.x / per_head, tile = group.x % per_head;
    if (h >= p.heads) return;
    const uint r0 = tile / col_tiles * 32, c0 = h * p.dim + tile % col_tiles * 32 + simd * 16;
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device float *a = arena + p.x + (ulong(h) * p.n + r0) * p.m;
    const device float *v = arena + p.z + c0;
    for (uint k = 0; k < p.m; k += 8) {
        simdgroup_float8x8 af[4], bf[2];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) simdgroup_load(af[i], a + ulong(i * 8) * p.m + k, p.m);
        #pragma unroll
        for (uint j = 0; j < 2; ++j) simdgroup_load(bf[j], v + ulong(k) * p.zs + j * 8, p.zs);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j)
            simdgroup_multiply_accumulate(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    const uint fr = ((lane / 4) & 4) + (lane / 2) % 4;
    const uint fc = (((lane / 4) & 2) + lane % 2) * 2;
    device float *y = arena + p.y + ulong(r0) * p.ys + c0;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 2; ++j) for (uint e = 0; e < 2; ++e)
        y[ulong(i * 8 + fr) * p.ys + j * 8 + fc + e] = acc[i][j].thread_elements()[e];
}
