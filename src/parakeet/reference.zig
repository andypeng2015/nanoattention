//! The Parakeet encoder on the host, in float32, written straight from the
//! model's definition (NeMo's ConformerEncoder with dw_striding subsampling
//! and Transformer-XL relative attention). It is the reference the Metal
//! path is checked against, stage by stage, and it is what `parakeet
//! transcribe --reference` runs. Weights are read out of the checkpoint a
//! layer at a time; nothing is cached, so it is slow and small.
//!
//! Activations are frame-major: row t of a [T, width] array is frame t.
const std = @import("std");
const Config = @import("config.zig").Config;
const host = @import("host.zig");

pub const norm_eps: f32 = 1e-5;

/// Frames left after one stride-2, kernel-3, pad-1 convolution.
pub fn halved(n: usize) usize {
    return (n - 1) / 2 + 1;
}

/// Encoder frames for `frames` mel frames: three halvings (80 ms each).
pub fn encodedFrames(frames: usize) usize {
    return halved(halved(halved(frames)));
}

pub const Reference = struct {
    gpa: std.mem.Allocator,
    store: *const host.Store,
    c: *const Config,

    /// The encoder's output for `frames` mel frames: [encodedFrames, d_model],
    /// the caller's to free.
    pub fn encode(r: Reference, mel: []const f32, frames: usize) ![]f32 {
        const x = try r.subsample(mel, frames);
        errdefer r.gpa.free(x);
        const T = encodedFrames(frames);
        const pe = try positions(r.gpa, T, r.c.d_model);
        defer r.gpa.free(pe);
        for (0..r.c.layers) |layer| try r.block(layer, x, T, pe);
        return x;
    }

    /// dw_striding: the mel image [frames, mels] through three stride-2
    /// stages of 256 channels to [T, mels/8 * 256], then a projection to
    /// d_model, scaled by sqrt(d_model).
    pub fn subsample(r: Reference, mel: []const f32, frames: usize) ![]f32 {
        const gpa = r.gpa;
        const C = r.c.sub_channels;
        const d = r.c.d_model;
        const t1 = halved(frames);
        const t2 = halved(t1);
        const t3 = halved(t2);
        const f0: usize = r.c.mels;
        const f1 = halved(f0);
        const f2 = halved(f1);
        const f3 = halved(f2);

        // conv.0: one channel in, C out, then ReLU. Channel-last from here.
        const w0 = try r.get("enc.pre_encode.conv.0.weight", &.{ C, 1, 3, 3 });
        defer gpa.free(w0);
        const b0 = try r.get("enc.pre_encode.conv.0.bias", &.{C});
        defer gpa.free(b0);
        const a0 = try gpa.alloc(f32, t1 * f1 * C);
        defer gpa.free(a0);
        for (0..t1) |t| for (0..f1) |f| {
            const out = a0[(t * f1 + f) * C ..][0..C];
            @memcpy(out, b0);
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > frames or sf < 1 or sf > f0) continue;
                const v = mel[(st - 1) * f0 + (sf - 1)];
                for (out, 0..) |*o, ch| o.* += w0[ch * 9 + kh * 3 + kw] * v;
            };
            for (out) |*o| o.* = @max(0, o.*);
        };

        const a1 = try r.depthwise("enc.pre_encode.conv.2", a0, t1, f1, t2, f2);
        defer gpa.free(a1);
        const a2 = try r.pointwise("enc.pre_encode.conv.3", a1, t2 * f2);
        defer gpa.free(a2);
        const a3 = try r.depthwise("enc.pre_encode.conv.5", a2, t2, f2, t3, f3);
        defer gpa.free(a3);
        const a4 = try r.pointwise("enc.pre_encode.conv.6", a3, t3 * f3);
        defer gpa.free(a4);

        // Each frame's [C, f3] image as one vector, channel-major.
        const flat = try gpa.alloc(f32, t3 * C * f3);
        defer gpa.free(flat);
        for (0..t3) |t| for (0..f3) |f| for (0..C) |ch| {
            flat[t * C * f3 + ch * f3 + f] = a4[(t * f3 + f) * C + ch];
        };
        const w = try r.get("enc.pre_encode.out.weight", &.{ d, C * f3 });
        defer gpa.free(w);
        const b = try r.get("enc.pre_encode.out.bias", &.{d});
        defer gpa.free(b);
        const x = try gpa.alloc(f32, t3 * d);
        host.linear(w, b, flat, x, t3, C * f3, d);
        const xscale = @sqrt(@as(f32, @floatFromInt(d)));
        for (x) |*v| v.* *= xscale;
        return x;
    }

    /// A 3x3 stride-2 depthwise convolution over a [t, f, C] image.
    fn depthwise(r: Reference, comptime prefix: []const u8, in: []const f32, t_in: usize, f_in: usize, t_out: usize, f_out: usize) ![]f32 {
        const C = r.c.sub_channels;
        const w = try r.get(prefix ++ ".weight", &.{ C, 1, 3, 3 });
        defer r.gpa.free(w);
        const b = try r.get(prefix ++ ".bias", &.{C});
        defer r.gpa.free(b);
        const out = try r.gpa.alloc(f32, t_out * f_out * C);
        for (0..t_out) |t| for (0..f_out) |f| {
            const o = out[(t * f_out + f) * C ..][0..C];
            @memcpy(o, b);
            for (0..3) |kh| for (0..3) |kw| {
                const st = 2 * t + kh;
                const sf = 2 * f + kw;
                if (st < 1 or st > t_in or sf < 1 or sf > f_in) continue;
                const src = in[((st - 1) * f_in + (sf - 1)) * C ..][0..C];
                for (o, src, 0..) |*v, s, ch| v.* += w[ch * 9 + kh * 3 + kw] * s;
            };
        };
        return out;
    }

    /// A 1x1 convolution over `rows` pixels of C channels, then ReLU.
    fn pointwise(r: Reference, comptime prefix: []const u8, in: []const f32, rows: usize) ![]f32 {
        const C = r.c.sub_channels;
        const w = try r.get(prefix ++ ".weight", &.{ C, C, 1, 1 });
        defer r.gpa.free(w);
        const b = try r.get(prefix ++ ".bias", &.{C});
        defer r.gpa.free(b);
        const out = try r.gpa.alloc(f32, rows * C);
        host.linear(w, b, in, out, rows, C, C);
        for (out) |*v| v.* = @max(0, v.*);
        return out;
    }

    /// One conformer block, in place on x [T, d_model].
    pub fn block(r: Reference, layer: usize, x: []f32, T: usize, pe: []const f32) !void {
        try r.feedForward(layer, "ff1", x, T);
        try r.attention(layer, x, T, pe);
        try r.convolution(layer, x, T);
        try r.feedForward(layer, "ff2", x, T);
        const g = try r.layerTensor(layer, "norm_out.weight", &.{r.c.d_model});
        defer r.gpa.free(g);
        const b = try r.layerTensor(layer, "norm_out.bias", &.{r.c.d_model});
        defer r.gpa.free(b);
        host.layerNorm(x, r.c.d_model, g, b, norm_eps);
    }

    /// x += 0.5 * W2 silu(W1 LN(x) + b1) + b2.
    pub fn feedForward(r: Reference, layer: usize, comptime which: []const u8, x: []f32, T: usize) !void {
        const gpa = r.gpa;
        const d = r.c.d_model;
        const ff = r.c.d_ff;
        const h = try r.normed(layer, "norm_" ++ which, x);
        defer gpa.free(h);
        const mid = try gpa.alloc(f32, T * ff);
        defer gpa.free(mid);
        try r.project(layer, which ++ ".linear1", h, mid, T, d, ff, true);
        for (mid) |*v| v.* = host.silu(v.*);
        const out = try gpa.alloc(f32, T * d);
        defer gpa.free(out);
        try r.project(layer, which ++ ".linear2", mid, out, T, ff, d, true);
        for (x, out) |*v, o| v.* += 0.5 * o;
    }

    /// x += Wout attn(LN(x)) + bout, with relative-position scores.
    pub fn attention(r: Reference, layer: usize, x: []f32, T: usize, pe: []const f32) !void {
        const gpa = r.gpa;
        const d = r.c.d_model;
        const H = r.c.heads;
        const D = r.c.headDim();
        const P = 2 * T - 1;
        const h = try r.normed(layer, "norm_attn", x);
        defer gpa.free(h);
        const q = try gpa.alloc(f32, T * d);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, T * d);
        defer gpa.free(k);
        const v = try gpa.alloc(f32, T * d);
        defer gpa.free(v);
        const p = try gpa.alloc(f32, P * d);
        defer gpa.free(p);
        try r.project(layer, "attn.linear_q", h, q, T, d, d, true);
        try r.project(layer, "attn.linear_k", h, k, T, d, d, true);
        try r.project(layer, "attn.linear_v", h, v, T, d, d, true);
        try r.project(layer, "attn.linear_pos", pe, p, P, d, d, false);
        const bias_u = try r.layerTensor(layer, "attn.pos_bias_u", &.{ H, D });
        defer gpa.free(bias_u);
        const bias_v = try r.layerTensor(layer, "attn.pos_bias_v", &.{ H, D });
        defer gpa.free(bias_v);

        const mixed = try gpa.alloc(f32, T * d);
        defer gpa.free(mixed);
        const scores = try gpa.alloc(f32, T);
        defer gpa.free(scores);
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        var qu: [256]f32 = undefined;
        var qv: [256]f32 = undefined;
        for (0..H) |head| {
            const at = head * D;
            for (0..T) |i| {
                for (0..D) |e| {
                    qu[e] = q[i * d + at + e] + bias_u[at + e];
                    qv[e] = q[i * d + at + e] + bias_v[at + e];
                }
                // Key j is i - j frames back: the table's row j - i + T - 1.
                var top: f32 = -std.math.inf(f32);
                for (scores, 0..) |*s, j| {
                    const content = host.dot(qu[0..D], k[j * d + at ..][0..D]);
                    const position = host.dot(qv[0..D], p[(j + T - 1 - i) * d + at ..][0..D]);
                    s.* = (content + position) * scale;
                    top = @max(top, s.*);
                }
                var total: f32 = 0;
                for (scores) |*s| {
                    s.* = @exp(s.* - top);
                    total += s.*;
                }
                const out = mixed[i * d + at ..][0..D];
                @memset(out, 0);
                for (scores, 0..) |s, j| {
                    const weight = s / total;
                    for (out, v[j * d + at ..][0..D]) |*o, value| o.* += weight * value;
                }
            }
        }
        const out = try gpa.alloc(f32, T * d);
        defer gpa.free(out);
        try r.project(layer, "attn.linear_out", mixed, out, T, d, d, true);
        for (x, out) |*a, o| a.* += o;
    }

    /// x += PW2 silu(BN(DW(GLU(PW1 LN(x))))).
    pub fn convolution(r: Reference, layer: usize, x: []f32, T: usize) !void {
        const gpa = r.gpa;
        const d = r.c.d_model;
        const K = r.c.conv_kernel;
        const h = try r.normed(layer, "norm_conv", x);
        defer gpa.free(h);
        const wide = try gpa.alloc(f32, T * 2 * d);
        defer gpa.free(wide);
        try r.project(layer, "conv.pointwise1", h, wide, T, d, 2 * d, true);
        // GLU: the first half gated by the second.
        const gated = try gpa.alloc(f32, T * d);
        defer gpa.free(gated);
        for (0..T) |t| for (0..d) |ch| {
            gated[t * d + ch] = wide[t * 2 * d + ch] * host.sigmoid(wide[t * 2 * d + d + ch]);
        };
        const fold = try r.foldedDepthwise(layer);
        defer gpa.free(fold.taps);
        defer gpa.free(fold.shift);
        const mid = try gpa.alloc(f32, T * d);
        defer gpa.free(mid);
        for (0..T) |t| for (0..d) |ch| {
            var sum: f32 = fold.shift[ch];
            for (0..K) |tap| {
                const src = t + tap;
                if (src < K / 2 or src - K / 2 >= T) continue;
                sum += fold.taps[ch * K + tap] * gated[(src - K / 2) * d + ch];
            }
            mid[t * d + ch] = host.silu(sum);
        };
        const out = try gpa.alloc(f32, T * d);
        defer gpa.free(out);
        try r.project(layer, "conv.pointwise2", mid, out, T, d, d, true);
        for (x, out) |*a, o| a.* += o;
    }

    pub const Folded = struct { taps: []f32, shift: []f32 };

    /// The depthwise conv with its bias and the batch norm's running
    /// statistics folded in: out = sum(taps * in) + shift.
    pub fn foldedDepthwise(r: Reference, layer: usize) !Folded {
        const gpa = r.gpa;
        const d = r.c.d_model;
        const K = r.c.conv_kernel;
        const taps = try r.layerTensor(layer, "conv.depthwise.weight", &.{ d, K });
        errdefer gpa.free(taps);
        const shift = try r.layerTensor(layer, "conv.depthwise.bias", &.{d});
        errdefer gpa.free(shift);
        const gamma = try r.layerTensor(layer, "conv.bn.weight", &.{d});
        defer gpa.free(gamma);
        const beta = try r.layerTensor(layer, "conv.bn.bias", &.{d});
        defer gpa.free(beta);
        const mean = try r.layerTensor(layer, "conv.bn.running_mean", &.{d});
        defer gpa.free(mean);
        const variance = try r.layerTensor(layer, "conv.bn.running_var", &.{d});
        defer gpa.free(variance);
        for (0..d) |ch| {
            const scale = gamma[ch] / @sqrt(variance[ch] + norm_eps);
            for (taps[ch * K ..][0..K]) |*w| w.* *= scale;
            shift[ch] = (shift[ch] - mean[ch]) * scale + beta[ch];
        }
        return .{ .taps = taps, .shift = shift };
    }

    /// LN(x) as a new array.
    fn normed(r: Reference, layer: usize, comptime norm: []const u8, x: []const f32) ![]f32 {
        const d = r.c.d_model;
        const g = try r.layerTensor(layer, norm ++ ".weight", &.{d});
        defer r.gpa.free(g);
        const b = try r.layerTensor(layer, norm ++ ".bias", &.{d});
        defer r.gpa.free(b);
        const h = try r.gpa.dupe(f32, x);
        host.layerNorm(h, d, g, b, norm_eps);
        return h;
    }

    fn project(r: Reference, layer: usize, comptime which: []const u8, x: []const f32, y: []f32, rows: usize, n: usize, m: usize, biased: bool) !void {
        const w = try r.layerTensor(layer, which ++ ".weight", &.{ m, n });
        defer r.gpa.free(w);
        const b: ?[]f32 = if (biased) try r.layerTensor(layer, which ++ ".bias", &.{m}) else null;
        defer if (b) |bias| r.gpa.free(bias);
        host.linear(w, b, x, y, rows, n, m);
    }

    pub fn layerTensor(r: Reference, layer: usize, comptime rest: []const u8, shape: []const usize) ![]f32 {
        var buf: [96]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "enc.blocks.{d}." ++ rest, .{layer});
        return host.tensor(r.gpa, r.store, name, shape);
    }

    fn get(r: Reference, name: []const u8, shape: []const usize) ![]f32 {
        return host.tensor(r.gpa, r.store, name, shape);
    }
};

/// The relative-position table for T frames: 2T - 1 rows of d sinusoids,
/// row i for the offset (T - 1) - i, from the furthest past key to the
/// furthest future one. The caller frees it.
pub fn positions(gpa: std.mem.Allocator, T: usize, d: usize) ![]f32 {
    const pe = try gpa.alloc(f32, (2 * T - 1) * d);
    for (0..2 * T - 1) |i| {
        const offset = @as(f32, @floatFromInt(T - 1)) - @as(f32, @floatFromInt(i));
        for (0..d / 2) |k| {
            const rate = @exp(@as(f32, @floatFromInt(2 * k)) * (-@log(@as(f32, 10000.0)) / @as(f32, @floatFromInt(d))));
            pe[i * d + 2 * k] = @sin(offset * rate);
            pe[i * d + 2 * k + 1] = @cos(offset * rate);
        }
    }
    return pe;
}

test "frame counts through the three stride-2 stages" {
    // The 11.0 s clip of the published numbers: 1100 mel frames, 138 encoder frames.
    try std.testing.expectEqual(@as(usize, 550), halved(1100));
    try std.testing.expectEqual(@as(usize, 138), encodedFrames(1100));
    try std.testing.expectEqual(@as(usize, 1), encodedFrames(2));
    try std.testing.expectEqual(@as(usize, 16), halved(halved(halved(128))));
}

test "the position table: offset zero in the middle, mirrored sines" {
    const gpa = std.testing.allocator;
    const pe = try positions(gpa, 5, 8);
    defer gpa.free(pe);
    // Row T - 1 is offset 0: sin 0, cos 1.
    try std.testing.expectEqual(@as(f32, 0), pe[4 * 8]);
    try std.testing.expectEqual(@as(f32, 1), pe[4 * 8 + 1]);
    // Row 0 is offset +4, row 8 offset -4.
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 4)), pe[0], 1e-6);
    try std.testing.expectApproxEqAbs(-pe[0], pe[8 * 8], 1e-6);
    try std.testing.expectApproxEqAbs(pe[1], pe[8 * 8 + 1], 1e-6);
}
