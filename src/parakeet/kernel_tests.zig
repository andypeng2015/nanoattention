//! Headless Metal tests of every Parakeet kernel against plain CPU code, on
//! random data with shapes that leave tiles partly filled: 37 rows where a
//! tile is 32, widths that are the smallest the kernels take. No checkpoint
//! is needed: weights are synthesized into a Metal buffer in the layouts
//! the store binds (u8 codes with f16 scales and biases per 32 inputs, f16
//! dense, f32 vectors).
const std = @import("std");
const metal = @import("weights").metal;
const gpu = @import("gpu.zig");
const host = @import("host.zig");
const testing = std.testing;

fn bytesOf(buf: metal.Buffer) []u8 {
    const ptr: [*]u8 = @ptrCast(buf.floats().ptr);
    return ptr[0..buf.len];
}

fn fill(random: std.Random, out: []f32, amplitude: f32) void {
    for (out) |*v| v.* = (random.float(f32) - 0.5) * 2 * amplitude;
}

const rows = 37;
const padded = 64;

test "linear over affine 8-bit weights: plain, with bias and silu, and added to a residual" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 96;
    const m = 128;
    var prng: std.Random.DefaultPrng = .init(11);
    const random = prng.random();

    // The checkpoint: codes [m, n], scales and biases [m, n / 32] as f16, bias [m] as f32.
    const groups = n / 32;
    const codes_at = 0;
    const scales_at = m * n;
    const biases_at = scales_at + m * groups * 2;
    const bias_at = biases_at + m * groups * 2;
    const wbuf = try ctx.alloc((bias_at + m * 4 + 3) / 4);
    defer wbuf.deinit();
    const wb = bytesOf(wbuf);
    const w = try gpa.alloc(f32, m * n);
    defer gpa.free(w);
    const bias = try gpa.alloc(f32, m);
    defer gpa.free(bias);
    for (0..m * groups) |g| {
        const scale: f16 = @floatCast(0.002 + 0.004 * random.float(f32));
        const offset: f16 = @floatCast(@as(f32, scale) * -128.0);
        std.mem.writeInt(u16, wb[scales_at + g * 2 ..][0..2], @bitCast(scale), .little);
        std.mem.writeInt(u16, wb[biases_at + g * 2 ..][0..2], @bitCast(offset), .little);
        for (0..32) |e| {
            const code = random.int(u8);
            wb[codes_at + g * 32 + e] = code;
            w[g * 32 + e] = @as(f32, scale) * @as(f32, @floatFromInt(code)) + @as(f32, offset);
        }
    }
    fill(random, bias, 0.5);
    for (bias, 0..) |v, i| std.mem.writeInt(u32, wb[bias_at + i * 4 ..][0..4], @bitCast(v), .little);

    const arena = try ctx.alloc(padded * n + padded * m);
    defer arena.deinit();
    const x = arena.floats()[0 .. padded * n];
    const y = arena.floats()[padded * n ..][0 .. padded * m];
    fill(random, x, 1);
    const want = try gpa.alloc(f32, rows * m);
    defer gpa.free(want);

    var p: gpu.Params = .{ .w = codes_at, .s = scales_at, .b = biases_at, .bias = bias_at, .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m };
    const threads = (padded / gpu.tile_rows) * (m / gpu.tile_outputs) * gpu.tile_threads;

    // Plain: y = W x. Rows past `rows` are not written.
    @memset(y, -7);
    try gpu.dispatch(ctx, "pk_linear_q8", &.{ wbuf, arena }, &p, threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w, null, x, want, rows, n, m);
    for (want, y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
    try testing.expectEqual(@as(f32, -7), y[rows * m]);

    // Bias and silu in the store.
    p.flags = gpu.flag_bias | gpu.flag_silu;
    try gpu.dispatch(ctx, "pk_linear_q8", &.{ wbuf, arena }, &p, threads, gpu.tile_threads);
    try ctx.finish();
    host.linear(w, bias, x, want, rows, n, m);
    for (want, y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(host.silu(a), b, 2e-4);

    // Added to what is there, scaled: the residual.
    @memset(y, 0.25);
    p.flags = gpu.flag_bias | gpu.flag_add;
    p.scale = 0.5;
    try gpu.dispatch(ctx, "pk_linear_q8", &.{ wbuf, arena }, &p, threads, gpu.tile_threads);
    try ctx.finish();
    for (want, y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(0.25 + 0.5 * a, b, 2e-4);
}

test "linear over dense f16 weights" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 64;
    const m = 64;
    var prng: std.Random.DefaultPrng = .init(12);
    const random = prng.random();
    const wbuf = try ctx.alloc(m * n / 2);
    defer wbuf.deinit();
    const wb = bytesOf(wbuf);
    const w = try gpa.alloc(f32, m * n);
    defer gpa.free(w);
    for (w, 0..) |*v, i| {
        const h: f16 = @floatCast(random.float(f32) - 0.5);
        std.mem.writeInt(u16, wb[i * 2 ..][0..2], @bitCast(h), .little);
        v.* = h;
    }
    const arena = try ctx.alloc(padded * n + padded * m);
    defer arena.deinit();
    const x = arena.floats()[0 .. padded * n];
    const y = arena.floats()[padded * n ..][0 .. padded * m];
    fill(random, x, 1);
    const p: gpu.Params = .{ .w = 0, .rows = rows, .x = 0, .xs = n, .y = padded * n, .ys = m, .n = n, .m = m };
    try gpu.dispatch(ctx, "pk_linear_f16", &.{ wbuf, arena }, &p, (padded / gpu.tile_rows) * (m / gpu.tile_outputs) * gpu.tile_threads, gpu.tile_threads);
    try ctx.finish();
    const want = try gpa.alloc(f32, rows * m);
    defer gpa.free(want);
    host.linear(w, null, x, want, rows, n, m);
    for (want, y[0 .. rows * m]) |a, b| try testing.expectApproxEqAbs(a, b, 2e-4);
}

test "LayerNorm, in place and out of place" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 96;
    var prng: std.Random.DefaultPrng = .init(13);
    const random = prng.random();
    const wbuf = try ctx.alloc(2 * n);
    defer wbuf.deinit();
    const gamma = wbuf.floats()[0..n];
    const beta = wbuf.floats()[n..][0..n];
    fill(random, gamma, 1.5);
    fill(random, beta, 0.5);
    const arena = try ctx.alloc(2 * rows * n);
    defer arena.deinit();
    const x = arena.floats()[0 .. rows * n];
    const y = arena.floats()[rows * n ..][0 .. rows * n];
    fill(random, x, 3);
    var want: [rows * n]f32 = undefined;
    @memcpy(&want, x);
    host.layerNorm(&want, n, gamma, beta, 1e-5);

    var p: gpu.Params = .{ .bias = 0, .beta = n * 4, .rows = rows, .x = 0, .xs = n, .y = rows * n, .ys = n, .n = n, .eps = 1e-5 };
    try gpu.dispatch(ctx, "pk_layernorm", &.{ wbuf, arena }, &p, rows * 32, 32);
    try ctx.finish();
    for (want, y) |a, b| try testing.expectApproxEqAbs(a, b, 1e-4);
    p.y = 0;
    try gpu.dispatch(ctx, "pk_layernorm", &.{ wbuf, arena }, &p, rows * 32, 32);
    try ctx.finish();
    for (want, x) |a, b| try testing.expectApproxEqAbs(a, b, 1e-4);
}

test "GLU, and the depthwise conv with its edges reading zeros" {
    const ctx = try gpu.open();
    defer ctx.deinit();
    const n = 24;
    const taps = 9;
    var prng: std.Random.DefaultPrng = .init(14);
    const random = prng.random();
    const unused = try ctx.alloc(4);
    defer unused.deinit();
    const consts = try ctx.alloc(n * taps + n);
    defer consts.deinit();
    fill(random, consts.floats(), 0.6);
    const arena = try ctx.alloc(rows * 2 * n + rows * n + rows * n);
    defer arena.deinit();
    const wide = arena.floats()[0 .. rows * 2 * n];
    const gated = arena.floats()[rows * 2 * n ..][0 .. rows * n];
    const out = arena.floats()[rows * 3 * n ..][0 .. rows * n];
    fill(random, wide, 2);

    try gpu.dispatch(ctx, "pk_glu", &.{ unused, arena }, &.{ .rows = rows, .x = 0, .xs = 2 * n, .y = rows * 2 * n, .ys = n, .n = n }, rows * n, 64);
    try gpu.dispatch(ctx, "pk_dwconv", &.{ unused, arena, consts }, &.{ .rows = rows, .x = rows * 2 * n, .xs = n, .y = rows * 3 * n, .ys = n, .n = n, .m = taps, .z = 0 }, rows * n, 64);
    try ctx.finish();
    for (0..rows) |t| for (0..n) |ch| {
        const want = wide[t * 2 * n + ch] * host.sigmoid(wide[t * 2 * n + n + ch]);
        try testing.expectApproxEqAbs(want, gated[t * n + ch], 1e-5);
    };
    for (0..rows) |t| for (0..n) |ch| {
        var sum: f32 = consts.floats()[n * taps + ch];
        for (0..taps) |k| {
            const src = t + k;
            if (src < taps / 2 or src - taps / 2 >= rows) continue;
            sum += consts.floats()[ch * taps + k] * gated[(src - taps / 2) * n + ch];
        }
        try testing.expectApproxEqAbs(host.silu(sum), out[t * n + ch], 1e-4);
    };
}

test "relative-position attention: biased queries, dots, shifted softmax and the mix" {
    const gpa = testing.allocator;
    const ctx = try gpu.open();
    defer ctx.deinit();
    const T = 37;
    const Tp = 64;
    const heads = 3;
    const dim = 32;
    const d = heads * dim;
    const P = 2 * T - 1;
    const Pp = 96;
    var prng: std.Random.DefaultPrng = .init(15);
    const random = prng.random();
    const wbuf = try ctx.alloc(2 * d);
    defer wbuf.deinit();
    const bias_u = wbuf.floats()[0..d];
    const bias_v = wbuf.floats()[d..][0..d];
    fill(random, wbuf.floats(), 0.5);

    const Q = 0;
    const K = Q + Tp * d;
    const V = K + Tp * d;
    const PP = V + Tp * d;
    const QU = PP + Pp * d;
    const QV = QU + Tp * d;
    const AC = QV + Tp * d;
    const BD = AC + heads * Tp * Tp;
    const MIX = BD + heads * Tp * Pp;
    const arena = try ctx.alloc(MIX + Tp * d);
    defer arena.deinit();
    const mem = arena.floats();
    // Rows past the utterance are zeros, as the encoder leaves them.
    @memset(mem, 0);
    for ([_]usize{ Q, K, V }) |array| fill(random, mem[array..][0 .. T * d], 1);
    fill(random, mem[PP..][0 .. P * d], 1);
    const scale: f32 = 1.0 / @sqrt(@as(f32, dim));

    try gpu.dispatch(ctx, "pk_attn_bias", &.{ wbuf, arena }, &.{ .bias = 0, .beta = d * 4, .rows = Tp, .x = Q, .xs = d, .y = QU, .z = QV, .n = d }, Tp * d, 64);
    try gpu.dispatch(ctx, "pk_attn_dots", &.{ wbuf, arena }, &.{ .x = QU, .xs = d, .z = K, .zs = d, .y = AC, .n = Tp, .m = Tp, .heads = heads, .dim = dim }, heads * (Tp / 32) * (Tp / 32) * 64, 64);
    try gpu.dispatch(ctx, "pk_attn_dots", &.{ wbuf, arena }, &.{ .x = QV, .xs = d, .z = PP, .zs = d, .y = BD, .n = Tp, .m = Pp, .heads = heads, .dim = dim }, heads * (Tp / 32) * (Pp / 32) * 64, 64);
    try gpu.dispatch(ctx, "pk_attn_softmax", &.{ wbuf, arena }, &.{ .rows = T, .y = AC, .n = Tp, .m = Tp, .z = BD, .zs = Pp, .heads = heads, .scale = scale }, heads * Tp * 32, 32);
    try gpu.dispatch(ctx, "pk_attn_mix", &.{ wbuf, arena }, &.{ .x = AC, .n = Tp, .m = Tp, .z = V, .zs = d, .y = MIX, .ys = d, .heads = heads, .dim = dim }, heads * (Tp / 32) * (dim / 32) * 64, 64);
    try ctx.finish();

    const weights_row = try gpa.alloc(f32, T);
    defer gpa.free(weights_row);
    for (0..heads) |h| for (0..T) |i| {
        var top: f32 = -std.math.inf(f32);
        for (weights_row, 0..) |*s, j| {
            var sum: f32 = 0;
            for (0..dim) |e| {
                const q = mem[Q + i * d + h * dim + e];
                sum += (q + bias_u[h * dim + e]) * mem[K + j * d + h * dim + e];
                sum += (q + bias_v[h * dim + e]) * mem[PP + (j + T - 1 - i) * d + h * dim + e];
            }
            s.* = sum * scale;
            top = @max(top, s.*);
        }
        var total: f32 = 0;
        for (weights_row) |*s| {
            s.* = @exp(s.* - top);
            total += s.*;
        }
        for (weights_row, 0..) |s, j| try testing.expectApproxEqAbs(s / total, mem[AC + (h * Tp + i) * Tp + j], 2e-5);
        // Keys past the utterance weigh nothing.
        try testing.expectEqual(@as(f32, 0), mem[AC + (h * Tp + i) * Tp + T]);
        for (0..dim) |e| {
            var want: f32 = 0;
            for (weights_row, 0..) |s, j| want += s / total * mem[V + j * d + h * dim + e];
            try testing.expectApproxEqAbs(want, mem[MIX + i * d + h * dim + e], 1e-4);
        }
    };
}
