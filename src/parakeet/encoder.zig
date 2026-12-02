//! The Parakeet encoder on Metal: binds every weight to its bytes in the
//! mapped checkpoint once, then runs an utterance, mel features to encoder
//! frames, as one command buffer of launches over a float32 arena
//! (kernels.metal). The schedule is the model's definition, one launch per
//! operation; bias, activation and the residual add ride in the linear
//! kernel's store. Checked against reference.zig's host arithmetic.
//!
//! Arena arrays are row-major and padded to whole 32-row tiles.
//! Subsampling (images are pixel-major, 256 channels a pixel):
//!
//!   A1 = dw(relu(conv(MEL)));  A2 = relu(pw A1);  A3 = dw A2;
//!   A4 = relu(pw A3);  FLAT = each frame's pixels, channel-major;
//!   X = 32 (Wout FLAT + b)
//!
//! then each layer:
//!
//!   ff:    H = LN(X); MID = silu(W1 H + b); X += 0.5 (W2 MID + b)
//!   attn:  H = LN(X); Q, K, V = W H + b; PP = Wpos PE;
//!          QU, QV = Q + u, Q + v; AC = QU K', BD = QV PP' per head;
//!          AC = softmax(AC + shifted BD); MIX = AC V; X += Wout MIX + b
//!   conv:  H = LN(X); WIDE = Wpw1 H + b; G = glu(WIDE);
//!          CO = silu(dwconv(G)); X += Wpw2 CO + b
//!   ff, then X = LN(X).
const std = @import("std");
const weights = @import("weights");
const metal = weights.metal;
const Config = @import("config.zig").Config;
const gpu = @import("gpu.zig");
const reference = @import("reference.zig");

/// The longest utterance one pass takes, in encoder frames (80 ms each):
/// the attention's score arrays grow with its square.
pub const max_frames = 1536;

const Lin = struct {
    w: u64,
    s: u64 = 0,
    b: u64 = 0,
    bias: u64 = 0,
    n: u32,
    m: u32,
    kind: Kind,
    biased: bool,

    const Kind = enum { q8, f16, f32 };

    fn kernel(l: Lin) [:0]const u8 {
        return switch (l.kind) {
            .q8 => "pk_linear_q8",
            .f16 => "pk_linear_f16",
            .f32 => "pk_linear_f32",
        };
    }
};

/// The subsampling stage's weights: two 3x3 kernels and their biases per
/// conv, as byte offsets, and the three matrix products.
const Subsample = struct {
    conv0_w: u64,
    conv0_b: u64,
    dw2_w: u64,
    dw2_b: u64,
    pw3: Lin,
    dw5_w: u64,
    dw5_b: u64,
    pw6: Lin,
    out: Lin,
};

const Norm = struct { gamma: u64, beta: u64 };

const Layer = struct {
    norm_ff1: Norm,
    ff1a: Lin,
    ff1b: Lin,
    norm_attn: Norm,
    q: Lin,
    k: Lin,
    v: Lin,
    pos: Lin,
    out: Lin,
    bias_u: u64,
    bias_v: u64,
    norm_conv: Norm,
    pw1: Lin,
    pw2: Lin,
    /// Words into `consts`: the folded taps [d, kernel], then the shift [d].
    conv: u32,
    norm_ff2: Norm,
    ff2a: Lin,
    ff2b: Lin,
    norm_out: Norm,
};

pub const Encoder = struct {
    gpa: std.mem.Allocator,
    ctx: metal.Context,
    c: *const Config,
    /// The checkpoint, as the store mapped it.
    wbuf: metal.Buffer,
    consts: metal.Buffer,
    layers: []Layer,
    sub: Subsample,
    arena: ?metal.Buffer = null,
    arena_words: usize = 0,
    /// Relative offsets depend only on frame distance. The arena begins with
    /// the table for the longest utterance seen by this allocation.
    position_frames: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, ctx: metal.Context, store: *const weights.Store, c: *const Config) !Encoder {
        if (store.shards.items.len != 1) return error.UnsupportedCheckpointLayout;
        const d: usize = c.d_model;
        const K: usize = c.conv_kernel;
        var e: Encoder = .{
            .gpa = gpa,
            .ctx = ctx,
            .c = c,
            .wbuf = store.shards.items[0].buffer,
            .consts = try ctx.alloc(c.layers * (d * K + d)),
            .layers = try gpa.alloc(Layer, c.layers),
            .sub = undefined,
        };
        errdefer e.deinit();
        const ref: reference.Reference = .{ .gpa = gpa, .store = store, .c = c };
        const b: Binder = .{ .store = store, .wbuf = e.wbuf };
        const C: usize = c.sub_channels;
        e.sub = .{
            .conv0_w = try b.f32s("enc.pre_encode.conv.0.weight", &.{ C, 1, 3, 3 }),
            .conv0_b = try b.f32s("enc.pre_encode.conv.0.bias", &.{C}),
            .dw2_w = try b.f32s("enc.pre_encode.conv.2.weight", &.{ C, 1, 3, 3 }),
            .dw2_b = try b.f32s("enc.pre_encode.conv.2.bias", &.{C}),
            .pw3 = .{ .w = try b.f32s("enc.pre_encode.conv.3.weight", &.{ C, C, 1, 1 }), .bias = try b.f32s("enc.pre_encode.conv.3.bias", &.{C}), .n = @intCast(C), .m = @intCast(C), .kind = .f32, .biased = true },
            .dw5_w = try b.f32s("enc.pre_encode.conv.5.weight", &.{ C, 1, 3, 3 }),
            .dw5_b = try b.f32s("enc.pre_encode.conv.5.bias", &.{C}),
            .pw6 = .{ .w = try b.f32s("enc.pre_encode.conv.6.weight", &.{ C, C, 1, 1 }), .bias = try b.f32s("enc.pre_encode.conv.6.bias", &.{C}), .n = @intCast(C), .m = @intCast(C), .kind = .f32, .biased = true },
            .out = try b.named("enc.pre_encode.out", C * (c.mels / 8), d, true),
        };
        if (C % gpu.tile_outputs != 0) return error.UnsupportedTensorLayout;
        for (e.layers, 0..) |*l, i| {
            const ff: usize = c.d_ff;
            // The conv's batch norm is folded on the host, once.
            const fold = try ref.foldedDepthwise(i);
            defer gpa.free(fold.taps);
            defer gpa.free(fold.shift);
            const at = i * (d * K + d);
            @memcpy(e.consts.floats()[at..][0 .. d * K], fold.taps);
            @memcpy(e.consts.floats()[at + d * K ..][0..d], fold.shift);
            l.* = .{
                .norm_ff1 = try b.norm(i, "norm_ff1", d),
                .ff1a = try b.linear(i, "ff1.linear1", d, ff, true),
                .ff1b = try b.linear(i, "ff1.linear2", ff, d, true),
                .norm_attn = try b.norm(i, "norm_attn", d),
                .q = try b.linear(i, "attn.linear_q", d, d, true),
                .k = try b.linear(i, "attn.linear_k", d, d, true),
                .v = try b.linear(i, "attn.linear_v", d, d, true),
                .pos = try b.linear(i, "attn.linear_pos", d, d, false),
                .out = try b.linear(i, "attn.linear_out", d, d, true),
                .bias_u = try b.dense(i, "attn.pos_bias_u", &.{ c.heads, c.headDim() }),
                .bias_v = try b.dense(i, "attn.pos_bias_v", &.{ c.heads, c.headDim() }),
                .norm_conv = try b.norm(i, "norm_conv", d),
                .pw1 = try b.linear(i, "conv.pointwise1", d, 2 * d, true),
                .pw2 = try b.linear(i, "conv.pointwise2", d, d, true),
                .conv = @intCast(at),
                .norm_ff2 = try b.norm(i, "norm_ff2", d),
                .ff2a = try b.linear(i, "ff2.linear1", d, ff, true),
                .ff2b = try b.linear(i, "ff2.linear2", ff, d, true),
                .norm_out = try b.norm(i, "norm_out", d),
            };
        }
        return e;
    }

    pub fn deinit(e: *Encoder) void {
        if (e.arena) |a| a.deinit();
        e.consts.deinit();
        e.gpa.free(e.layers);
    }

    /// The encoder's output for `mel` (`frames` rows of mel bins, as the
    /// front end writes them): [encodedFrames(frames), d_model], the
    /// caller's to free.
    pub fn encode(e: *Encoder, gpa: std.mem.Allocator, mel: []const f32, frames: usize) ![]f32 {
        const T = reference.encodedFrames(frames);
        if (frames < 2 or T > max_frames) return error.UtteranceTooLong;
        const c = e.c;
        const d: u32 = c.d_model;
        const ff: u32 = c.d_ff;
        const H: u32 = c.heads;
        const C: u32 = c.sub_channels;
        const rows: u32 = @intCast(T);
        const P: u32 = 2 * rows - 1;
        const Tp = pad(rows);
        const Pp = pad(P);
        // The image through the three halvings: frames by mel bins.
        const t0: u32 = @intCast(frames);
        const f0: u32 = c.mels;
        const t2: u32 = @intCast(reference.halved(reference.halved(frames)));
        const f2: u32 = @intCast(reference.halved(reference.halved(f0)));
        const f3: u32 = @intCast(reference.halved(f2));
        const px2 = t2 * f2;
        const px3 = rows * f3;

        // A shorter utterance takes a centered slice of the same sinusoids.
        // Permit a tiled read past the last valid row even for an unaligned slice.
        const position_frames = @max(rows, e.position_frames);
        const position_words = @as(usize, 2 * position_frames - 1 + gpu.tile_rows - 1) * d;
        const PE = @as(usize, position_frames - rows) * d;
        var at: usize = position_words;
        const X = take(&at, Tp * d);
        const Hn = take(&at, Tp * d);
        const MID = take(&at, Tp * ff);
        const Q = take(&at, Tp * d);
        const Kk = take(&at, Tp * d);
        const V = take(&at, Tp * d);
        const MIX = take(&at, Tp * d);
        const WIDE = take(&at, Tp * 2 * d);
        const G = take(&at, Tp * d);
        const CO = take(&at, Tp * d);
        const PP = take(&at, Pp * d);
        const QU = take(&at, Tp * d);
        const QV = take(&at, Tp * d);
        const AC = take(&at, @as(usize, H) * Tp * Tp);
        const BD = take(&at, @as(usize, H) * Tp * Pp);
        const MEL = take(&at, @as(usize, t0) * f0);
        const A1 = take(&at, @as(usize, pad(px2)) * C);
        const A2 = take(&at, @as(usize, pad(px2)) * C);
        const A3 = take(&at, @as(usize, pad(px3)) * C);
        const A4 = take(&at, @as(usize, pad(px3)) * C);
        const FLAT = take(&at, @as(usize, Tp) * C * f3);
        if (at > std.math.maxInt(u32)) return error.UtteranceTooLong;
        if (e.arena == null or e.arena_words < at) {
            if (e.arena) |a| a.deinit();
            e.arena = null;
            e.position_frames = 0;
            e.arena = try e.ctx.alloc(at);
            e.arena_words = at;
        }
        const arena = e.arena.?;
        const mem = arena.floats();
        @memcpy(mem[MEL..][0 .. frames * f0], mel[0 .. frames * f0]);
        // Rows past the utterance are computed by whole tiles: zeros, not stale words.
        @memset(mem[A1 + @as(usize, px2) * C ..][0 .. @as(usize, pad(px2) - px2) * C], 0);
        @memset(mem[A3 + @as(usize, px3) * C ..][0 .. @as(usize, pad(px3) - px3) * C], 0);
        @memset(mem[FLAT + T * C * f3 ..][0 .. (Tp - T) * C * f3], 0);
        // Rows of whole tiles past the utterance are read by the tiled
        // kernels: finite, so what they multiply into is ignorable.
        for ([_]usize{ X, Q, Kk, V, MIX }) |array| @memset(mem[array + T * d ..][0 .. (Tp - T) * d], 0);
        @memset(mem[PP + @as(usize, P) * d ..][0 .. @as(usize, Pp - P) * d], 0);
        if (position_frames != e.position_frames) {
            const pe = try reference.positions(gpa, position_frames, d);
            defer gpa.free(pe);
            @memcpy(mem[0..pe.len], pe);
            @memset(mem[pe.len..position_words], 0);
            e.position_frames = position_frames;
        }

        const s: Schedule = .{ .e = e, .arena = arena, .rows = rows };
        const u = &e.sub;
        try s.launch("pk_subsample_in", &.{ e.wbuf, arena }, .{
            .w = u.conv0_w,
            .bias = u.conv0_b,
            .s = u.dw2_w,
            .b = u.dw2_b,
            .rows = t2,
            .n = f2,
            .m = C,
            .x = @intCast(MEL),
            .zs = t0,
            .vs = f0,
            .y = @intCast(A1),
        }, @as(usize, px2) * C, 64);
        try s.linear(u.pw3, A1, A2, px2, gpu.flag_relu, 0);
        try s.launch("pk_dwconv2d", &.{ e.wbuf, arena }, .{
            .w = u.dw5_w,
            .bias = u.dw5_b,
            .rows = rows,
            .n = f3,
            .m = C,
            .x = @intCast(A2),
            .zs = t2,
            .vs = f2,
            .y = @intCast(A3),
        }, @as(usize, px3) * C, 64);
        try s.linear(u.pw6, A3, A4, px3, gpu.flag_relu, 0);
        try s.launch("pk_flatten", &.{ e.wbuf, arena }, .{ .rows = rows, .n = f3, .m = C, .x = @intCast(A4), .y = @intCast(FLAT), .ys = C * f3 }, @as(usize, rows) * C * f3, 64);
        // Scaled by sqrt(d_model) as it is stored.
        try s.linear(u.out, FLAT, X, rows, gpu.flag_scale, @sqrt(@as(f32, @floatFromInt(d))));

        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.headDim())));
        for (e.layers) |*l| {
            try s.norm(l.norm_ff1, X, Hn, d);
            try s.linear(l.ff1a, Hn, MID, rows, gpu.flag_silu, 0);
            try s.linear(l.ff1b, MID, X, rows, gpu.flag_add, 0.5);

            try s.norm(l.norm_attn, X, Hn, d);
            try s.linear(l.q, Hn, Q, rows, 0, 0);
            try s.linear(l.k, Hn, Kk, rows, 0, 0);
            try s.linear(l.v, Hn, V, rows, 0, 0);
            try s.linear(l.pos, PE, PP, P, 0, 0);
            try s.launch("pk_attn_bias", &.{ e.wbuf, arena }, .{ .bias = l.bias_u, .beta = l.bias_v, .rows = Tp, .x = @intCast(Q), .xs = d, .y = @intCast(QU), .z = @intCast(QV), .n = d }, @as(usize, Tp) * d, 64);
            try s.launch("pk_attn_dots", &.{ e.wbuf, arena }, .{ .x = @intCast(QU), .xs = d, .z = @intCast(Kk), .zs = d, .y = @intCast(AC), .n = Tp, .m = Tp, .heads = H, .dim = c.headDim() }, @as(usize, H) * (Tp / 32) * (Tp / 32) * 64, 64);
            try s.launch("pk_attn_dots", &.{ e.wbuf, arena }, .{ .x = @intCast(QV), .xs = d, .z = @intCast(PP), .zs = d, .y = @intCast(BD), .n = Tp, .m = Pp, .heads = H, .dim = c.headDim() }, @as(usize, H) * (Tp / 32) * (Pp / 32) * 64, 64);
            try s.launch("pk_attn_softmax", &.{ e.wbuf, arena }, .{ .rows = rows, .y = @intCast(AC), .n = Tp, .m = Tp, .z = @intCast(BD), .zs = Pp, .heads = H, .scale = scale }, @as(usize, H) * Tp * 32, 32);
            try s.launch("pk_attn_mix", &.{ e.wbuf, arena }, .{ .x = @intCast(AC), .n = Tp, .m = Tp, .z = @intCast(V), .zs = d, .y = @intCast(MIX), .ys = d, .heads = H, .dim = c.headDim() }, @as(usize, H) * (Tp / 32) * (c.headDim() / 32) * 64, 64);
            try s.linear(l.out, MIX, X, rows, gpu.flag_add, 1);

            try s.norm(l.norm_conv, X, Hn, d);
            try s.linear(l.pw1, Hn, WIDE, rows, 0, 0);
            try s.launch("pk_glu", &.{ e.wbuf, arena }, .{ .rows = rows, .x = @intCast(WIDE), .xs = 2 * d, .y = @intCast(G), .ys = d, .n = d }, @as(usize, rows) * d, 64);
            try s.launch("pk_dwconv", &.{ e.wbuf, arena, e.consts }, .{
                .rows = rows,
                .x = @intCast(G),
                .xs = d,
                .y = @intCast(CO),
                .ys = d,
                .n = d,
                .m = c.conv_kernel,
                .z = l.conv,
            }, @as(usize, rows) * d, 64);
            try s.linear(l.pw2, CO, X, rows, gpu.flag_add, 1);

            try s.norm(l.norm_ff2, X, Hn, d);
            try s.linear(l.ff2a, Hn, MID, rows, gpu.flag_silu, 0);
            try s.linear(l.ff2b, MID, X, rows, gpu.flag_add, 0.5);
            try s.norm(l.norm_out, X, X, d);
        }
        try e.ctx.finish();
        return gpa.dupe(f32, arena.floats()[X..][0 .. T * d]);
    }
};

fn pad(rows: u32) u32 {
    return (rows + gpu.tile_rows - 1) / gpu.tile_rows * gpu.tile_rows;
}

fn take(at: *usize, words: usize) usize {
    const start = at.*;
    at.* += words;
    return start;
}

/// One utterance's launches.
const Schedule = struct {
    e: *const Encoder,
    arena: metal.Buffer,
    rows: u32,

    fn launch(s: Schedule, kernel: [:0]const u8, buffers: []const metal.Buffer, p: gpu.Params, threads: usize, group: usize) !void {
        try gpu.dispatch(s.e.ctx, kernel, buffers, &p, threads, group);
    }

    fn norm(s: Schedule, n: Norm, x: usize, y: usize, d: u32) !void {
        try s.launch("pk_layernorm", &.{ s.e.wbuf, s.arena }, .{
            .bias = n.gamma,
            .beta = n.beta,
            .rows = s.rows,
            .x = @intCast(x),
            .xs = d,
            .y = @intCast(y),
            .ys = d,
            .n = d,
            .eps = reference.norm_eps,
        }, @as(usize, s.rows) * 32, 32);
    }

    /// y = W x over `rows` rows, with the bias the weight has, `flags`
    /// (silu, residual add) and the residual's scale.
    fn linear(s: Schedule, l: Lin, x: usize, y: usize, rows: u32, flags: u32, scale: f32) !void {
        const tiles = if (l.kind == .q8) gpu.q8Tiles(rows, l.m) else @as(usize, pad(rows) / gpu.tile_rows) * (l.m / gpu.tile_outputs);
        try s.launch(l.kernel(), &.{ s.e.wbuf, s.arena }, .{
            .w = l.w,
            .s = l.s,
            .b = l.b,
            .bias = l.bias,
            .rows = rows,
            .x = @intCast(x),
            .xs = l.n,
            .y = @intCast(y),
            .ys = l.m,
            .n = l.n,
            .m = l.m,
            .flags = flags | (if (l.biased) gpu.flag_bias else 0),
            .scale = scale,
        }, tiles * gpu.tile_threads, gpu.tile_threads);
    }
};

/// Checkpoint tensors as byte offsets into the mapped file.
const Binder = struct {
    store: *const weights.Store,
    wbuf: metal.Buffer,

    fn name(buf: []u8, layer: usize, comptime rest: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "enc.blocks.{d}." ++ rest, .{layer});
    }

    /// A dense f32 tensor, word aligned.
    fn f32s(b: Binder, tensor: []const u8, shape: []const usize) !u64 {
        const w = try b.store.get(tensor, shape);
        if (w.tensor.dtype != .f32 or w.tensor.offset % 4 != 0) return error.UnsupportedTensorLayout;
        return w.tensor.offset;
    }

    fn dense(b: Binder, layer: usize, comptime rest: []const u8, shape: []const usize) !u64 {
        var buf: [96]u8 = undefined;
        return b.f32s(try name(&buf, layer, rest), shape);
    }

    fn norm(b: Binder, layer: usize, comptime which: []const u8, d: usize) !Norm {
        return .{ .gamma = try b.dense(layer, which ++ ".weight", &.{d}), .beta = try b.dense(layer, which ++ ".bias", &.{d}) };
    }

    fn linear(b: Binder, layer: usize, comptime which: []const u8, n: usize, m: usize, biased: bool) !Lin {
        var buf: [96]u8 = undefined;
        return b.named(try name(&buf, layer, which), n, m, biased);
    }

    /// The matrix `prefix`.weight ([m, n], 8-bit affine or f16) and, if
    /// `biased`, `prefix`.bias.
    fn named(b: Binder, prefix: []const u8, n: usize, m: usize, biased: bool) !Lin {
        var buf: [112]u8 = undefined;
        const w = try b.store.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}), &.{ m, n });
        defer if (w.quant != null) b.store.allocator.free(w.tensor.shape);
        if (n % 32 != 0 or m % gpu.tile_outputs != 0) return error.UnsupportedTensorLayout;
        var l: Lin = .{ .w = w.tensor.offset, .n = @intCast(n), .m = @intCast(m), .kind = if (w.quant == null) .f16 else .q8, .biased = biased };
        if (w.quant) |q| {
            // The kernel reads 8-bit codes and f16 scales and biases, one pair per 32 inputs.
            if (q.bits != 8 or q.group_size != 32 or q.scale_dtype != 1 or q.bias_dtype != 1 or w.tensor.dtype != .u8 or
                q.scale_offset % 2 != 0 or q.bias_offset % 2 != 0) return error.UnsupportedTensorLayout;
            l.s = q.scale_offset;
            l.b = q.bias_offset;
        } else if (w.tensor.dtype != .f16 or w.tensor.offset % 2 != 0) return error.UnsupportedTensorLayout;
        if (biased) l.bias = try b.f32s(try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}), &.{m});
        return l;
    }
};
