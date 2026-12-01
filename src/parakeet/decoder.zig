//! Parakeet's RNN-T head on the host: the prediction network (an embedding
//! and a stack of LSTM layers over the tokens emitted so far), the joint
//! network, and greedy decoding. Its matrices are small (640 wide), so it
//! runs on the CPU; a GPU launch per decoded symbol would cost more than
//! the arithmetic. Weights are dequantized to float32 once at load
//! (computing on the 8-bit codes in place was measured slower: widening a
//! code costs more than reading a float). The first layer's product with
//! a token's embedding depends only on the token, so it is computed once
//! per token and kept.
//!
//! Greedy RNN-T: at frame t take the best joint output for the current
//! predictor state; blank moves to the next frame, anything else is emitted
//! and advances the predictor. At most `max_symbols` are emitted per frame.
const std = @import("std");
const Config = @import("config.zig").Config;
const host = @import("host.zig");

pub const max_symbols = 10;
const max_layers = 4;

pub const Decoder = struct {
    gpa: std.mem.Allocator,
    c: *const Config,
    /// [vocab, hidden]: row r is token r.
    embed: []f32,
    /// Per layer: input and recurrent weights [4 * hidden, hidden] (gates
    /// i, f, g, o) and the two PyTorch biases summed.
    wx: [max_layers][]f32 = @splat(&.{}),
    wh: [max_layers][]f32 = @splat(&.{}),
    bias: [max_layers][]f32 = @splat(&.{}),
    /// Layer 0's input gates per token, Wx embed[token] + bias: filled as
    /// tokens are first seen (`seen`).
    first: []f32,
    seen: []bool,
    enc_w: []f32,
    enc_b: []f32,
    pred_w: []f32,
    pred_b: []f32,
    out_w: []f32,
    out_b: []f32,
    /// Shares out the products of a decoding step (`start` it once the
    /// decoder is where it stays).
    pool: host.Pool,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, store: *const host.Store, c: *const Config) !Decoder {
        if (c.pred_layers > max_layers) return error.UnsupportedPredictor;
        const H: usize = c.pred_hidden;
        const J: usize = c.joint_hidden;
        const V: usize = c.vocab_size;
        var d: Decoder = .{
            .gpa = gpa,
            .c = c,
            .embed = &.{},
            .first = &.{},
            .seen = &.{},
            .enc_w = &.{},
            .enc_b = &.{},
            .pred_w = &.{},
            .pred_b = &.{},
            .out_w = &.{},
            .out_b = &.{},
            .pool = .{ .io = io },
        };
        errdefer d.deinit();
        d.embed = try host.tensor(gpa, store, "pred.embed.weight", &.{ V, H });
        for (0..c.pred_layers) |l| {
            var buf: [64]u8 = undefined;
            d.wx[l] = try host.tensor(gpa, store, try std.fmt.bufPrint(&buf, "pred.lstm.{d}.wx.weight", .{l}), &.{ 4 * H, H });
            d.wh[l] = try host.tensor(gpa, store, try std.fmt.bufPrint(&buf, "pred.lstm.{d}.wh.weight", .{l}), &.{ 4 * H, H });
            d.bias[l] = try host.tensor(gpa, store, try std.fmt.bufPrint(&buf, "pred.lstm.{d}.bias", .{l}), &.{4 * H});
        }
        d.first = try gpa.alloc(f32, V * 4 * H);
        d.seen = try gpa.alloc(bool, V);
        @memset(d.seen, false);
        d.enc_w = try host.tensor(gpa, store, "joint.enc.weight", &.{ J, c.d_model });
        d.enc_b = try host.tensor(gpa, store, "joint.enc.bias", &.{J});
        d.pred_w = try host.tensor(gpa, store, "joint.pred.weight", &.{ J, H });
        d.pred_b = try host.tensor(gpa, store, "joint.pred.bias", &.{J});
        d.out_w = try host.tensor(gpa, store, "joint.out.weight", &.{ V, J });
        d.out_b = try host.tensor(gpa, store, "joint.out.bias", &.{V});
        return d;
    }

    pub fn deinit(d: *Decoder) void {
        d.pool.stop();
        const gpa = d.gpa;
        gpa.free(d.embed);
        for (0..max_layers) |l| {
            gpa.free(d.wx[l]);
            gpa.free(d.wh[l]);
            gpa.free(d.bias[l]);
        }
        gpa.free(d.first);
        gpa.free(d.seen);
        gpa.free(d.enc_w);
        gpa.free(d.enc_b);
        gpa.free(d.pred_w);
        gpa.free(d.pred_b);
        gpa.free(d.out_w);
        gpa.free(d.out_b);
    }

    /// Layer 0's input gates for `token` (null: the start, an input of zeros).
    fn firstGates(d: *Decoder, token: ?u32) []const f32 {
        const H: usize = d.c.pred_hidden;
        const tok = token orelse return d.bias[0];
        const row = d.first[tok * 4 * H ..][0 .. 4 * H];
        if (!d.seen[tok]) {
            host.matvec(d.wx[0], d.bias[0], d.embed[tok * H ..][0..H], row);
            d.seen[tok] = true;
        }
        return row;
    }

    /// The predictor's memory: each layer's hidden and cell vectors.
    const State = struct {
        h: [max_layers][]f32,
        c: [max_layers][]f32,
    };

    /// The token ids greedy decoding emits for the encoder output
    /// `enc` [T, d_model]. The caller frees them.
    pub fn decode(d: *Decoder, gpa: std.mem.Allocator, enc: []const f32, T: usize) ![]u32 {
        const H: usize = d.c.pred_hidden;
        const J: usize = d.c.joint_hidden;
        const V: usize = d.c.vocab_size;
        const L: usize = d.c.pred_layers;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();

        // The encoder's side of the joint, for every frame at once.
        const frames = try a.alloc(f32, T * J);
        host.linear(d.enc_w, d.enc_b, enc, frames, T, d.c.d_model, J);

        var state: State = undefined;
        var next: State = undefined;
        for (0..L) |l| {
            inline for (.{ &state, &next }) |s| {
                s.h[l] = try a.alloc(f32, H);
                s.c[l] = try a.alloc(f32, H);
                @memset(s.h[l], 0);
                @memset(s.c[l], 0);
            }
        }
        const gates = try a.alloc(f32, 4 * H);
        const recur = try a.alloc(f32, 4 * H);
        const pred = try a.alloc(f32, J);
        const hidden = try a.alloc(f32, J);
        const logits = try a.alloc(f32, V);

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        d.pool.begin();
        defer d.pool.end();
        var last: ?u32 = null;
        var stale = true;
        var t: usize = 0;
        var emitted: usize = 0;
        var steps: usize = 0;
        while (t < T) : (steps += 1) {
            if (steps > 16 * T + 1024) return error.DecodeDidNotEnd;
            if (stale) {
                // The predictor for the last token (zeros before the first):
                // its new state is kept only if this step emits.
                var input: []const f32 = &.{};
                for (0..L) |l| {
                    const from_input: []const f32 = if (l == 0) d.firstGates(last) else blk: {
                        d.pool.apply(d.wx[l], d.bias[l], input, gates);
                        break :blk gates;
                    };
                    d.pool.apply(d.wh[l], null, state.h[l], recur);
                    for (0..H) |i| {
                        const in = host.sigmoid(from_input[i] + recur[i]);
                        const forget = host.sigmoid(from_input[H + i] + recur[H + i]);
                        const cell = std.math.tanh(from_input[2 * H + i] + recur[2 * H + i]);
                        const outg = host.sigmoid(from_input[3 * H + i] + recur[3 * H + i]);
                        next.c[l][i] = forget * state.c[l][i] + in * cell;
                        next.h[l][i] = outg * std.math.tanh(next.c[l][i]);
                    }
                    input = next.h[l];
                }
                host.matvec(d.pred_w, d.pred_b, input, pred);
                stale = false;
            }
            for (hidden, frames[t * J ..][0..J], pred) |*o, f, g| o.* = @max(0, f + g);
            d.pool.apply(d.out_w, d.out_b, hidden, logits);
            var best: u32 = 0;
            for (logits, 0..) |v, i| if (v > logits[best]) {
                best = @intCast(i);
            };
            if (best == d.c.blank) {
                t += 1;
                emitted = 0;
                continue;
            }
            try out.append(gpa, best);
            last = best;
            std.mem.swap(State, &state, &next);
            stale = true;
            emitted += 1;
            if (emitted >= max_symbols) {
                t += 1;
                emitted = 0;
            }
        }
        return out.toOwnedSlice(gpa);
    }

    /// The text of token ids: SentencePiece pieces joined, each "▁" a
    /// space, runs of spaces collapsed, the ends trimmed; the unknown piece
    /// is left out. The caller frees it.
    pub fn text(d: *const Decoder, gpa: std.mem.Allocator, tokens: []const u32) ![]u8 {
        return detokenize(gpa, d.c.vocab, d.c.unknown, tokens);
    }
};

pub fn detokenize(gpa: std.mem.Allocator, vocab: []const []const u8, unknown: u32, tokens: []const u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (tokens) |tok| {
        if (tok == unknown or tok >= vocab.len) continue;
        var piece = vocab[tok];
        while (piece.len > 0) {
            if (std.mem.startsWith(u8, piece, "\xe2\x96\x81")) {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
                piece = piece[3..];
            } else if (piece[0] == ' ') {
                if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
                piece = piece[1..];
            } else {
                try out.append(gpa, piece[0]);
                piece = piece[1..];
            }
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') out.items.len -= 1;
    return out.toOwnedSlice(gpa);
}

test "pieces join into words; the unknown piece and stray spaces go" {
    const gpa = std.testing.allocator;
    const vocab = [_][]const u8{ "<unk>", "\xe2\x96\x81the", "re", "\xe2\x96\x81", ",", "\xe2\x96\x81And", "<blank>" };
    const got = try detokenize(gpa, &vocab, 0, &.{ 5, 4, 3, 3, 1, 2, 0, 1, 99 });
    defer gpa.free(got);
    try std.testing.expectEqualStrings("And, there the", got);
    const empty = try detokenize(gpa, &vocab, 0, &.{ 0, 3 });
    defer gpa.free(empty);
    try std.testing.expectEqualStrings("", empty);
}
