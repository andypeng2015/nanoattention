//! A Parakeet checkpoint's config.json (written by tools/parakeet_convert.py)
//! as the numbers the engine is built from. Fails closed: any field or
//! feature the engine does not implement is an error at load, not a wrong
//! transcript later. Only the RNN-T head with full (offline) attention, a
//! batch-normed conv module and an 8-bit group-32 affine checkpoint pass.
const std = @import("std");

pub const Config = struct {
    arena: std.heap.ArenaAllocator,
    // Encoder.
    layers: u32,
    d_model: u32,
    heads: u32,
    d_ff: u32,
    conv_kernel: u32,
    sub_channels: u32,
    // Predictor and joint.
    pred_hidden: u32,
    pred_layers: u32,
    joint_hidden: u32,
    /// Tokens plus the blank, which is the last id.
    vocab_size: u32,
    blank: u32,
    unknown: u32,
    // Frontend.
    sample_rate: u32,
    mels: u32,
    n_fft: u32,
    win_length: u32,
    hop: u32,
    pre_emphasis: f64,
    f_min: f64,
    f_max: f64,
    group_size: u32,
    /// SentencePiece pieces by id (owned by `arena`).
    vocab: []const []const u8,

    pub fn headDim(c: *const Config) u32 {
        return c.d_model / c.heads;
    }

    pub fn deinit(c: *Config) void {
        c.arena.deinit();
    }

    pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !Config {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{ .allocate = .alloc_always });
        if (root != .object) return error.InvalidConfig;
        const o = root.object;
        if (!std.mem.eql(u8, try str(o, "model_type"), "parakeet")) return error.UnsupportedModelType;
        if (!std.mem.eql(u8, try str(o, "head"), "rnnt")) return error.UnsupportedHead;

        const q = try obj(o, "quantization");
        if (try int(q, "bits") != 8) return error.UnsupportedQuantization;
        const enc = try obj(o, "encoder");
        if (!try flag(enc, "xscaling") or !try flag(enc, "use_bias")) return error.UnsupportedEncoder;
        if (!std.mem.eql(u8, try str(enc, "conv_norm_type"), "batch_norm")) return error.UnsupportedEncoder;
        if (try signed(enc, "att_context_left") != -1 or try signed(enc, "att_context_right") != -1) return error.UnsupportedEncoder;
        if (try int(enc, "subsampling_factor") != 8) return error.UnsupportedEncoder;
        const kernel = try int(enc, "conv_kernel");
        if (kernel % 2 != 1 or try int(enc, "conv_context_left") != kernel / 2 or try int(enc, "conv_context_right") != kernel / 2) return error.UnsupportedEncoder;

        const pred = try obj(o, "predictor");
        const joint = try obj(o, "joint");
        if (!std.mem.eql(u8, try str(joint, "activation"), "relu") or try int(joint, "extra_outputs") != 0) return error.UnsupportedJoint;

        const fe = try obj(o, "frontend");
        if (!std.mem.eql(u8, try str(fe, "type"), "mel") or !std.mem.eql(u8, try str(fe, "window"), "hann") or
            !std.mem.eql(u8, try str(fe, "normalize"), "per_feature")) return error.UnsupportedFrontend;

        const list = o.get("vocab") orelse return error.InvalidConfig;
        if (list != .array) return error.InvalidConfig;
        const vocab = try a.alloc([]const u8, list.array.items.len);
        for (vocab, list.array.items) |*piece, v| {
            if (v != .string) return error.InvalidConfig;
            piece.* = v.string;
        }

        var c: Config = .{
            .arena = arena,
            .layers = try int(enc, "layers"),
            .d_model = try int(enc, "d_model"),
            .heads = try int(enc, "heads"),
            .d_ff = try int(enc, "d_ff"),
            .conv_kernel = kernel,
            .sub_channels = try int(enc, "subsampling_channels"),
            .pred_hidden = try int(pred, "hidden"),
            .pred_layers = try int(pred, "layers"),
            .joint_hidden = try int(joint, "hidden"),
            .vocab_size = try int(pred, "vocab"),
            .blank = try int(o, "blank_id"),
            .unknown = try int(o, "unknown_id"),
            .sample_rate = try int(fe, "sample_rate"),
            .mels = try int(fe, "mels"),
            .n_fft = try int(fe, "n_fft"),
            .win_length = try int(fe, "win_length"),
            .hop = try int(fe, "hop_length"),
            .pre_emphasis = try float(fe, "pre_emphasis"),
            .f_min = try float(fe, "f_min"),
            .f_max = try float(fe, "f_max"),
            .group_size = try int(q, "group_size"),
            .vocab = vocab,
        };
        // The shapes the kernels and the host code are written for.
        if (c.layers == 0 or c.heads == 0 or c.d_model % c.heads != 0 or c.headDim() != 128 or c.d_model % 32 != 0 or c.d_ff % 32 != 0) return error.UnsupportedEncoder;
        if (c.sub_channels == 0 or c.mels % 8 != 0 or c.pred_layers == 0 or c.pred_hidden % 32 != 0 or c.joint_hidden % 32 != 0) return error.UnsupportedShape;
        if (c.vocab.len != c.vocab_size or c.blank != c.vocab_size - 1 or c.unknown >= c.vocab_size) return error.InvalidVocabulary;
        if (c.sample_rate != 16000 or c.n_fft != 512 or c.win_length > c.n_fft or c.hop == 0 or c.group_size != 32) return error.UnsupportedFrontend;
        c.arena = arena;
        return c;
    }
};

const Object = std.json.ObjectMap;

fn obj(o: Object, key: []const u8) !Object {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .object) v.object else error.InvalidConfig;
}

fn str(o: Object, key: []const u8) ![]const u8 {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .string) v.string else error.InvalidConfig;
}

fn signed(o: Object, key: []const u8) !i64 {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .integer) v.integer else error.InvalidConfig;
}

fn int(o: Object, key: []const u8) !u32 {
    return std.math.cast(u32, try signed(o, key)) orelse error.InvalidConfig;
}

fn flag(o: Object, key: []const u8) !bool {
    const v = o.get(key) orelse return error.InvalidConfig;
    return if (v == .bool) v.bool else error.InvalidConfig;
}

fn float(o: Object, key: []const u8) !f64 {
    const v = o.get(key) orelse return error.InvalidConfig;
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => error.InvalidConfig,
    };
}

pub const test_json =
    \\{"model_type":"parakeet","head":"rnnt","quantization":{"bits":8,"group_size":32},
    \\ "encoder":{"layers":2,"d_model":1024,"heads":8,"d_ff":4096,"conv_kernel":9,"subsampling_factor":8,
    \\  "subsampling_channels":256,"xscaling":true,"use_bias":true,"conv_norm_type":"batch_norm",
    \\  "conv_context_left":4,"conv_context_right":4,"att_context_left":-1,"att_context_right":-1},
    \\ "predictor":{"hidden":640,"layers":2,"vocab":4},
    \\ "joint":{"hidden":640,"activation":"relu","extra_outputs":0},
    \\ "frontend":{"type":"mel","sample_rate":16000,"mels":128,"n_fft":512,"win_length":400,"hop_length":160,
    \\  "window":"hann","normalize":"per_feature","pre_emphasis":0.97,"f_min":0.0,"f_max":8000.0},
    \\ "blank_id":3,"unknown_id":0,"vocab":["<unk>","▁the","re","<blank>"]}
;

test "a converter-written config parses; what the engine can't run is refused" {
    const gpa = std.testing.allocator;
    var c = try Config.parse(gpa, test_json);
    defer c.deinit();
    try std.testing.expectEqual(@as(u32, 2), c.layers);
    try std.testing.expectEqual(@as(u32, 128), c.headDim());
    try std.testing.expectEqual(@as(u32, 3), c.blank);
    try std.testing.expectEqualStrings("\xe2\x96\x81the", c.vocab[1]);
    try std.testing.expectApproxEqAbs(@as(f64, 0.97), c.pre_emphasis, 1e-12);

    const tdt = try std.mem.replaceOwned(u8, gpa, test_json, "\"head\":\"rnnt\"", "\"head\":\"tdt\"");
    defer gpa.free(tdt);
    try std.testing.expectError(error.UnsupportedHead, Config.parse(gpa, tdt));
    const limited = try std.mem.replaceOwned(u8, gpa, test_json, "\"att_context_left\":-1", "\"att_context_left\":70");
    defer gpa.free(limited);
    try std.testing.expectError(error.UnsupportedEncoder, Config.parse(gpa, limited));
}
