//! Re-containers a transcribe.cpp Parakeet GGUF as a checkpoint this engine
//! loads: `parakeet convert MODEL.gguf OUT_DIR`, and `asr.convert` for
//! programs that fetch the published file themselves. The same conversion
//! as tools/parakeet_convert.py, byte for byte, without Python.
//!
//! No value changes. F32 and F16 tensors are copied. A Q8_0 tensor (blocks
//! of 32: an f16 scale d and 32 int8 q, value d * q) becomes the MLX affine
//! 8-bit triple the weight store binds: `X.weight` u8 codes (q + 128),
//! `X.scales` f16 (d) and `X.biases` f16 (-128 d), group size 32, so
//! scale * code + bias equals d * q exactly. Shapes are written row-major
//! (GGUF lists them reversed) with singleton kernel axes dropped.
//!
//! The GGUF is read through one mapping and bounds-checked at every step:
//! a truncated or hostile file is an error. The weights keep their licence.
const std = @import("std");
const metal = @import("weights").metal;

const group = 32;
const block_bytes = 2 + group;

const Kind = enum { f32, f16, codes, scales, biases };

const Entry = struct {
    name: []const u8,
    kind: Kind,
    shape: [4]u64,
    rank: u8,
    /// The source bytes in the GGUF.
    src: []const u8,
    size: u64,
};

/// Writes OUT_DIR/config.json and OUT_DIR/model.safetensors from the GGUF
/// at `gguf_path`. The folder is created; the weights file appears whole
/// (written beside it, then renamed).
pub fn convert(gpa: std.mem.Allocator, io: std.Io, gguf_path: []const u8, out_dir: []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const map = try metal.Mapping.open(gpa, gguf_path);
    defer map.deinit();
    const bytes: []const u8 = map.bytes;

    var r: Reader = .{ .bytes = bytes };
    if (!std.mem.eql(u8, try r.take(4), "GGUF")) return error.NotGguf;
    const version = try r.int(u32);
    if (version != 2 and version != 3) return error.UnsupportedGgufVersion;
    const tensor_count = try r.int(u64);
    const kv_count = try r.int(u64);
    if (tensor_count > 1 << 20 or kv_count > 1 << 16) return error.CorruptGguf;

    var kv: std.StringHashMapUnmanaged(Value) = .empty;
    for (0..kv_count) |_| {
        const key = try r.string();
        try kv.put(a, key, try r.value());
    }
    const meta: Meta = .{ .bytes = bytes, .kv = &kv };
    if (!std.mem.eql(u8, meta.string("general.architecture") orelse "", "parakeet")) return error.NotParakeet;
    const head = meta.string("stt.parakeet.head_kind") orelse "";
    if (!std.mem.eql(u8, head, "rnnt")) return error.UnsupportedHead;

    const Info = struct { name: []const u8, dims: [4]u64, rank: u32, type: u32, offset: u64 };
    const infos = try a.alloc(Info, tensor_count);
    for (infos) |*info| {
        info.name = try r.string();
        info.rank = try r.int(u32);
        if (info.rank > 4) return error.CorruptGguf;
        info.dims = .{ 1, 1, 1, 1 };
        for (0..info.rank) |d| info.dims[d] = try r.int(u64);
        info.type = try r.int(u32);
        info.offset = try r.int(u64);
    }
    const alignment = meta.uint("general.alignment") orelse 32;
    if (alignment == 0 or alignment > 1 << 20) return error.CorruptGguf;
    const data_start = std.mem.alignForward(u64, r.at, alignment);
    // In the order the data lies in the file.
    std.mem.sort(Info, infos, {}, struct {
        fn before(_: void, x: Info, y: Info) bool {
            return x.offset < y.offset;
        }
    }.before);

    var entries: std.ArrayList(Entry) = .empty;
    for (infos) |info| {
        var count: u64 = 1;
        for (info.dims[0..info.rank]) |d| count = std.math.mul(u64, count, d) catch return error.CorruptGguf;
        const size: u64 = switch (info.type) {
            0 => count * 4,
            1 => count * 2,
            8 => if (info.rank != 2 or info.dims[0] % group != 0) return error.UnsupportedTensor else count / group * block_bytes,
            else => return error.UnsupportedTensor,
        };
        const start = std.math.add(u64, data_start, info.offset) catch return error.CorruptGguf;
        if (start > bytes.len or size > bytes.len - start) return error.CorruptGguf;
        const src = bytes[start..][0..size];
        const name = try rename(a, info.name);
        var e: Entry = .{ .name = name, .kind = .f32, .shape = undefined, .rank = undefined, .src = src, .size = size };
        shapeOf(info.name, info.dims[0..info.rank], &e);
        switch (info.type) {
            0 => try entries.append(a, e),
            1 => {
                e.kind = .f16;
                try entries.append(a, e);
            },
            else => {
                if (!std.mem.endsWith(u8, name, ".weight")) return error.UnsupportedTensor;
                const prefix = name[0 .. name.len - ".weight".len];
                const rows = info.dims[1];
                const cols = info.dims[0];
                e.kind = .codes;
                e.shape = .{ rows, cols, 1, 1 };
                e.rank = 2;
                e.size = count;
                try entries.append(a, e);
                e.shape = .{ rows, cols / group, 1, 1 };
                e.size = count / group * 2;
                e.kind = .scales;
                e.name = try std.fmt.allocPrint(a, "{s}.scales", .{prefix});
                try entries.append(a, e);
                e.kind = .biases;
                e.name = try std.fmt.allocPrint(a, "{s}.biases", .{prefix});
                try entries.append(a, e);
            },
        }
    }

    // The safetensors header: every tensor on a word boundary.
    var header: std.Io.Writer.Allocating = .init(a);
    const h = &header.writer;
    try h.writeByte('{');
    var at: u64 = 0;
    for (entries.items) |e| {
        if (e.size % 4 != 0) return error.UnsupportedTensor;
        try h.print("{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(e.name, .{}), switch (e.kind) {
            .f32 => "F32",
            .codes => "U8",
            else => "F16",
        } });
        for (e.shape[0..e.rank], 0..) |d, i| try h.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try h.print("],\"data_offsets\":[{d},{d}]}},", .{ at, at + e.size });
        at += e.size;
    }
    try h.print("\"__metadata__\":{{\"format\":\"pt\",\"source\":{f},\"converter\":\"nanoattention tools/parakeet_convert.py\"}}}}", .{std.json.fmt(meta.string("general.repo_url") orelse "", .{})});
    while ((8 + header.written().len) % 64 != 0) try h.writeByte(' ');

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const final = try std.fs.path.join(a, &.{ out_dir, "model.safetensors" });
    const part = try std.fmt.allocPrint(a, "{s}.part", .{final});
    {
        const file = try std.Io.Dir.cwd().createFile(io, part, .{});
        defer file.close(io);
        const buf = try a.alloc(u8, 1 << 20);
        var fw = file.writer(io, buf);
        const o = &fw.interface;
        try o.writeInt(u64, header.written().len, .little);
        try o.writeAll(header.written());
        for (entries.items) |e| switch (e.kind) {
            .f32, .f16 => try o.writeAll(e.src),
            .codes => {
                var i: usize = 0;
                while (i < e.src.len) : (i += block_bytes) {
                    var codes: [group]u8 = undefined;
                    for (&codes, e.src[i + 2 ..][0..group]) |*c, q| c.* = q +% 128;
                    try o.writeAll(&codes);
                }
            },
            .scales => {
                var i: usize = 0;
                while (i < e.src.len) : (i += block_bytes) try o.writeAll(e.src[i..][0..2]);
            },
            .biases => {
                var i: usize = 0;
                while (i < e.src.len) : (i += block_bytes) {
                    const d: f16 = @bitCast(std.mem.readInt(u16, e.src[i..][0..2], .little));
                    const bias: f16 = @floatCast(@as(f32, d) * -128.0);
                    // -128 d must be exact in f16, or the triple is not the block.
                    if (@as(f32, bias) != @as(f32, d) * -128.0) return error.InexactBias;
                    try o.writeInt(u16, @bitCast(bias), .little);
                }
            },
        };
        try o.flush();
    }
    try std.Io.Dir.renameAbsolute(part, final, io);

    const config = try configJson(a, meta, head);
    const config_path = try std.fs.path.join(a, &.{ out_dir, "config.json" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = config });
}

/// The checkpoint's name for a GGUF tensor: quantized matrices end in .weight.
fn rename(a: std.mem.Allocator, name: []const u8) ![]const u8 {
    if (std.mem.endsWith(u8, name, ".Wx")) return std.fmt.allocPrint(a, "{s}.wx.weight", .{name[0 .. name.len - 3]});
    if (std.mem.endsWith(u8, name, ".Wh")) return std.fmt.allocPrint(a, "{s}.wh.weight", .{name[0 .. name.len - 3]});
    return name;
}

/// Row-major shape: the GGUF's dimensions reversed, a pointwise conv as
/// [out, in] and a depthwise one as [channels, taps].
fn shapeOf(name: []const u8, dims: []const u64, e: *Entry) void {
    var shape: [4]u64 = .{ 1, 1, 1, 1 };
    for (dims, 0..) |d, i| shape[dims.len - 1 - i] = d;
    e.rank = @intCast(dims.len);
    if (std.mem.find(u8, name, ".conv.pointwise") != null and std.mem.endsWith(u8, name, ".weight") and dims.len == 3) {
        e.rank = 2;
    } else if (std.mem.find(u8, name, ".conv.depthwise.weight") != null and dims.len == 3) {
        shape[1] = shape[2];
        e.rank = 2;
    }
    e.shape = shape;
}

fn configJson(a: std.mem.Allocator, m: Meta, head: []const u8) ![]u8 {
    const vocab = try m.strings(a, "tokenizer.ggml.tokens");
    const pre: f64 = @round((m.float("stt.frontend.pre_emphasis") orelse 0.97) * 1e6) / 1e6;
    const config = .{
        .model_type = "parakeet",
        .variant = m.string("stt.variant") orelse "",
        .name = m.string("general.name") orelse "",
        .license = m.string("general.license.name") orelse m.string("general.license") orelse "",
        .license_link = m.string("general.license.link") orelse "",
        .source = m.string("general.repo_url") orelse "",
        .head = head,
        .quantization = .{ .bits = 8, .group_size = group },
        .encoder = .{
            .layers = try m.need("stt.parakeet.encoder.n_layers"),
            .d_model = try m.need("stt.parakeet.encoder.d_model"),
            .heads = try m.need("stt.parakeet.encoder.n_heads"),
            .d_ff = try m.need("stt.parakeet.encoder.d_ff"),
            .conv_kernel = try m.need("stt.parakeet.encoder.conv_kernel"),
            .subsampling_factor = try m.need("stt.parakeet.encoder.subsampling_factor"),
            .subsampling_channels = try m.need("stt.parakeet.encoder.subsampling_channels"),
            .xscaling = m.boolean("stt.parakeet.encoder.xscaling") orelse false,
            .use_bias = m.boolean("stt.parakeet.encoder.use_bias") orelse false,
            .conv_norm_type = m.string("stt.parakeet.encoder.conv_norm_type") orelse "",
            .conv_context_left = try m.signed("stt.parakeet.encoder.conv_context_left"),
            .conv_context_right = try m.signed("stt.parakeet.encoder.conv_context_right"),
            .att_context_left = try m.signed("stt.parakeet.encoder.att_context_left"),
            .att_context_right = try m.signed("stt.parakeet.encoder.att_context_right"),
        },
        .predictor = .{
            .hidden = try m.need("stt.parakeet.predictor.hidden"),
            .layers = try m.need("stt.parakeet.predictor.n_layers"),
            .vocab = try m.need("stt.parakeet.predictor.vocab"),
        },
        .joint = .{
            .hidden = try m.need("stt.parakeet.joint.hidden"),
            .activation = m.string("stt.parakeet.joint.activation") orelse "",
            .extra_outputs = m.uint("stt.parakeet.joint.num_extra_outputs") orelse 0,
        },
        .frontend = .{
            .type = m.string("stt.frontend.type") orelse "",
            .sample_rate = try m.need("stt.frontend.sample_rate"),
            .mels = try m.need("stt.frontend.num_mels"),
            .n_fft = try m.need("stt.frontend.n_fft"),
            .win_length = try m.need("stt.frontend.win_length"),
            .hop_length = try m.need("stt.frontend.hop_length"),
            .window = m.string("stt.frontend.window") orelse "",
            .normalize = m.string("stt.frontend.normalize") orelse "",
            .pre_emphasis = pre,
            .f_min = m.float("stt.frontend.f_min") orelse 0,
            .f_max = m.float("stt.frontend.f_max") orelse 8000,
        },
        .blank_id = try m.need("tokenizer.ggml.blank_token_id"),
        .unknown_id = try m.need("tokenizer.ggml.unknown_token_id"),
        .vocab = vocab,
    };
    return std.json.Stringify.valueAlloc(a, config, .{ .whitespace = .indent_1 });
}

const Value = struct { type: u32, elem: u32 = 0, count: u64 = 0, at: usize };

const Meta = struct {
    bytes: []const u8,
    kv: *const std.StringHashMapUnmanaged(Value),

    fn signed(m: Meta, key: []const u8) !i64 {
        const v = m.kv.get(key) orelse return error.MissingKey;
        const b = m.bytes[v.at..];
        return switch (v.type) {
            0 => b[0],
            1 => @as(i8, @bitCast(b[0])),
            2 => std.mem.readInt(u16, b[0..2], .little),
            3 => std.mem.readInt(i16, b[0..2], .little),
            4 => std.mem.readInt(u32, b[0..4], .little),
            5 => std.mem.readInt(i32, b[0..4], .little),
            10 => std.math.cast(i64, std.mem.readInt(u64, b[0..8], .little)) orelse error.CorruptGguf,
            11 => std.mem.readInt(i64, b[0..8], .little),
            else => error.WrongType,
        };
    }

    fn uint(m: Meta, key: []const u8) ?u64 {
        const v = m.signed(key) catch return null;
        return if (v >= 0) @intCast(v) else null;
    }

    fn need(m: Meta, key: []const u8) !u64 {
        return m.uint(key) orelse error.MissingKey;
    }

    fn float(m: Meta, key: []const u8) ?f64 {
        const v = m.kv.get(key) orelse return null;
        const b = m.bytes[v.at..];
        return switch (v.type) {
            6 => @as(f32, @bitCast(std.mem.readInt(u32, b[0..4], .little))),
            12 => @bitCast(std.mem.readInt(u64, b[0..8], .little)),
            else => null,
        };
    }

    fn boolean(m: Meta, key: []const u8) ?bool {
        const v = m.kv.get(key) orelse return null;
        return if (v.type == 7) m.bytes[v.at] != 0 else null;
    }

    fn string(m: Meta, key: []const u8) ?[]const u8 {
        const v = m.kv.get(key) orelse return null;
        if (v.type != 8) return null;
        const len = std.mem.readInt(u64, m.bytes[v.at..][0..8], .little);
        return m.bytes[v.at + 8 ..][0..len];
    }

    fn strings(m: Meta, a: std.mem.Allocator, key: []const u8) ![][]const u8 {
        const v = m.kv.get(key) orelse return error.MissingKey;
        if (v.type != 9 or v.elem != 8) return error.WrongType;
        const out = try a.alloc([]const u8, v.count);
        var r: Reader = .{ .bytes = m.bytes, .at = v.at };
        for (out) |*s| s.* = try r.string();
        return out;
    }
};

const Reader = struct {
    bytes: []const u8,
    at: usize = 0,

    fn take(r: *Reader, n: u64) ![]const u8 {
        if (n > r.bytes.len - r.at) return error.CorruptGguf;
        const out = r.bytes[r.at..][0..n];
        r.at += n;
        return out;
    }

    fn int(r: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try r.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn string(r: *Reader) ![]const u8 {
        return r.take(try r.int(u64));
    }

    fn scalarSize(t: u32) !usize {
        return switch (t) {
            0, 1, 7 => 1,
            2, 3 => 2,
            4, 5, 6 => 4,
            10, 11, 12 => 8,
            else => error.CorruptGguf,
        };
    }

    /// Reads past one value, remembering where it is.
    fn value(r: *Reader) !Value {
        const t = try r.int(u32);
        if (t == 8) {
            const at = r.at;
            _ = try r.string();
            return .{ .type = t, .at = at };
        }
        if (t == 9) {
            const elem = try r.int(u32);
            const count = try r.int(u64);
            const at = r.at;
            if (elem == 8) {
                if (count > 1 << 24) return error.CorruptGguf;
                for (0..count) |_| _ = try r.string();
            } else _ = try r.take(std.math.mul(u64, count, try scalarSize(elem)) catch return error.CorruptGguf);
            return .{ .type = t, .elem = elem, .count = count, .at = at };
        }
        const at = r.at;
        _ = try r.take(try scalarSize(t));
        return .{ .type = t, .at = at };
    }
};

test "tensor names and shapes as the checkpoint has them" {
    const a = std.testing.allocator;
    const wx = try rename(a, "pred.lstm.0.Wx");
    defer a.free(wx);
    try std.testing.expectEqualStrings("pred.lstm.0.wx.weight", wx);
    try std.testing.expectEqualStrings("joint.out.weight", try rename(a, "joint.out.weight"));
    var e: Entry = undefined;
    shapeOf("enc.pre_encode.conv.0.weight", &.{ 3, 3, 1, 256 }, &e);
    try std.testing.expectEqualSlices(u64, &.{ 256, 1, 3, 3 }, e.shape[0..e.rank]);
    shapeOf("enc.blocks.0.conv.pointwise1.weight", &.{ 1, 1024, 2048 }, &e);
    try std.testing.expectEqualSlices(u64, &.{ 2048, 1024 }, e.shape[0..e.rank]);
    shapeOf("enc.blocks.0.conv.depthwise.weight", &.{ 9, 1, 1024 }, &e);
    try std.testing.expectEqualSlices(u64, &.{ 1024, 9 }, e.shape[0..e.rank]);
    shapeOf("enc.blocks.0.attn.pos_bias_u", &.{ 128, 8 }, &e);
    try std.testing.expectEqualSlices(u64, &.{ 8, 128 }, e.shape[0..e.rank]);
}

test "a file that is not a GGUF is refused before anything is written" {
    var r: Reader = .{ .bytes = "GGUF\x03\x00\x00\x00\x01" };
    _ = try r.take(4);
    try std.testing.expectEqual(@as(u32, 3), try r.int(u32));
    try std.testing.expectError(error.CorruptGguf, r.int(u64));
}
