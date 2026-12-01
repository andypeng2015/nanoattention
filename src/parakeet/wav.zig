//! WAV files as the speech front end wants them: 16 kHz, one channel, f32.
//! Reads PCM of 16, 24 or 32 bits and 32-bit float, any channel count and
//! rate (channels are averaged; other rates are box-filtered down or
//! linearly interpolated up). For `parakeet transcribe FILE` and tests.
const std = @import("std");

pub const sample_rate = 16000;

pub const Error = error{ NotWav, Unsupported, OutOfMemory };

/// The file's sound at 16 kHz in one channel. The caller frees it.
pub fn decode(gpa: std.mem.Allocator, bytes: []const u8) Error![]f32 {
    if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) return error.NotWav;
    var format: u16 = 0;
    var channels: usize = 0;
    var rate: u32 = 0;
    var bits: u16 = 0;
    var data: ?[]const u8 = null;
    var at: usize = 12;
    while (at + 8 <= bytes.len) {
        const id = bytes[at..][0..4];
        const size: usize = std.mem.readInt(u32, bytes[at + 4 ..][0..4], .little);
        const body = bytes[at + 8 .. @min(bytes.len, at + 8 + size)];
        if (std.mem.eql(u8, id, "fmt ")) {
            if (body.len < 16) return error.NotWav;
            format = std.mem.readInt(u16, body[0..2], .little);
            channels = std.mem.readInt(u16, body[2..4], .little);
            rate = std.mem.readInt(u32, body[4..8], .little);
            bits = std.mem.readInt(u16, body[14..16], .little);
            // WAVE_FORMAT_EXTENSIBLE: the real format starts the sub-format.
            if (format == 0xFFFE and body.len >= 26) format = std.mem.readInt(u16, body[24..26], .little);
        } else if (std.mem.eql(u8, id, "data")) {
            data = body;
        }
        // Chunks are padded to an even length.
        at += 8 + size + (size & 1);
    }
    const pcm = data orelse return error.NotWav;
    if (channels == 0 or rate == 0) return error.NotWav;
    const float = format == 3;
    if (!(format == 1 or float)) return error.Unsupported;
    if (float and bits != 32) return error.Unsupported;
    if (!float and bits != 16 and bits != 24 and bits != 32) return error.Unsupported;

    const width = bits / 8;
    const frames = pcm.len / (width * channels);
    const mono = try gpa.alloc(f32, frames);
    defer gpa.free(mono);
    for (mono, 0..) |*out, f| {
        var sum: f32 = 0;
        for (0..channels) |ch| sum += sample(pcm[(f * channels + ch) * width ..][0..width], float);
        out.* = sum / @as(f32, @floatFromInt(channels));
    }
    return resample(gpa, mono, rate);
}

fn sample(b: []const u8, float: bool) f32 {
    if (float) return @bitCast(std.mem.readInt(u32, b[0..4], .little));
    return switch (b.len) {
        2 => @as(f32, @floatFromInt(std.mem.readInt(i16, b[0..2], .little))) / 32768.0,
        3 => @as(f32, @floatFromInt(std.mem.readInt(i24, b[0..3], .little))) / 8388608.0,
        else => @as(f32, @floatFromInt(std.mem.readInt(i32, b[0..4], .little))) / 2147483648.0,
    };
}

/// `mono` at `rate`, as 16 kHz. Going down, each output sample is the
/// mean of the input it spans (a box filter: enough to keep what is above
/// 8 kHz from folding into speech); going up, a line between neighbors.
pub fn resample(gpa: std.mem.Allocator, mono: []const f32, rate: u32) Error![]f32 {
    if (rate == sample_rate) return gpa.dupe(f32, mono);
    const step = @as(f64, @floatFromInt(rate)) / sample_rate;
    const n: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(mono.len)) / step));
    const out = try gpa.alloc(f32, n);
    for (out, 0..) |*o, i| {
        const from = @as(f64, @floatFromInt(i)) * step;
        if (step > 1) {
            const a: usize = @intFromFloat(@floor(from));
            const b: usize = @min(mono.len, @max(a + 1, @as(usize, @intFromFloat(@floor(from + step)))));
            var sum: f32 = 0;
            for (mono[a..b]) |s| sum += s;
            o.* = sum / @as(f32, @floatFromInt(b - a));
        } else {
            const a: usize = @intFromFloat(@floor(from));
            const b = @min(mono.len - 1, a + 1);
            const t: f32 = @floatCast(from - @floor(from));
            o.* = mono[a] + (mono[b] - mono[a]) * t;
        }
    }
    return out;
}

/// A 16-bit, one-channel WAV of `samples` at 16 kHz. The caller frees it.
pub fn encode(gpa: std.mem.Allocator, samples: []const f32) ![]u8 {
    const data_len: u32 = @intCast(samples.len * 2);
    const out = try gpa.alloc(u8, 44 + data_len);
    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], 36 + data_len, .little);
    @memcpy(out[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little);
    std.mem.writeInt(u16, out[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, out[22..24], 1, .little); // one channel
    std.mem.writeInt(u32, out[24..28], sample_rate, .little);
    std.mem.writeInt(u32, out[28..32], sample_rate * 2, .little);
    std.mem.writeInt(u16, out[32..34], 2, .little);
    std.mem.writeInt(u16, out[34..36], 16, .little);
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], data_len, .little);
    for (samples, 0..) |s, i| {
        const v: i16 = @intFromFloat(std.math.clamp(s, -1, 1) * 32767);
        std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], v, .little);
    }
    return out;
}

const testing = std.testing;

test "what is written reads back" {
    const gpa = testing.allocator;
    const tone = [_]f32{ 0, 0.5, -0.5, 0.25, -1, 1 };
    const bytes = try encode(gpa, &tone);
    defer gpa.free(bytes);
    const back = try decode(gpa, bytes);
    defer gpa.free(back);
    try testing.expectEqual(tone.len, back.len);
    for (tone, back) |a, b| try testing.expectApproxEqAbs(a, b, 1.0 / 16384.0);
}

test "48 kHz stereo comes down to 16 kHz mono" {
    const gpa = testing.allocator;
    // One second: left and right the same ramp, so the mix is the ramp.
    var pcm: [48000 * 4]u8 = undefined;
    for (0..48000) |f| {
        const v: i16 = @intCast(@as(i32, @intCast(f % 3000)) - 1500);
        std.mem.writeInt(i16, pcm[f * 4 ..][0..2], v, .little);
        std.mem.writeInt(i16, pcm[f * 4 + 2 ..][0..2], v, .little);
    }
    var file: [44 + pcm.len]u8 = undefined;
    @memcpy(file[0..12], "RIFF\x00\x00\x00\x00WAVE");
    @memcpy(file[12..16], "fmt ");
    std.mem.writeInt(u32, file[16..20], 16, .little);
    std.mem.writeInt(u16, file[20..22], 1, .little);
    std.mem.writeInt(u16, file[22..24], 2, .little);
    std.mem.writeInt(u32, file[24..28], 48000, .little);
    std.mem.writeInt(u32, file[28..32], 48000 * 4, .little);
    std.mem.writeInt(u16, file[32..34], 4, .little);
    std.mem.writeInt(u16, file[34..36], 16, .little);
    @memcpy(file[36..40], "data");
    std.mem.writeInt(u32, file[40..44], pcm.len, .little);
    @memcpy(file[44..], &pcm);
    const out = try decode(gpa, &file);
    defer gpa.free(out);
    try testing.expectEqual(@as(usize, 16000), out.len);
    // Sample 100 spans input 300..302: the ramp's mean there.
    try testing.expectApproxEqAbs(@as(f32, (301.0 - 1500.0) / 32768.0), out[100], 1e-4);
}

test "not a WAV" {
    try testing.expectError(error.NotWav, decode(testing.allocator, "ID3\x04 not a wave file at all"));
}
