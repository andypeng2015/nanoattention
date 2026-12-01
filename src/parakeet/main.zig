//! `parakeet`: NVIDIA Parakeet speech-to-text on Apple Silicon.
//!
//!   parakeet transcribe CHECKPOINT FILE.wav [--reference] [--json]
//!   parakeet inspect CHECKPOINT
//!   parakeet convert MODEL.gguf CHECKPOINT
//!
//! CHECKPOINT is a directory (config.json, model.safetensors) made by
//! `parakeet convert` from a published transcribe.cpp Parakeet GGUF.
const std = @import("std");
const asr = @import("asr.zig");

const usage =
    \\usage: parakeet transcribe CHECKPOINT FILE.wav [--reference] [--compare] [--json]
    \\       parakeet inspect CHECKPOINT
    \\       parakeet convert MODEL.gguf CHECKPOINT
    \\
    \\  --reference   run the encoder on the host in float32 (slow; what Metal is checked against)
    \\  --compare     run both encoders; the JSON reports Metal's largest difference from the host's
    \\  --repeats=N   transcribe N times and report the last (warm) run
    \\  --json        one JSON line: text, tokens, frames and timings
    \\
;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) return fail(usage, .{});
    const command = args[1];
    const checkpoint = args[2];

    if (std.mem.eql(u8, command, "inspect")) {
        const model = try asr.Model.load(gpa, io, checkpoint);
        defer model.deinit();
        const c = &model.config;
        try print(io, "parakeet: {d} layers, d_model {d}, {d} heads, ff {d}, conv kernel {d}; predictor {d} x {d}, joint {d}; vocab {d}; checkpoint {d} MB\n", .{
            c.layers, c.d_model, c.heads, c.d_ff, c.conv_kernel, c.pred_layers, c.pred_hidden, c.joint_hidden, c.vocab_size, model.store.bytes >> 20,
        });
        return;
    }
    if (std.mem.eql(u8, command, "convert")) {
        if (args.len != 4) return fail(usage, .{});
        asr.convert(gpa, io, args[2], args[3]) catch |err| return fail("parakeet: {s}: {s}\n", .{ args[2], @errorName(err) });
        return;
    }
    if (!std.mem.eql(u8, command, "transcribe") or args.len < 4) return fail(usage, .{});
    var opts: asr.Options = .{};
    var json = false;
    var repeats: usize = 1;
    for (args[4..]) |a| {
        if (std.mem.startsWith(u8, a, "--repeats=")) {
            repeats = std.fmt.parseInt(usize, a["--repeats=".len..], 10) catch return fail(usage, .{});
            json = true;
            continue;
        }
        if (std.mem.eql(u8, a, "--reference")) {
            opts.reference = true;
        } else if (std.mem.eql(u8, a, "--compare")) {
            opts.compare = true;
            json = true;
        } else if (std.mem.eql(u8, a, "--json")) {
            json = true;
        } else return fail(usage, .{});
    }

    const bytes = std.Io.Dir.cwd().readFileAlloc(io, args[3], gpa, .limited(1 << 30)) catch |err|
        return fail("parakeet: {s}: {s}\n", .{ args[3], @errorName(err) });
    defer gpa.free(bytes);
    const pcm = asr.wav.decode(gpa, bytes) catch |err|
        return fail("parakeet: {s}: {s} (a WAV file is expected)\n", .{ args[3], @errorName(err) });
    defer gpa.free(pcm);

    var clock = std.Io.Clock.awake.now(io);
    const model = try asr.Model.load(gpa, io, checkpoint);
    defer model.deinit();
    const load_s = @as(f64, @floatFromInt(clock.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;
    clock = std.Io.Clock.awake.now(io);
    _ = &clock;

    // Earlier runs warm the pipelines and the page cache; the last is reported.
    for (1..repeats) |_| (try model.transcribe(gpa, pcm, opts)).deinit(gpa);
    const result = try model.transcribe(gpa, pcm, opts);
    defer result.deinit(gpa);
    if (!json) return print(io, "{s}\n", .{result.text});
    const audio_s = @as(f64, @floatFromInt(pcm.len)) / asr.sample_rate;
    const total = result.mel_s + result.encode_s + result.decode_s;
    try print(io, "{f}\n", .{std.json.fmt(.{
        .text = result.text,
        .tokens = result.tokens,
        .frames = result.frames,
        .audio_s = audio_s,
        .load_s = load_s,
        .mel_s = result.mel_s,
        .encode_s = result.encode_s,
        .decode_s = result.decode_s,
        .realtime_factor = audio_s / total,
        .reference = opts.reference,
        .encoder_error = result.encoder_error,
        .encoder_peak = result.encoder_peak,
    }, .{})});
}

fn print(io: std.Io, comptime fmt: []const u8, args: anytype) !void {
    var buf: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writerStreaming(io, &buf);
    try out.interface.print(fmt, args);
    try out.interface.flush();
}

fn fail(comptime fmt: []const u8, args: anytype) void {
    std.debug.print(fmt, args);
    std.process.exit(2);
}

test {
    _ = asr;
}
