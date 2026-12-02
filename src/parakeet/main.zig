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

const transcribe_options =
    \\
    \\  --reference   run the encoder on the host in float32
    \\  --compare     run both encoders and report the largest difference in JSON
    \\  --repeats=N   transcribe N times and report the last run in JSON (N >= 1)
    \\  --json        one JSON line with text, tokens, frames and timings
    \\  --help        show this help
    \\
;

const nano_transcribe_usage =
    \\usage: nano transcribe [CHECKPOINT] FILE.wav [options]
    \\       With one path, use NANO_PARAKEET_MODEL or ./checkpoint.
    \\
;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    return dispatch(init, if (args.len == 0) args else args[1..], "parakeet");
}

pub fn compatibility(init: std.process.Init, args: []const []const u8) !void {
    return dispatch(init, args, "nano parakeet");
}

fn dispatch(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const usage = "usage: " ++ program ++ " transcribe CHECKPOINT FILE.wav [options]\n" ++
        "       " ++ program ++ " inspect CHECKPOINT\n" ++
        "       " ++ program ++ " convert MODEL.gguf CHECKPOINT\n";
    if (args.len == 0) return fail("{s}", .{usage});
    if (args.len == 1 and isHelp(args[0]))
        return print(init.io, "{s}{s}", .{ usage, transcribe_options });
    const command = args[0];
    const rest = args[1..];
    if (std.mem.eql(u8, command, "inspect")) return inspect(init, rest, program);
    if (std.mem.eql(u8, command, "convert")) return runConvert(init, rest, program);
    if (std.mem.eql(u8, command, "transcribe")) return runTranscribe(init, rest, program);
    return fail("{s}", .{usage});
}

fn inspect(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const help = "usage: " ++ program ++ " inspect CHECKPOINT\n";
    if (args.len == 1 and isHelp(args[0])) return print(init.io, "{s}", .{help});
    if (args.len != 1) return fail("{s}", .{help});
    const model = asr.Model.load(init.gpa, init.io, args[0]) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ args[0], @errorName(err) });
    defer model.deinit();
    const c = &model.config;
    try print(init.io, "parakeet: {d} layers, d_model {d}, {d} heads, ff {d}, conv kernel {d}; predictor {d} x {d}, joint {d}; vocab {d}; checkpoint {d} MB\n", .{
        c.layers, c.d_model, c.heads, c.d_ff, c.conv_kernel, c.pred_layers, c.pred_hidden, c.joint_hidden, c.vocab_size, model.store.bytes >> 20,
    });
}

pub fn convert(init: std.process.Init, args: []const []const u8) !void {
    return runConvert(init, args, "nano");
}

fn runConvert(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const output = if (comptime std.mem.eql(u8, program, "nano")) "OUT_DIR" else "CHECKPOINT";
    const help = "usage: " ++ program ++ " convert MODEL.gguf " ++ output ++ "\n";
    if (args.len == 1 and isHelp(args[0])) return print(init.io, "{s}", .{help});
    if (args.len != 2) return fail("{s}", .{help});
    asr.convert(init.gpa, init.io, args[0], args[1]) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ args[0], @errorName(err) });
}

pub fn transcribe(init: std.process.Init, args: []const []const u8) !void {
    return runTranscribe(init, args, "nano");
}

fn runTranscribe(init: std.process.Init, args: []const []const u8, comptime program: []const u8) !void {
    const unified = comptime std.mem.eql(u8, program, "nano");
    const help = if (unified) nano_transcribe_usage else "usage: " ++ program ++ " transcribe CHECKPOINT FILE.wav [options]\n";
    for (args) |arg| {
        if (isHelp(arg)) return print(init.io, "{s}{s}", .{ help, transcribe_options });
    }

    const gpa = init.gpa;
    const io = init.io;
    var paths: [2][]const u8 = undefined;
    var path_count: usize = 0;
    var opts: asr.Options = .{};
    var json = false;
    var repeats: usize = 1;
    for (args) |arg| {
        if (std.mem.startsWith(u8, arg, "--repeats=")) {
            repeats = std.fmt.parseInt(usize, arg["--repeats=".len..], 10) catch
                return fail("{s}: --repeats requires a positive integer\n", .{program});
            if (repeats == 0) return fail("{s}: --repeats requires a positive integer\n", .{program});
            json = true;
        } else if (std.mem.eql(u8, arg, "--reference")) {
            opts.reference = true;
        } else if (std.mem.eql(u8, arg, "--compare")) {
            opts.compare = true;
            json = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            json = true;
        } else {
            if (std.mem.startsWith(u8, arg, "-") or path_count == paths.len)
                return fail("{s}{s}", .{ help, transcribe_options });
            paths[path_count] = arg;
            path_count += 1;
        }
    }
    if (path_count == 0 or (!unified and path_count != 2))
        return fail("{s}{s}", .{ help, transcribe_options });
    const checkpoint = if (path_count == 2) paths[0] else defaultCheckpoint(init);
    const wav_path = paths[path_count - 1];

    const bytes = std.Io.Dir.cwd().readFileAlloc(io, wav_path, gpa, .limited(1 << 30)) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ wav_path, @errorName(err) });
    defer gpa.free(bytes);
    const pcm = asr.wav.decode(gpa, bytes) catch |err|
        return fail(program ++ ": {s}: {s} (a WAV file is expected)\n", .{ wav_path, @errorName(err) });
    defer gpa.free(pcm);

    const clock = std.Io.Clock.awake.now(io);
    const model = asr.Model.load(gpa, io, checkpoint) catch |err|
        return fail(program ++ ": {s}: {s}\n", .{ checkpoint, @errorName(err) });
    defer model.deinit();
    const load_s = @as(f64, @floatFromInt(clock.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e9;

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

fn defaultCheckpoint(init: std.process.Init) []const u8 {
    if (init.environ_map.get("NANO_PARAKEET_MODEL")) |path| {
        if (path.len != 0) return path;
    }
    return "./checkpoint";
}

fn isHelp(arg: []const u8) bool {
    return std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h");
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
