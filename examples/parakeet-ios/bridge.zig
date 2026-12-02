const std = @import("std");
const asr = @import("asr");
const ios_io = @import("ios_io");
pub const std_options_debug_threaded_io: ?*std.Io.Threaded = null;
pub const std_options_debug_io: std.Io = ios_io.ios_debug_io;

fn transcribe(dir: []const u8, wave: []const u8, output: []u8) !void {
    const alloc = std.heap.c_allocator;
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const model = try asr.Model.load(alloc, io, dir);
    defer model.deinit();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, wave, alloc, .limited(1 << 30));
    defer alloc.free(bytes);
    const pcm = try asr.wav.decode(alloc, bytes);
    defer alloc.free(pcm);
    const result = try model.transcribe(alloc, pcm, .{});
    defer result.deinit(alloc);
    _ = try std.fmt.bufPrintSentinel(output, "{f}", .{std.json.fmt(.{
        .text = result.text,
        .frames = result.frames,
        .tokens = result.tokens,
        .mel_s = result.mel_s,
        .encode_s = result.encode_s,
        .decode_s = result.decode_s,
        .audio_s = @as(f64, @floatFromInt(pcm.len)) / asr.sample_rate,
        .gpu = model.ctx.deviceName(),
    }, .{})}, 0);
}

export fn parakeet_demo(dir: [*:0]const u8, wave: [*:0]const u8, output: [*]u8, cap: usize) c_int {
    transcribe(std.mem.span(dir), std.mem.span(wave), output[0..cap]) catch |err| {
        _ = std.fmt.bufPrintSentinel(output[0..cap], "{s}", .{@errorName(err)}, 0) catch {};
        return 1;
    };
    return 0;
}
