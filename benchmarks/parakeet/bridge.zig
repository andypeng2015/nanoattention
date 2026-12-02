// Benchmark-only entry points for swapping encoders between the production
// log-mel frontend and RNN-T decoder. Releases every temporary via its owner.
const std = @import("std");
const asr = @import("asr");

const alloc = std.heap.c_allocator;
const Handle = struct { threaded: std.Io.Threaded, model: *asr.Model };

export fn bench_load(checkpoint: [*:0]const u8) ?*Handle {
    const h = alloc.create(Handle) catch return null;
    h.threaded = std.Io.Threaded.init(alloc, .{});
    h.model = asr.Model.load(alloc, h.threaded.io(), std.mem.span(checkpoint)) catch |err| {
        std.debug.print("Loading checkpoint: {s}\n", .{@errorName(err)});
        h.threaded.deinit();
        alloc.destroy(h);
        return null;
    };
    return h;
}

export fn bench_close(h: *Handle) void {
    h.model.deinit();
    h.threaded.deinit();
    alloc.destroy(h);
}

export fn bench_mel(h: *Handle, padded: [*]const f32, n: usize, count: *usize) ?[*]f32 {
    const out = h.model.frontend.compute(alloc, padded[0..n]) catch return null;
    count.* = out.len;
    return out.ptr;
}

export fn bench_encode(h: *Handle, mel: [*]const f32, n: usize, count: *usize) ?[*]f32 {
    const bins = h.model.config.mels;
    if (n % bins != 0) return null;
    const out = h.model.encoder.encode(alloc, mel[0..n], n / bins) catch return null;
    count.* = out.len;
    return out.ptr;
}

export fn bench_free(data: [*]f32, n: usize) void {
    alloc.free(data[0..n]);
}

export fn bench_decode(h: *Handle, enc: [*]const f32, n: usize, token_buf: [*]u32, token_cap: usize, text_buf: [*]u8, text_cap: usize) isize {
    const dim = h.model.config.d_model;
    if (n % dim != 0) return -1;
    const tokens = h.model.decoder.decode(alloc, enc[0..n], n / dim) catch return -1;
    defer alloc.free(tokens);
    const text = h.model.decoder.text(alloc, tokens) catch return -1;
    defer alloc.free(text);
    if (tokens.len > token_cap or text.len >= text_cap) return -1;
    @memcpy(token_buf[0..tokens.len], tokens);
    @memcpy(text_buf[0..text.len], text);
    text_buf[text.len] = 0;
    return @intCast(tokens.len);
}

export fn bench_text(h: *Handle, tokens: [*]const u32, count: usize, text_buf: [*]u8, text_cap: usize) c_int {
    const text = h.model.decoder.text(alloc, tokens[0..count]) catch return -1;
    defer alloc.free(text);
    if (text.len >= text_cap) return -1;
    @memcpy(text_buf[0..text.len], text);
    text_buf[text.len] = 0;
    return 0;
}
