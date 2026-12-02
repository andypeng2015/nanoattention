//! Host-side float32 arithmetic for Parakeet: checkpoint tensors read out as
//! f32 (dense, or MLX affine 8-bit: scale * code + bias per group), a
//! threaded matrix product over frame rows, and the small pointwise pieces.
//! The reference encoder and the RNN-T decoder are written in these; the
//! Metal kernels are checked against them.
const std = @import("std");
const weights = @import("weights");

pub const Store = weights.Store;

/// A checkpoint tensor's values as f32, the caller's to free. `shape` is
/// the logical shape: for an affine-quantized matrix, of its dequantized
/// values.
pub fn tensor(gpa: std.mem.Allocator, store: *const Store, name: []const u8, shape: []const usize) ![]f32 {
    const w = store.get(name, shape) catch |err| {
        std.debug.print("parakeet: tensor {s}: {s}\n", .{ name, @errorName(err) });
        return err;
    };
    defer if (w.quant != null) store.allocator.free(w.tensor.shape);
    var count: usize = 1;
    for (shape) |d| count *= d;
    const out = try gpa.alloc(f32, count);
    errdefer gpa.free(out);
    const base: [*]const u8 = @ptrCast(w.buffer.floats().ptr);
    const data = base + w.tensor.offset;
    if (w.quant) |q| {
        if (q.bits != 8 or w.tensor.dtype != .u8) return error.UnsupportedQuantization;
        const scales: [*]const u8 = @as([*]const u8, @ptrCast(q.scales.floats().ptr)) + q.scale_offset;
        const biases: [*]const u8 = @as([*]const u8, @ptrCast(q.biases.floats().ptr)) + q.bias_offset;
        const group = q.group_size;
        var g: usize = 0;
        while (g * group < count) : (g += 1) {
            const scale = float(scales, q.scale_dtype, g);
            const bias = float(biases, q.bias_dtype, g);
            for (out[g * group ..][0..group], data[g * group ..][0..group]) |*o, code| o.* = scale * @as(f32, @floatFromInt(code)) + bias;
        }
    } else {
        const dtype: u32 = @backingInt(w.tensor.dtype);
        for (out, 0..) |*o, i| o.* = float(data, dtype, i);
    }
    return out;
}

/// Element `i` of a float array of the store's dtype code (0 f32, 1 f16, 2 bf16).
fn float(p: [*]const u8, dtype: u32, i: usize) f32 {
    return switch (dtype) {
        0 => @bitCast(std.mem.readInt(u32, p[i * 4 ..][0..4], .little)),
        1 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[i * 2 ..][0..2], .little)))),
        else => @bitCast(@as(u32, std.mem.readInt(u16, p[i * 2 ..][0..2], .little)) << 16),
    };
}

const Lanes = 16;
const V = @Vector(Lanes, f32);

/// The dot product of two equal-length vectors, in four lanes of sixteen.
pub fn dot(a: []const f32, b: []const f32) f32 {
    var acc: [4]V = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * Lanes <= a.len) : (i += 4 * Lanes) {
        inline for (0..4) |k| acc[k] = @mulAdd(V, a[i + k * Lanes ..][0..Lanes].*, b[i + k * Lanes ..][0..Lanes].*, acc[k]);
    }
    var sum = @reduce(.Add, acc[0] + acc[1] + acc[2] + acc[3]);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// y[t] = W x[t] + bias for `rows` rows: W is [m, n] row-major, x rows are
/// `n` wide, y rows `m` wide. Rows are shared out over the machine's cores.
pub fn linear(w: []const f32, bias: ?[]const f32, x: []const f32, y: []f32, rows: usize, n: usize, m: usize) void {
    std.debug.assert(w.len == m * n and x.len >= rows * n and y.len >= rows * m);
    const Job = struct {
        w: []const f32,
        bias: ?[]const f32,
        x: []const f32,
        y: []f32,
        n: usize,
        m: usize,
        fn run(j: @This(), from: usize, to: usize) void {
            for (from..to) |t| {
                const xr = j.x[t * j.n ..][0..j.n];
                const yr = j.y[t * j.m ..][0..j.m];
                for (yr, 0..) |*o, r| o.* = dot(j.w[r * j.n ..][0..j.n], xr) + (if (j.bias) |b| b[r] else 0);
            }
        }
    };
    const job: Job = .{ .w = w, .bias = bias, .x = x, .y = y, .n = n, .m = m };
    const cores = @min(rows, @min(16, std.Thread.getCpuCount() catch 4));
    // Small products are not worth a thread's start.
    if (cores <= 1 or rows * n * m < 1 << 22) return job.run(0, rows);
    var threads: [16]?std.Thread = @splat(null);
    const each = (rows + cores - 1) / cores;
    for (0..cores) |c| {
        const from = c * each;
        const to = @min(rows, from + each);
        if (from >= to) break;
        threads[c] = std.Thread.spawn(.{}, Job.run, .{ job, from, to }) catch {
            job.run(from, to);
            continue;
        };
    }
    for (threads) |t| if (t) |thread| thread.join();
}

/// y = W x (+ bias) for one vector, four rows of W at a time: each row is
/// one fused multiply-add chain of sixteen lanes, and four of them keep
/// the core's multiply-add units busy. W is [y.len, x.len] row-major.
pub fn matvec(w: []const f32, bias: ?[]const f32, x: []const f32, y: []f32) void {
    const n = x.len;
    std.debug.assert(w.len == y.len * n);
    var r: usize = 0;
    while (r + 4 <= y.len) : (r += 4) {
        var acc: [4]V = @splat(@splat(0));
        var k: usize = 0;
        while (k + Lanes <= n) : (k += Lanes) {
            const xv: V = x[k..][0..Lanes].*;
            inline for (0..4) |j| acc[j] = @mulAdd(V, w[(r + j) * n + k ..][0..Lanes].*, xv, acc[j]);
        }
        inline for (0..4) |j| {
            var sum = @reduce(.Add, acc[j]);
            for (k..n) |e| sum += w[(r + j) * n + e] * x[e];
            y[r + j] = sum + (if (bias) |b| b[r + j] else 0);
        }
    }
    while (r < y.len) : (r += 1) y[r] = dot(w[r * n ..][0..n], x) + (if (bias) |b| b[r] else 0);
}

/// A few threads that share out one matrix-vector product at a time: the
/// decoder's products are megabytes each and bound by how fast one core can
/// read memory, so three more cores read three more shares. Between
/// `begin` and `end` (one utterance's decoding) the workers spin on a
/// counter, so handing them a product costs about a microsecond; outside
/// it they sleep.
pub const Pool = struct {
    io: std.Io,
    threads: [max_workers]?std.Thread = @splat(null),
    workers: usize = 0,
    /// Workers sleep on this between utterances.
    wake: std.Io.Semaphore = .{ .permits = 0 },
    asleep: std.Io.Semaphore = .{ .permits = 0 },
    active: std.atomic.Value(bool) = .init(false),
    quit: std.atomic.Value(bool) = .init(false),
    /// Goes up as a product is published; `finished` as each worker's share ends.
    seq: std.atomic.Value(u32) = .init(0),
    finished: std.atomic.Value(u32) = .init(0),
    job: Job = undefined,

    pub const max_workers = 3;

    const Job = struct {
        w: []const f32,
        bias: ?[]const f32,
        x: []const f32,
        y: []f32,

        /// Share `part` of `parts`: whole groups of four rows.
        fn run(j: Job, part: usize, parts: usize) void {
            const rows = j.y.len;
            const each = (rows / parts + 3) / 4 * 4;
            const from = @min(rows, part * each);
            const to = if (part + 1 == parts) rows else @min(rows, from + each);
            if (from >= to) return;
            const n = j.x.len;
            matvec(j.w[from * n .. to * n], if (j.bias) |b| b[from..to] else null, j.x, j.y[from..to]);
        }
    };

    /// Starts the workers. The pool must not move afterwards.
    pub fn start(p: *Pool) void {
        const cores = std.Thread.getCpuCount() catch 2;
        const want = @min(max_workers, cores -| 1);
        // A worker may first run after the caller has published its first job.
        const initial_seq = p.seq.load(.acquire);
        for (0..want) |i| {
            p.threads[i] = std.Thread.spawn(.{}, work, .{ p, i + 1, initial_seq }) catch break;
            p.workers += 1;
        }
    }

    pub fn stop(p: *Pool) void {
        p.quit.store(true, .release);
        for (0..p.workers) |_| p.wake.post(p.io);
        for (p.threads) |t| if (t) |thread| thread.join();
        p.workers = 0;
        p.threads = @splat(null);
    }

    /// The workers start spinning: products are about to come.
    pub fn begin(p: *Pool) void {
        p.active.store(true, .release);
        for (0..p.workers) |_| p.wake.post(p.io);
    }

    /// No more products for now: the workers go back to sleep, and are
    /// asleep when this returns.
    pub fn end(p: *Pool) void {
        p.active.store(false, .release);
        for (0..p.workers) |_| p.asleep.waitUncancelable(p.io);
    }

    /// y = W x (+ bias), shared out; between `begin` and `end` only.
    pub fn apply(p: *Pool, w: []const f32, bias: ?[]const f32, x: []const f32, y: []f32) void {
        if (p.workers == 0) return matvec(w, bias, x, y);
        p.job = .{ .w = w, .bias = bias, .x = x, .y = y };
        p.finished.store(0, .release);
        _ = p.seq.fetchAdd(1, .acq_rel);
        p.job.run(0, p.workers + 1);
        while (p.finished.load(.acquire) != p.workers) std.atomic.spinLoopHint();
    }

    fn work(p: *Pool, part: usize, initial_seq: u32) void {
        // Kept across sleeps: a product published before this thread woke
        // is still one it has not done.
        var seen = initial_seq;
        while (true) {
            p.wake.waitUncancelable(p.io);
            if (p.quit.load(.acquire)) return;
            while (p.active.load(.acquire)) {
                const now = p.seq.load(.acquire);
                if (now == seen) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                seen = now;
                p.job.run(part, p.workers + 1);
                _ = p.finished.fetchAdd(1, .acq_rel);
            }
            p.asleep.post(p.io);
        }
    }
};

/// LayerNorm over each `n`-wide row, in place: the biased variance, eps
/// inside the root.
pub fn layerNorm(x: []f32, n: usize, gamma: []const f32, beta: []const f32, eps: f32) void {
    var at: usize = 0;
    while (at < x.len) : (at += n) {
        const row = x[at..][0..n];
        var mean: f64 = 0;
        for (row) |v| mean += v;
        mean /= @floatFromInt(n);
        var sq: f64 = 0;
        for (row) |v| sq += (v - mean) * (v - mean);
        const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(n)) + eps));
        const m: f32 = @floatCast(mean);
        for (row, gamma, beta) |*v, g, b| v.* = (v.* - m) * inv * g + b;
    }
}

pub fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

test "the threaded product equals the plain one, with and without a bias" {
    const gpa = std.testing.allocator;
    const rows = 37;
    const n = 1024;
    const m = 131;
    var prng: std.Random.DefaultPrng = .init(3);
    const r = prng.random();
    const w = try gpa.alloc(f32, m * n);
    defer gpa.free(w);
    const x = try gpa.alloc(f32, rows * n);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, rows * m);
    defer gpa.free(y);
    const bias = try gpa.alloc(f32, m);
    defer gpa.free(bias);
    for (w) |*v| v.* = r.float(f32) - 0.5;
    for (x) |*v| v.* = r.float(f32) - 0.5;
    for (bias) |*v| v.* = r.float(f32);
    linear(w, bias, x, y, rows, n, m);
    for ([_][2]usize{ .{ 0, 0 }, .{ 36, 130 }, .{ 19, 64 } }) |at| {
        var want: f64 = bias[at[1]];
        for (0..n) |k| want += @as(f64, w[at[1] * n + k]) * x[at[0] * n + k];
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), y[at[0] * m + at[1]], 1e-3);
    }
}

test "LayerNorm centres and scales each row" {
    var x = [_]f32{ 1, 2, 3, 4, 10, 10, 10, 10 };
    const gamma = [_]f32{ 1, 1, 2, 1 };
    const beta = [_]f32{ 0, 0, 0, 5 };
    layerNorm(&x, 4, &gamma, &beta, 1e-5);
    const dev = @sqrt(@as(f32, 1.25) + 1e-5);
    try std.testing.expectApproxEqAbs(-1.5 / dev, x[0], 1e-5);
    try std.testing.expectApproxEqAbs(2 * 0.5 / dev, x[2], 1e-5);
    try std.testing.expectApproxEqAbs(1.5 / dev + 5, x[3], 1e-5);
    // A constant row has no variance: it becomes its bias.
    try std.testing.expectApproxEqAbs(@as(f32, 0), x[4], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5), x[7], 1e-5);
}

test "the four-row product equals the plain one, remainder rows and columns included" {
    var prng: std.Random.DefaultPrng = .init(5);
    const r = prng.random();
    const rows = 9;
    const cols = 70;
    var w: [rows * cols]f32 = undefined;
    var x: [cols]f32 = undefined;
    var bias: [rows]f32 = undefined;
    for (&w) |*v| v.* = r.float(f32) - 0.5;
    for (&x) |*v| v.* = r.float(f32) - 0.5;
    for (&bias) |*v| v.* = r.float(f32);
    var got: [rows]f32 = undefined;
    matvec(&w, &bias, &x, &got);
    for (0..rows) |row| {
        var want: f64 = bias[row];
        for (0..cols) |k| want += @as(f64, w[row * cols + k]) * x[k];
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(want)), got[row], 1e-5);
    }
}

test "the pool's shared product equals the plain one, utterance after utterance" {
    const gpa = std.testing.allocator;
    var prng: std.Random.DefaultPrng = .init(6);
    const r = prng.random();
    const rows = 1025;
    const cols = 640;
    const w = try gpa.alloc(f32, rows * cols);
    defer gpa.free(w);
    const bias = try gpa.alloc(f32, rows);
    defer gpa.free(bias);
    const want = try gpa.alloc(f32, rows);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, rows);
    defer gpa.free(got);
    var x: [cols]f32 = undefined;
    for (w) |*v| v.* = r.float(f32) - 0.5;
    for (bias) |*v| v.* = r.float(f32);
    var pool: Pool = .{ .io = std.testing.io };
    pool.start();
    defer pool.stop();
    for (0..3) |_| {
        pool.begin();
        for (0..50) |_| {
            for (&x) |*v| v.* = r.float(f32) - 0.5;
            matvec(w, bias, &x, want);
            @memset(got, -9);
            pool.apply(w, bias, &x, got);
            try std.testing.expectEqualSlices(f32, want, got);
        }
        pool.end();
    }
}

test "a newly started pool can immediately process its first product" {
    const w = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for (0..16) |_| {
        var pool: Pool = .{ .io = std.testing.io };
        pool.start();
        defer pool.stop();
        var got: [8]f32 = undefined;
        pool.begin();
        pool.apply(&w, null, &.{1}, &got);
        pool.end();
        try std.testing.expectEqualSlices(f32, &w, &got);
    }
}
