//! The log-mel front end NeMo trains Parakeet on (`FilterbankFeatures`),
//! on the host in float64: pre-emphasis, a 512-point STFT of zero-centred
//! frames under a symmetric 400-sample Hann window, 128 Slaney mel filters,
//! natural log with a 2^-24 guard, then per-feature normalisation over the
//! valid frames (unbiased deviation, eps added to it). The extra frame the
//! centred STFT emits is dropped, as NeMo's length mask hides it: a clip of
//! n samples gives floor(n / hop) frames. Output is time-major: frame t's
//! bins are `out[t * mels ..][0..mels]`.
const std = @import("std");
const Config = @import("config.zig").Config;

const n_fft = 512;
const bins = n_fft / 2 + 1;

pub const Frontend = struct {
    gpa: std.mem.Allocator,
    mels: usize,
    hop: usize,
    pre_emphasis: f64,
    /// The window, centred in the FFT frame.
    window: [n_fft]f64,
    /// [mels][bins] triangular weights, and the bins [from, to) where each
    /// filter is not zero: a triangle covers a few of the 257.
    filters: []f64,
    spans: [][2]u16,
    cos_table: [n_fft / 2]f64,
    sin_table: [n_fft / 2]f64,

    pub fn init(gpa: std.mem.Allocator, c: *const Config) !Frontend {
        var f: Frontend = .{
            .gpa = gpa,
            .mels = c.mels,
            .hop = c.hop,
            .pre_emphasis = c.pre_emphasis,
            .window = @splat(0),
            .filters = try gpa.alloc(f64, c.mels * bins),
            .spans = try gpa.alloc([2]u16, c.mels),
            .cos_table = undefined,
            .sin_table = undefined,
        };
        const win = c.win_length;
        const lead = (n_fft - win) / 2;
        for (0..win) |i| f.window[lead + i] = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(win - 1)));
        for (0..n_fft / 2) |i| {
            const angle = -2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / n_fft;
            f.cos_table[i] = @cos(angle);
            f.sin_table[i] = @sin(angle);
        }
        slaney(f.filters, c.mels, @floatFromInt(c.sample_rate), c.f_min, c.f_max);
        for (f.spans, 0..) |*span, m| {
            const row = f.filters[m * bins ..][0..bins];
            var from: u16 = 0;
            while (from < bins and row[from] == 0) from += 1;
            var to: u16 = bins;
            while (to > from and row[to - 1] == 0) to -= 1;
            span.* = .{ from, to };
        }
        return f;
    }

    pub fn deinit(f: *Frontend) void {
        f.gpa.free(f.spans);
        f.gpa.free(f.filters);
    }

    /// Frames a clip of `samples` gives.
    pub fn frames(f: *const Frontend, samples: usize) usize {
        return samples / f.hop;
    }

    /// The normalised log-mel features of `pcm` (16 kHz, one channel):
    /// `frames(pcm.len) * mels` values, the caller's to free. At least two
    /// frames are needed for a deviation.
    pub fn compute(f: *const Frontend, gpa: std.mem.Allocator, pcm: []const f32) ![]f32 {
        const count = f.frames(pcm.len);
        if (count < 2) return error.AudioTooShort;
        const out = try gpa.alloc(f32, count * f.mels);
        errdefer gpa.free(out);
        // Pre-emphasised and centre-padded with n_fft/2 zeros each side.
        const padded = try gpa.alloc(f64, pcm.len + n_fft);
        defer gpa.free(padded);
        @memset(padded[0 .. n_fft / 2], 0);
        @memset(padded[n_fft / 2 + pcm.len ..], 0);
        for (pcm, 0..) |s, i| padded[n_fft / 2 + i] = @as(f64, s) - (if (i == 0) 0 else f.pre_emphasis * @as(f64, pcm[i - 1]));

        var re: [n_fft]f64 = undefined;
        var im: [n_fft]f64 = undefined;
        var power: [bins]f64 = undefined;
        for (0..count) |t| {
            for (0..n_fft) |i| {
                re[i] = padded[t * f.hop + i] * f.window[i];
                im[i] = 0;
            }
            f.fft(&re, &im);
            // As float32, where NeMo holds the power spectrum.
            for (0..bins) |k| power[k] = @as(f32, @floatCast(re[k] * re[k] + im[k] * im[k]));
            for (0..f.mels) |m| {
                var sum: f64 = 0;
                const span = f.spans[m];
                for (f.filters[m * bins ..][span[0]..span[1]], power[span[0]..span[1]]) |w, p| sum += w * p;
                out[t * f.mels + m] = @floatCast(@log(@as(f64, @as(f32, @floatCast(sum))) + 0x1p-24));
            }
        }
        // Per mel bin over the clip: zero mean, unit (unbiased) deviation.
        for (0..f.mels) |m| {
            var mean: f64 = 0;
            for (0..count) |t| mean += out[t * f.mels + m];
            mean /= @floatFromInt(count);
            var sq: f64 = 0;
            for (0..count) |t| {
                const d = out[t * f.mels + m] - mean;
                sq += d * d;
            }
            const dev = @sqrt(sq / @as(f64, @floatFromInt(count - 1))) + 1e-5;
            for (0..count) |t| out[t * f.mels + m] = @floatCast((out[t * f.mels + m] - mean) / dev);
        }
        return out;
    }

    /// In-place radix-2 FFT of n_fft complex values.
    fn fft(f: *const Frontend, re: *[n_fft]f64, im: *[n_fft]f64) void {
        var j: usize = 0;
        for (1..n_fft) |i| {
            var bit: usize = n_fft >> 1;
            while (j & bit != 0) : (bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                std.mem.swap(f64, &re[i], &re[j]);
                std.mem.swap(f64, &im[i], &im[j]);
            }
        }
        var len: usize = 2;
        while (len <= n_fft) : (len <<= 1) {
            const step = n_fft / len;
            var start: usize = 0;
            while (start < n_fft) : (start += len) {
                for (0..len / 2) |k| {
                    const wr = f.cos_table[k * step];
                    const wi = f.sin_table[k * step];
                    const a = start + k;
                    const b = a + len / 2;
                    const tr = re[b] * wr - im[b] * wi;
                    const ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
        }
    }
};

/// librosa's `filters.mel(norm="slaney")` on the Slaney (non-HTK) scale:
/// linear below 1 kHz, logarithmic above, each triangle scaled to unit area.
fn slaney(out: []f64, mels: usize, rate: f64, f_min: f64, f_max: f64) void {
    const lo = hzToMel(f_min);
    const hi = hzToMel(f_max);
    for (0..mels) |m| {
        const left = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(mels + 1)));
        const peak = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(m + 1)) / @as(f64, @floatFromInt(mels + 1)));
        const right = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(m + 2)) / @as(f64, @floatFromInt(mels + 1)));
        const area = 2.0 / (right - left);
        for (0..bins) |k| {
            const hz = @as(f64, @floatFromInt(k)) * rate / n_fft;
            const up = (hz - left) / (peak - left);
            const down = (right - hz) / (right - peak);
            // As float32, where librosa hands the filters over.
            out[m * bins + k] = @as(f32, @floatCast(@max(0, @min(up, down)) * area));
        }
    }
}

const mel_step = 200.0 / 3.0;
const log_from_hz = 1000.0;
const log_from_mel = log_from_hz / mel_step;
const log_step = @log(6.4) / 27.0;

fn hzToMel(hz: f64) f64 {
    return if (hz < log_from_hz) hz / mel_step else log_from_mel + @log(hz / log_from_hz) / log_step;
}

fn melToHz(mel: f64) f64 {
    return if (mel < log_from_mel) mel * mel_step else log_from_hz * @exp(log_step * (mel - log_from_mel));
}

const testing = std.testing;

fn testFrontend() !struct { Frontend, Config } {
    var c = try Config.parse(testing.allocator, @import("config.zig").test_json);
    errdefer c.deinit();
    return .{ try Frontend.init(testing.allocator, &c), c };
}

test "the FFT finds a tone in its bin, and Parseval holds" {
    var pair = try testFrontend();
    defer pair[1].deinit();
    defer pair[0].deinit();
    var re: [n_fft]f64 = undefined;
    var im: [n_fft]f64 = @splat(0);
    var energy: f64 = 0;
    for (&re, 0..) |*v, i| {
        v.* = @cos(2.0 * std.math.pi * 37.0 * @as(f64, @floatFromInt(i)) / n_fft) + 0.25;
        energy += v.* * v.*;
    }
    pair[0].fft(&re, &im);
    try testing.expectApproxEqAbs(@as(f64, n_fft / 2), re[37], 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.25 * n_fft), re[0], 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0), re[36], 1e-9);
    var spectrum: f64 = 0;
    for (re, im) |a, b| spectrum += a * a + b * b;
    try testing.expectApproxEqRel(energy, spectrum / n_fft, 1e-12);
}

test "Slaney filters: unit area triangles that tile the band" {
    var pair = try testFrontend();
    defer pair[1].deinit();
    defer pair[0].deinit();
    const f = &pair[0];
    try testing.expectApproxEqAbs(@as(f64, 15), hzToMel(1000), 1e-12);
    try testing.expectApproxEqRel(@as(f64, 4000), melToHz(hzToMel(4000)), 1e-12);
    // The first filter peaks at one mel step (about 46 Hz): bins 1 and 2 only.
    try testing.expect(f.filters[0] == 0 and f.filters[1] > 0 and f.filters[3] == 0);
    // Every filter is non-negative and none is empty.
    for (0..f.mels) |m| {
        var sum: f64 = 0;
        for (f.filters[m * bins ..][0..bins]) |w| {
            try testing.expect(w >= 0);
            sum += w;
        }
        try testing.expect(sum > 0);
    }
}

test "features are normalised per mel bin, and a clip gives floor(n / hop) frames" {
    const gpa = testing.allocator;
    var pair = try testFrontend();
    defer pair[1].deinit();
    defer pair[0].deinit();
    const f = &pair[0];
    var pcm: [16000 + 79]f32 = undefined;
    var prng: std.Random.DefaultPrng = .init(7);
    for (&pcm, 0..) |*s, i| s.* = 0.3 * @sin(@as(f32, @floatFromInt(i)) * 0.05) + 0.05 * (prng.random().float(f32) - 0.5);
    const mel = try f.compute(gpa, &pcm);
    defer gpa.free(mel);
    try testing.expectEqual(@as(usize, 100 * 128), mel.len);
    for ([_]usize{ 0, 17, 127 }) |m| {
        var mean: f64 = 0;
        var sq: f64 = 0;
        for (0..100) |t| mean += mel[t * 128 + m];
        mean /= 100;
        for (0..100) |t| sq += (mel[t * 128 + m] - mean) * (mel[t * 128 + m] - mean);
        try testing.expectApproxEqAbs(@as(f64, 0), mean, 1e-4);
        try testing.expectApproxEqAbs(@as(f64, 1), @sqrt(sq / 99), 1e-3);
    }
    try testing.expectError(error.AudioTooShort, f.compute(gpa, pcm[0..200]));
}
