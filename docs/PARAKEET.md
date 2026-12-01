# Parakeet: speech to text

`parakeet` runs NVIDIA's [parakeet-unified-en-0.6b](https://huggingface.co/nvidia/parakeet-unified-en-0.6b) (a 24-layer FastConformer encoder with an RNN-T head, 618 M parameters, English, cased and punctuated) on Apple Silicon: features and decoding on the host, the whole encoder in Metal. It is a third engine beside `flint` and `nano`, sharing the Metal bridge (`src/metal.m`, unchanged) and the weight store (`src/weights.zig`); other packages link it as the `parakeet` module.

| file | role |
| --- | --- |
| `src/parakeet/asr.zig` | the library: `Model.load`, `Model.transcribe`, `convert` |
| `src/parakeet/config.zig` | `config.json`, failing closed on anything not implemented |
| `src/parakeet/mel.zig` | NeMo's log-mel front end in float64 on the host |
| `src/parakeet/reference.zig` | the whole encoder on the host in float32: the reference |
| `src/parakeet/encoder.zig`, `kernels.metal`, `gpu.zig` | the conformer blocks on Metal |
| `src/parakeet/decoder.zig` | predictor, joint and greedy RNN-T decoding on the host |
| `src/parakeet/convert.zig`, `tools/parakeet_convert.py` | checkpoint conversion (the two write the same bytes) |
| `src/parakeet/kernel_tests.zig` | headless Metal tests of every kernel against CPU code |
| `src/parakeet/main.zig` | the `parakeet` CLI |

## Use

```sh
zig build parakeet -Doptimize=ReleaseFast        # needs no Lean: none of the generated bindings are used
zig-out/bin/parakeet convert parakeet-unified-en-0.6b-Q8_0.gguf CHECKPOINT
zig-out/bin/parakeet transcribe CHECKPOINT clip.wav
zig-out/bin/parakeet transcribe CHECKPOINT clip.wav --repeats=4      # JSON, the last (warm) run's timings
zig-out/bin/parakeet transcribe CHECKPOINT clip.wav --compare        # Metal's encoder against the host's
zig build test-parakeet
```

From another package (`build.zig.zon` dependency `nanoattention`):

```zig
const asr = b.dependency("nanoattention", .{ .target = target, .optimize = optimize }).module("parakeet");
// ...
var model = try asr.Model.load(gpa, io, checkpoint_dir);
defer model.deinit();
const result = try model.transcribe(gpa, pcm, .{});   // 16 kHz, one channel, f32
defer result.deinit(gpa);
```

## The checkpoint

A directory: `config.json` (`model_type` `parakeet`, the encoder, predictor, joint and front-end numbers, the 1,025-piece vocabulary) and `model.safetensors`. It is made from the GGUF that transcribe.cpp's converter publishes for this model (`handy-computer/parakeet-unified-en-0.6b-gguf`, `parakeet-unified-en-0.6b-Q8_0.gguf`, 731 MB) and changes no value:

- F32 and F16 tensors are copied.
- A Q8_0 tensor (blocks of 32: an f16 scale `d` and 32 int8 `q`, value `d * q`) becomes the MLX affine 8-bit triple the weight store already binds: `X.weight` u8 codes (`q + 128`), `X.scales` f16 (`d`), `X.biases` f16 (`-128 d`), group size 32. `scale * code + bias` is `d * q` exactly; the converter refuses a bias that is not exact in f16.
- Shapes are row-major with singleton kernel axes dropped. The data section starts on a 64-byte boundary and every tensor is a whole number of words, so kernels read f32 and f16 arrays in place.

225 matrices are 8-bit, the 48 block pointwise convolutions f16, everything else f32; 729 MB mapped. The weights keep the NVIDIA Open Model License; nothing here relicenses or bundles them.

## What runs where

1. **Front end (host, float64).** Pre-emphasis 0.97, 256 zeros each side, 512-point FFT under a symmetric 400-sample Hann window every 160 samples, 128 Slaney mel filters, `ln(x + 2^-24)`, per-feature normalisation over the clip (unbiased deviation, eps on the deviation). The centred STFT's extra frame is dropped: `floor(n / 160)` frames. A clip shorter than 1.5 s is padded to it and 400 ms of silence follows every clip, as the model's publisher does.
2. **Encoder (Metal).** One command buffer per utterance, one launch per operation, a barrier between launches (the bridge's).
   - *Subsampling:* three stride-2 stages of 256 channels. The first two (conv 3x3, relu, depthwise 3x3) are one launch, so the largest image of the model is never stored; then pointwise, depthwise, pointwise, a channel-major flatten, and the projection to 1,024 scaled by 32. 80 ms a frame.
   - *Each of the 24 blocks:* LayerNorm; feed-forward (two linears, silu) at half weight; relative-position attention; the conv module (pointwise, GLU, depthwise 9 with the batch norm folded at load, silu, pointwise); feed-forward; LayerNorm. 23 launches a block. Bias, activation, scale and the residual add ride in the linear kernel's store.
3. **RNN-T (host, float32).** Embedding and two LSTM layers of 640, the joint, greedy decoding with at most 10 symbols a frame. Weights are dequantized once at load. A launch per symbol would cost more than the arithmetic, so the products run on the CPU: four rows at a time as fused multiply-add chains, shared out over three worker threads that spin while an utterance decodes and sleep otherwise (`host.Pool`). The first layer's product with a token's embedding depends only on the token and is kept per token.

`pk_linear_q8` / `pk_linear_f16` / `pk_linear_f32`: a threadgroup of 128 computes a tile of 32 rows by 64 outputs on the matrix units. Per block of 32 inputs (exactly one affine group) the group stages the tile's 64 x 32 weights as float32 in threadgroup memory, each thread 16 of them; each SIMD group then accumulates its 32 x 16 outputs from the activations, read straight from the arena, in four 8 x 8 x 8 steps.

Attention is three matrix products per head on the same units, both operands read from the arena: content dots `(Q + u) K'` and position dots `(Q + v) PP'` in 32 x 32 tiles (the keys' side loaded transposed), one pass per score row that adds the shifted position term and takes the softmax in place, then the mix `A V`. A first version computed one score per thread; at 35 s of audio it took 86 of 234 ms and this takes about 10.

Arena arrays are padded to whole 32-row tiles. Rows past the utterance are zeros where a tiled kernel reads them and weigh nothing in the softmax.

## Correctness, as checked

- `zig build test-parakeet`: the front end (FFT against a tone and Parseval, filter shape, normalisation), config refusal, the conversion's names and shapes, detokenisation, and every kernel against CPU code on random data with partly filled tiles (`kernel_tests.zig`).
- `--compare` on the real checkpoint: the Metal encoder's output (mel features in, encoder frames out) against `reference.zig`'s, which is written from the model's definition and shares no code with the kernels. Largest absolute difference 3.6e-6 (11 s clip) and 4.5e-6 (35 s clip) on values up to 2.9, with identical tokens.
- transcribe.cpp (the engine this model's GGUF is published for, built at commit `762cd9f9df`) gives the same text as this engine on `jfk.wav`, `dots.wav` and a 5.8 s synthesized sentence, character for character.
- Transcripts, Metal path, converted Q8_0 checkpoint: transcribe.cpp's `samples/jfk.wav` gives "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country." (its own test accepts this model's output within three edits of the comma form); `dots.wav`, `fleurs-en.wav` and `product-names.wav` read correctly by ear and eye. No word-error-rate run has been made.
- `parakeet convert` and `tools/parakeet_convert.py` produce the same `model.safetensors`, byte for byte (`cmp`).

There are no golden tensors from NeMo here: the upstream `.nemo` (2.5 GB, PyTorch) was not run. The reference is this repository's own host implementation plus the transcripts above.

## Speed

Apple M4 Pro (10 performance cores, 20-core GPU, 48 GB), `-Doptimize=ReleaseFast`, milliseconds for one utterance, warm.

| clip | audio | front end | encoder (Metal) | decode | total | x real time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a 5.8 s sentence | 5.8 s | 2 | 41 | 8 | 51 | 113 |
| `jfk.wav` | 11.0 s | 3 | 58 | 9 | 70 | 156 |
| `dots.wav` | 35.3 s | 11 | 156 | 44 | 211 | 167 |

Against transcribe.cpp on the same machine, same weights (its Q8_0 GGUF), Metal backend, built from commit `762cd9f9df` with CMake's Release defaults: three rounds, the two engines alternating per clip, each process transcribing the clip five times and reporting its last run.

| clip | this engine | transcribe.cpp |
| --- | ---: | ---: |
| 5.8 s sentence | 50.1 to 51.2 ms | 54.5 to 66.9 ms |
| `jfk.wav` (11 s) | 68.5 to 70.1 ms | 82.2 to 87.1 ms |
| `dots.wav` (35 s) | 209.1 to 209.6 ms | 249.3 to 323.9 ms |

The comparison is not quite like for like, in transcribe.cpp's favour: this engine pads every clip (to 1.5 s, plus 400 ms of silence), so it encodes 5 more frames than transcribe.cpp's CLI on each clip. Stage by stage on `jfk.wav`: encoder 58 against 74 ms, decoder 9 against 10.5, front end 3 against 0.7. No lock, no thermal control, one machine: a measurement, not a benchmark suite.

Where the time went, in the order it was found (`FLINT_PROFILE=1`, the bridge's per-kernel profiler):

| change | `jfk.wav` | `dots.wav` |
| --- | ---: | ---: |
| first working version (subsampling and decoding on the host, one float32 thread) | 124 | 472 |
| subsampling on Metal | 89 | 370 |
| decoder: four-row fused multiply-add products, the first layer kept per token | 81 | 334 |
| decoder: products shared over three spinning workers | 73 | 288 |
| attention on the matrix units | 70 | 211 |

Tried and dropped: decoding on the 8-bit codes in place (a quarter of the bytes, but widening each code cost more than reading a float: 25 ms became 33).

Loading maps the checkpoint in 40 to 140 ms; the first utterance of a process also pays for Metal building each kernel on first use (about 0.4 s), which a caller hides by transcribing a second and a half of silence at load.

## Limits

- One model: the RNN-T head with full attention. TDT heads (parakeet-tdt v2 and v3), limited-context attention and streaming are refused at load.
- One utterance at a time, at most 1,536 encoder frames (123 s): the attention's score arrays grow with the square of the frames. Longer audio has to be cut by the caller.
- No vocabulary biasing, timestamps or confidences are returned, though the decoder has what they need.
- About three quarters of the encoder's time is the 8-bit linear kernel, which is one tile shape with no tuning; projections sharing an input (q, k, v) are separate launches.
- No knobs and no fusion: launches run serially behind barriers.
- Lean certificates do not cover these kernels.
