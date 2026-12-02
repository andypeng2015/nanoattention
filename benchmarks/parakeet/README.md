# Matched Parakeet benchmark

We ran NVIDIA Parakeet Unified English 0.6B on a 60-core-GPU M3 Ultra with 256 GiB of unified memory. All three engines used the same Q8_0 weights, FP32 activations, 16 kHz PCM, padding, log-mel features, greedy RNN-T rule, ten-symbol limit per frame and transcript formatting. Batch size was one.

## Optimized native vs. the previous build and MLX

These are median warm times from PCM samples to text, including GPU completion. We timed each clip 24 times per engine and ran the six possible execution orders equally often. The previous native build is `cf13d07c`. Matched MLX uses the same optimized frontend as the new native engine.

| Clip | Previous native | Optimized native | Matched MLX | Native speedup vs. previous | Native speedup vs. MLX |
| --- | ---: | ---: | ---: | ---: | ---: |
| JFK, 11.00 s | 52.59 ms | 36.17 ms | 81.49 ms | 1.45× | 2.25× |
| FLEURS, 10.56 s | 52.11 ms | 36.88 ms | 83.61 ms | 1.41× | 2.27× |
| Dots, 35.33 s | 129.54 ms | 105.93 ms | 313.46 ms | 1.22× | 2.96× |

On JFK, the native frontend fell from 4.51 to 2.44 ms, the encoder from 38.75 to 28.50 ms and the decoder from 9.29 to 5.23 ms. The MLX encoder took 34.20 ms on JFK. On the longer Dots clip, MLX still encoded faster (63.89 vs. 70.26 ms), while native decoded the 225 tokens in 27.60 ms versus 241.57 ms for MLX.

All three engines returned identical tokens and text on every trial. We also checked silence and a speech excerpt. On all five inputs the optimized native frontend and encoder produced bit-identical tensors to the previous build. [Raw trials, per-stage timings, token IDs and sample hashes](native-speedrun.json)

The optimized iOS app matched all 79 Mac token IDs on JFK and FLEURS in the iPhone 18 Pro Max simulator running iOS 27.2. We also built and signed the arm64 iPhone app. Physical-device inference remains unverified. [Simulator outputs](optimized-ios-simulator.json)

## Original full-model benchmark (`cf13d07c`)

Each implementation runs its own encoder and RNN-T decoder. Both use the production Zig log-mel frontend and the same vocabulary and detokenizer. The timer starts with already-loaded PCM and ends with token IDs and text in host memory. It includes padding, model inference, GPU completion and text conversion. The MLX encoder output stays on the GPU for its decoder. On macOS the native engine runs the encoder on Metal and its RNN-T decoder on CPU cores.

| Clip | Native median (IQR) | MLX median (IQR) | MLX / native time |
| --- | ---: | ---: | ---: |
| JFK, 11.00 s | 52.52 ms (51.77–53.43) | 81.34 ms (80.59–82.47) | 1.55× |
| FLEURS, 10.56 s | 52.43 ms (52.01–53.58) | 83.47 ms (82.01–85.44) | 1.59× |

The difference is in decoding. On JFK the native decoder took 9.55 ms and the MLX decoder took 43.21 ms. The MLX implementation uses parakeet-mlx 0.8.0 model modules with a token-only greedy loop. It reuses predictor state across blanks and evaluates up to eight candidate frames per dispatch. The loop omits per-step confidence scores and timestamps. An untimed check compared its token sequence with the stock MLX decoder on each clip. [All full-model trials and stage medians](matched-model.json)

## Original encoder control

Here we swap only the encoder. Both sides take the identical time-major float32 log-mel features and return an owned, contiguous float32 encoder output in host memory after GPU completion. The same native RNN-T decoder consumes both outputs. MLX had the lower median encoder latency on both clips.

| Clip | Native encoder | MLX encoder | Largest absolute output difference |
| --- | ---: | ---: | ---: |
| JFK | 38.70 ms | 34.60 ms | 3.1e-6 |
| FLEURS | 38.54 ms | 34.33 ms | 4.1e-6 |

Both paths use FP32 activations. The native encoder folds batch normalization into convolution parameters and uses its Metal kernels. In the MLX arm, the published MLX architecture uses its own kernels and inference-mode batch normalization. Feature hashes, encoder shapes and errors, every token, and per-trial timings are available in the [encoder control data](matched-encoders.json).

## Original same-file transcribe.cpp control

In a separate set of 20 alternating warm pairs per clip, native and transcribe.cpp both used the same GGUF coefficients, padded PCM, batch size and four CPU decoder threads. From PCM to text, the JFK medians were 52.63 ms native and 67.60 ms transcribe.cpp (1.28×). FLEURS measured 52.21 ms and 66.52 ms (1.27×). Both implementations returned matching frame counts, token IDs and text in every trial. [Control configuration and raw trials](matched-transcribe-cpp.json)

## Original paired measurement protocol

Both models stay resident throughout an experiment. After validating outputs, the harness runs three warmup pairs per clip followed by twenty measured pairs. It alternates native-first and MLX-first within each clip and alternates the clip order. It records each arm's monotonic wall time for each pair. Reported speed ratios divide the two medians. File reads, model loading and the untimed parity checks are outside the timer. The machine's clocks and thermal state were under macOS control. These measurements cover these two short clips on this machine.

## Reproduce

Use Zig 0.17.0, the macOS SDK and an Apple Silicon Python environment with MLX 0.32.5 and parakeet-mlx 0.8.0. Run from the repository root. Start with the [pinned Q8_0 GGUF](https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf/tree/843b1b175ace04f5a89d379c79e2518c0d065b25) and the [pinned MLX architecture YAML](https://huggingface.co/littlebearlabs/parakeet-unified-en-0.6b-mlx/blob/9e77fe17aaad040ae27d6eb8fb27e58febe4eb34/model_config.yaml). MLX loads weights directly from the native safetensors file, and the loader verifies the YAML digest and vocabulary.

```sh
zig build parakeet -Doptimize=ReleaseFast
zig-out/bin/parakeet convert parakeet-unified-en-0.6b-Q8_0.gguf checkpoint
python3 tools/parakeet_check_q8_gguf.py parakeet-unified-en-0.6b-Q8_0.gguf checkpoint
run_dir=$(mktemp -d)
mkdir -p "$run_dir/baseline/benchmarks/parakeet"
git archive cf13d07c src | tar -x -C "$run_dir/baseline"
cp benchmarks/parakeet/bridge.zig benchmarks/parakeet/build_bridge.sh "$run_dir/baseline/benchmarks/parakeet/"
"$run_dir/baseline/benchmarks/parakeet/build_bridge.sh" "$run_dir/baseline.dylib"
benchmarks/parakeet/build_bridge.sh "$run_dir/candidate.dylib"
```

The longer recording is the [35-second Dots WAV at transcribe.cpp revision 762cd9f9](https://github.com/handy-computer/transcribe.cpp/blob/762cd9f9df42975a91a2690012fa12c3f34d2528/samples/dots.wav). To reproduce all five validation inputs, download that fixture and generate the silence and cropped speech samples.

```sh
curl -fsSL https://raw.githubusercontent.com/handy-computer/transcribe.cpp/762cd9f9df42975a91a2690012fa12c3f34d2528/samples/dots.wav -o "$run_dir/dots.wav"
python3 - "$run_dir" <<'PYTHON'
from pathlib import Path
import sys, wave

dest = Path(sys.argv[1])
with wave.open("docs/media/parakeet/jfk.wav", "rb") as source:
    source.setpos(6761)
    crop = source.readframes(83912 - 6761)
for name, pcm in [("short-silence.wav", bytes(8013 * 2)), ("cropped-speech.wav", crop)]:
    with wave.open(str(dest / name), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
PYTHON
python3 benchmarks/parakeet/compare_builds.py \
  --baseline "$run_dir/baseline.dylib" --candidate "$run_dir/candidate.dylib" \
  --checkpoint checkpoint --model-config model_config.yaml --output "$run_dir/native-speedrun.json" \
  --check-only "$run_dir/short-silence.wav" --check-only "$run_dir/cropped-speech.wav" \
  docs/media/parakeet/jfk.wav docs/media/parakeet/fleurs-en.wav "$run_dir/dots.wav"
```

For the original two-engine experiments, use the same baseline build.

```sh
for decoder in shared mlx; do
  python3 benchmarks/parakeet/compare_encoders.py \
    --bridge "$run_dir/baseline.dylib" \
    --checkpoint checkpoint --model-config model_config.yaml \
    --mlx-decoder "$decoder" --output "$run_dir/parakeet-$decoder.json" \
    docs/media/parakeet/jfk.wav docs/media/parakeet/fleurs-en.wav
done
```

The [MLX loader](../../tools/parakeet_mlx_q8.py) repacks the existing 8-bit codes into uint32 words. It widens each scale and affine bias to float32 exactly and uses groups of 32 for the quantized projections. The four predictor LSTM matrices are expanded once to float32, as in the native CPU decoder. The [verification counts](weight-identity.json) cover all 961 source GGUF tensors and all 1,403 parameters in the loaded MLX model. The [GGUF checker](../../tools/parakeet_check_q8_gguf.py) verifies the stored coefficients and scales. See the [original clips and recording credits](../../docs/media/parakeet/README.md).
