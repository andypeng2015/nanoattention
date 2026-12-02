# nanoattention

nanoattention runs language, vision, and speech models locally on Apple Silicon. Zig loads the weights and manages inference state. Metal runs the GPU kernels.

| Executable | What you can run |
| --- | --- |
| `nano` | Chat with Liquid AI LFM3 or Thinking Machines Inkling 2 Mini. Inkling also accepts image prompts. LFM2.5 and supported Qwen checkpoints have token-level inference. |
| `flint` | Generate text with Recursive Flint. A persistent session can reuse the KV cache across conversation turns. |
| `parakeet` | Transcribe an English WAV file into punctuated text with NVIDIA Parakeet Unified English 0.6B. |

## Transcribe a WAV file

Start in the repository root on an Apple Silicon Mac with Zig 0.17.0 and the macOS SDK from Xcode or Command Line Tools. Download the [Parakeet Q8_0 GGUF](https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf) into the current directory.

```sh
zig build parakeet -Doptimize=ReleaseFast
zig-out/bin/parakeet convert parakeet-unified-en-0.6b-Q8_0.gguf checkpoint/
zig-out/bin/parakeet transcribe checkpoint/ clip.wav
```

Convert the weights once, then reuse `checkpoint/` for each clip. Parakeet processes one clip at a time, up to about two minutes. The [Parakeet guide](docs/PARAKEET.md) covers supported audio, the Zig API, and measured transcription times.

## Generate text

The language engines also need Lean/Lake 4.35.0 and Python 3.9+ at build time to check the generated kernel bindings. Download the [LFM3 4-bit checkpoint](https://huggingface.co/LiquidAI/LFM3-1.7B-MLX-4bit) and point `nano` at the directory containing its weights and tokenizer.

```sh
zig build -Doptimize=ReleaseSafe
zig-out/bin/nano run /path/to/LFM3-1.7B-MLX-4bit "Why is the sky blue?"
```

Use `nano chat` with the same directory for an interactive session. For image prompts, use the [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and pass `--image photo.jpg` to `nano run`. For Flint, the [unofficial INT4 mirror](https://codegraff.com/flint) provides the tested export of [Recursive’s model](https://huggingface.co/RecursiveSI/flint). The Flint helper uses the checkpoint’s chat template and requires the Python packages `transformers` and `tokenizers`.

```sh
python3 tools/chat.py /path/to/flint-int4 "Write a Python binary search function."
```

## Documentation

- [LFM3 command-line guide](docs/CLI.md) and [CodeGraff local provider setup](docs/CODEGRAFF.md)
- [Engine design](docs/MEGAKERNEL.md) and [C API for embedding the engine](include/nano.h)
- [Inkling evaluation results](benchmarks/inkling-eval-v034.md), [Liquid AI benchmarks](benchmarks/liquid-attention.md), and [Flint benchmarks](benchmarks/README.md)
- [Lean proofs](proofs/README.md) for scheduling, indexing, and kernel launch geometry

Original code is [MIT licensed](LICENSE). Adapted components and model weights retain their upstream licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md) and [source provenance](PROVENANCE.md).
