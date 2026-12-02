# Parakeet on Apple silicon

Parakeet transcribed the 11-second JFK clip in **36.17 ms** on an M3 Ultra. Matched MLX took **81.49 ms**, giving native a **2.25× speedup** on this clip. [Watch the 7-second Parakeet promo](parakeet-speed.mp4).

## Mac Studio results

Each time is the median of 24 warm runs on a 60-core-GPU M3 Ultra. The timer starts with loaded PCM and ends with text, including GPU completion. The optimized native and MLX engines use the same Q8_0 weights, FP32 activations and audio frontend. MLX uses parakeet-mlx with a text-only greedy decoder. All three engines produced identical token IDs on every trial.

| Exact input | Previous native | Optimized native | Matched MLX | Speedup vs. MLX |
| --- | ---: | ---: | ---: | ---: |
| [JFK, 11.00 s](jfk.wav) | 52.59 ms | 36.17 ms | 81.49 ms | 2.25× |
| [FLEURS, 10.56 s](fleurs-en.wav) | 52.11 ms | 36.88 ms | 83.61 ms | 2.27× |
| [Dots, 35.33 s](https://github.com/handy-computer/transcribe.cpp/blob/762cd9f9df42975a91a2690012fa12c3f34d2528/samples/dots.wav) | 129.54 ms | 105.93 ms | 313.46 ms | 2.96× |

On JFK, the optimized native encoder took 28.50 ms and decoding took 5.23 ms. The corresponding MLX stages took 34.20 ms and 44.81 ms. [Raw timings and tokens](../../../benchmarks/parakeet/native-speedrun.json) · [Methodology and reproduction commands](../../../benchmarks/parakeet/README.md)

## iOS capture

The optimized app matched all 79 Mac token IDs across JFK and FLEURS on the iPhone 18 Pro Max simulator running iOS 27.2. A signed arm64 app also built for iPhone. Physical-device inference remains unverified. [Optimized simulator results](../../../benchmarks/parakeet/optimized-ios-simulator.json) · [Build the iOS example](../../../examples/parakeet-ios/README.md)

## Media credits

- The Blender opener uses Apple's [MacBook Air AR model](https://www.apple.com/105/media/us/macbook-air/2025/0833fe28-c438-4dc4-8edc-e39ef30df5f9/ar/macbook-air-13in-midnight.usdz). The soundtrack is an original synthesized instrumental.
- JFK’s 1961 inaugural address, excerpt distributed as the [whisper.cpp JFK sample](https://github.com/ggml-org/whisper.cpp/blob/197887742188b0ca0368e350b6815e57a80e1375/samples/jfk.wav).
- Google FLEURS, US English test utterance 1904, provided here as the original [transcribe.cpp WAV fixture](https://github.com/handy-computer/transcribe.cpp/blob/762cd9f9df42975a91a2690012fa12c3f34d2528/samples/fleurs-en.wav). [Google FLEURS](https://huggingface.co/datasets/google/fleurs) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
