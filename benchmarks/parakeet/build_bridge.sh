#!/bin/sh
# Run on Apple Silicon with Zig 0.17.0 and the macOS SDK.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
sdk=$(xcrun --sdk macosx --show-sdk-path)
out=${1:-/tmp/libparakeet-bench.dylib}
zig build-lib -dynamic -OReleaseFast -lc \
  "$repo/src/metal.m" -framework Foundation -framework Accelerate -framework Metal \
  -F "$sdk/System/Library/Frameworks" -L "$sdk/usr/lib" \
  --dep asr -Mroot="$repo/benchmarks/parakeet/bridge.zig" \
  --dep weights -Masr="$repo/src/parakeet/asr.zig" \
  -Mweights="$repo/src/weights.zig" "-femit-bin=$out"
