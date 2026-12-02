#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: $0 CHECKPOINT_DIR CLIP.wav NEW_PROJECT_DIR" >&2
    exit 2
fi
demo="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$demo/../.." && pwd)"
checkpoint="$1"
clip="$2"
dest="$3"
for f in "$checkpoint/config.json" "$checkpoint/model.safetensors" "$clip"; do
    [[ -f "$f" ]] || { echo "Missing file: $f" >&2; exit 1; }
done
[[ "$clip" == *.wav ]] || { echo "Expected a .wav input." >&2; exit 1; }
[[ "$(zig version)" == 0.17.0 ]] || { echo "Use Zig 0.17.0 for this example." >&2; exit 1; }
command -v xcodegen >/dev/null
mkdir "$dest"
dest="$(cd "$dest" && pwd)"
mkdir -p "$dest/audio" "$dest/checkpoint"
cp "$demo/Demo.swift" "$demo/project.yml" "$dest/"
cp "$clip" "$dest/audio/"
for f in config.json model.safetensors; do
    cp -c "$checkpoint/$f" "$dest/checkpoint/$f" || cp "$checkpoint/$f" "$dest/checkpoint/$f"
done

# Zig 0.17 instantiates the desktop process-replacement operation on iOS.
# Use the unsupported-operation entry in a private copy of its I/O table.
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
zig_lib="$(zig env | sed -n 's/^ *\.lib_dir = "\(.*\)",$/\1/p')"
cp -cR "$zig_lib" "$scratch/zig-lib" || cp -R "$zig_lib/." "$scratch/zig-lib/"
threaded="$scratch/zig-lib/std/Io/Threaded.zig"
grep -qF '.processReplace = processReplace,' "$threaded"
sed -i '' 's/\.processReplace = processReplace,/.processReplace = if (native_os == .ios) Io.failing.vtable.processReplace else processReplace,/' "$threaded"

for platform in iphoneos iphonesimulator; do
    sdk="$(xcrun --sdk "$platform" --show-sdk-path)"
    suffix=""
    [[ "$platform" != iphonesimulator ]] || suffix="-simulator"
    out="$dest/lib/$platform"
    mkdir -p "$out"
    zig build-obj --zig-lib-dir "$scratch/zig-lib" -lc -O ReleaseFast \
        -target "aarch64-ios.18.0$suffix" --dep asr --dep ios_io \
        -Mroot="$demo/bridge.zig" --dep weights -Masr="$root/src/parakeet/asr.zig" \
        -Mios_io="$root/src/mega/io.zig" -Mweights="$root/src/weights.zig" \
        "-femit-bin=$scratch/asr.o" -framework Accelerate -framework Metal -F "$sdk/System/Library/Frameworks" -L "$sdk/usr/lib"
    xcrun --sdk "$platform" clang -target "arm64-apple-ios18.0$suffix" -isysroot "$sdk" \
        -fno-objc-arc -O2 -c "$root/src/metal.m" -o "$scratch/metal.o"
    xcrun libtool -static -o "$out/libParakeet.a" "$scratch/asr.o" "$scratch/metal.o"
done
(cd "$dest" && xcodegen generate)
echo "Open $dest/ParakeetDemo.xcodeproj"
