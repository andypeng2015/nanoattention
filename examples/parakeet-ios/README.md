# Parakeet on iPhone

This small SwiftUI app transcribes a bundled WAV file using the repository’s Zig engine. It loads the Q8_0 checkpoint, runs the FastConformer encoder in Metal, and decodes the transcript on the CPU. The waveform comes from the selected WAV. The app saves the engine output, including stage timings and the Metal device name, in Documents/result.json.

On an Apple Silicon Mac, install Zig 0.17.0, Xcode with the iOS SDK, and XcodeGen. Prepare the [Parakeet checkpoint](../../docs/PARAKEET.md) and choose an English WAV clip under two minutes. From the repository root, run:

```sh
examples/parakeet-ios/prepare.sh /path/to/checkpoint /path/to/clip.wav /tmp/ParakeetDemo
open /tmp/ParakeetDemo/ParakeetDemo.xcodeproj
```

The last argument must be a new directory. The script copies the weights and audio into it and builds separate arm64 libraries for iPhone and Simulator. It applies a Zig 0.17 iOS I/O workaround to a temporary compiler-library copy.

In Xcode, select the ParakeetDemo scheme and choose a simulator or connected iPhone running iOS 18 or later with Metal matrix support. For a physical iPhone, set the signing team and a bundle identifier your team can use. Press Run. Once the waveform appears, the app transcribes the file locally and displays the transcript. Tap the replay button to run it again.
