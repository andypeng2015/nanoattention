import AVFoundation
import SwiftUI

@_silgen_name("parakeet_demo")
func transcribe(
  _ dir: UnsafePointer<CChar>, _ wav: UnsafePointer<CChar>, _ out: UnsafeMutablePointer<CChar>,
  _ cap: Int
) -> Int32

struct ResultData: Decodable {
  let text: String
  let audio_s: Double
  let gpu: String
  let mel_s: Double, encode_s: Double, decode_s: Double
}

@main
struct DemoApp: App {
  var body: some Scene { WindowGroup { DemoView() } }
}

#if targetEnvironment(simulator)
  private let platformLabel = "iOS Simulator  /  Metal"
#else
  private let platformLabel = "iPhone  /  Metal"
#endif

private let mint = Color(red: 0.57, green: 0.94, blue: 0.78)
private let secondary = Color(red: 0.65, green: 0.71, blue: 0.68)
private let ink = Color(red: 0.045, green: 0.065, blue: 0.06)
struct DemoView: View {
  @State private var result: ResultData?
  @State private var status = "Ready"
  @State private var busy = false
  @State private var bars: [CGFloat] = []
  @State private var duration: Double = 0

  private var clip: URL? {
    Bundle.main.urls(forResourcesWithExtension: "wav", subdirectory: nil)?.first
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack(spacing: 8) {
        Image(systemName: "waveform").foregroundStyle(mint)
        Text("nanoattention").font(.headline)
      }.padding(.top, 10)
      Spacer().frame(height: 34)
      Text("Parakeet").font(.system(size: 56, weight: .medium)).tracking(-2.5)
      Text("English speech recognition").font(.title3).foregroundStyle(secondary)
      Spacer().frame(height: 29)
      VStack(alignment: .leading, spacing: 16) {
        HStack {
          Text(clip?.lastPathComponent ?? "WAV file").font(.system(.headline, design: .monospaced))
          Spacer()
          Text(duration.formatted(.number.precision(.fractionLength(1))) + " s").font(
            .system(.subheadline, design: .monospaced)
          ).foregroundStyle(secondary)
        }
        Canvas { context, size in
          guard bars.count > 0 else { return }
          let w = size.width / CGFloat(bars.count)
          for (i, level) in bars.enumerated() {
            let h = max(2, level * size.height)
            let rect = CGRect(
              x: CGFloat(i) * w, y: (size.height - h) / 2, width: max(1, w - 1.3), height: h)
            context.fill(Path(roundedRect: rect, cornerRadius: 1.1), with: .color(mint))
          }
        }.frame(height: 53)
      }
      .padding(20).background(.white.opacity(0.055), in: RoundedRectangle(cornerRadius: 20))
      Spacer().frame(height: 30)
      Text("Transcript").font(.system(.subheadline, design: .monospaced).weight(.medium))
        .foregroundStyle(mint)
      Text(result?.text ?? (busy ? "Transcribing…" : "Ready to transcribe."))
        .font(.system(size: 27, weight: .regular)).lineSpacing(3).padding(.top, 11)
        .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 15)
      Divider().overlay(secondary.opacity(0.5))
      HStack {
        Image(systemName: busy ? "waveform" : (result == nil ? "circle" : "checkmark.circle.fill"))
          .foregroundStyle(mint)
        Text(status).font(.subheadline)
        Spacer()
        Button {
          run()
        } label: {
          Image(systemName: "arrow.clockwise").padding(8)
        }
        .disabled(busy).accessibilityLabel("Transcribe again").tint(mint)
      }.padding(.top, 8)
      Text(platformLabel).foregroundStyle(secondary).font(.system(.caption, design: .monospaced))
        .padding(.bottom, 5)
    }
    .padding(.horizontal, 25)
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    .foregroundStyle(.white).background(ink.ignoresSafeArea()).preferredColorScheme(.dark)
    .task {
      guard let wav = clip else {
        status = "WAV file missing"
        return
      }
      if let f = try? AVAudioFile(forReading: wav),
        let pcm = AVAudioPCMBuffer(
          pcmFormat: f.processingFormat, frameCapacity: AVAudioFrameCount(f.length))
      {
        duration = Double(f.length) / f.processingFormat.sampleRate
        try? f.read(into: pcm)
        if let samples = pcm.floatChannelData?[0], pcm.frameLength > 0 {
          let n = Int(pcm.frameLength)
          let vals = (0..<94).map { i -> CGFloat in
            let l = i * n / 94
            let r = (i + 1) * n / 94
            var peak: Float = 0
            for j in l..<r { peak = max(peak, abs(samples[j])) }
            return CGFloat(sqrt(peak))
          }
          let maxamp = max(vals.max() ?? 1, 0.001)
          bars = vals.map { $0 / maxamp }
        }
      }
      // Let the input and waveform appear before the actual transcription starts.
      try? await Task.sleep(for: .milliseconds(1800))
      run()
    }
  }
  private func run() {
    guard !busy else { return }
    busy = true
    result = nil
    status = "Running locally"
    guard let wave = clip?.path else {
      status = "WAV file missing"
      busy = false
      return
    }
    let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    let dir = Bundle.main.resourceURL!.appendingPathComponent("checkpoint").path
    Task.detached(priority: .userInitiated) {
      var output = [CChar](repeating: 0, count: 32768)
      let rc = transcribe(dir, wave, &output, output.count)
      let raw = String(cString: output)
      let data = Data(raw.utf8)
      try? data.write(to: docs.appendingPathComponent("result.json"), options: .atomic)
      let parsed = rc == 0 ? try? JSONDecoder().decode(ResultData.self, from: data) : nil
      await MainActor.run {
        result = parsed
        status = parsed != nil ? "Transcription complete" : raw
        busy = false
      }
    }
  }
}
