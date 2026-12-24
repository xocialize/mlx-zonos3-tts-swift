# mlx-zonos3-tts-swift

Zyphra's [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) — real-time multilingual text-to-speech at 44.1 kHz —
on Swift-MLX. About 9–10× real time and tens of milliseconds to first audio on an M5 Max; 1.6 GB resident, 2.8 GB
peak through MLXEngine.

Status: the core (`Zonos3Core`) is parity-gated against Zyphra's own MLX implementation, and `MLXZonos3TTS` serves it on
MLXEngine's `tts` capability (27 named voices, cloning from a clip, streaming). Weights: [`mlx-community/ZONOS3-Mini-swift-ptq`](https://huggingface.co/mlx-community/ZONOS3-Mini-swift-ptq), which the
engine downloads itself.

```swift
// .package(url: "https://github.com/xocialize/mlx-zonos3-tts-swift", from: "0.3.0")
let tts = try Zonos3TTS(directory: checkpointURL)
let voice = try tts.embedSpeaker(pcm44100: referenceSamples)       // 192-d, or pass nil for no voice
let result = try tts.synthesize(text: "Hello from ZONOS3 Mini.", speakerEmbedding: voice) { chunk in
    play(chunk); return true                                        // 44.1 kHz mono, as it becomes final
}
```

**Word timings (0.2.0).** `options.wordTimings = WordTimingConfig()` reads ZONOS3's LACI alignment heads during the
same decode and returns `result.wordTimings` (`[WordTiming(text, start, duration)]`, seconds from the first sample), and
streams them through `onWords:` as each word becomes final (about one word behind the audio). Against
Qwen3-ForcedAligner on cloned takes: onsets off by 32 ms median / 81 ms p90, ends 33 / 93 ms. No measured speed cost.
Through MLXEngine (contract 1.65.0): `TTSRequest(text:…, timingDetail: .words)` fills `TTSResponse.timings` and each
`TTSStreamChunk.timings`.

**Text (0.3.0).** With a language, the engine package reads numbers, dates and symbols out
(Zyphra's `zyphra-textnorm`, 43 languages) and steadies texts of one or two words, which otherwise run on into invented
words; such a text arrives as one chunk. Markers in the text:

```swift
TTSRequest(text: "It costs $12.50." + TextMarkers.pause(seconds: 1) + " Ask \(TextMarkers.pronounce(ipa: "ʃəvɔn")).",
           metaData: ["language": .string("en")])                   // also: textNormalization, shortText, startImmediately
```

A pause marker is a strength, not a duration: the longest one left about 0.5 s (MEASUREMENTS.md).

What is and is not ported, the gates and the numbers: [PORTING-SPEC.md](PORTING-SPEC.md),
[MEASUREMENTS.md](MEASUREMENTS.md). Voice cloning scores below the fleet's Character engines (cosine 0.79–0.80 against
VoxCPM2's 0.875 on the same voice); this is a fast multilingual speaker. Without a language, text is spoken as written.

Licences: [NOTICE.md](NOTICE.md). Weights Apache-2.0 (Zyphra); this code MIT.

Through MLXEngine:

```swift
let id = try await engine.register(Zonos3Package.registration, configuration: Zonos3Configuration())
let response = try await engine.run(TTSRequest(text: "Hello.", voice: VoiceSelector(.named("jett"))), package: id)
```
