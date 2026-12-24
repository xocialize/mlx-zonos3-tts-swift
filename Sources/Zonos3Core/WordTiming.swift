// WordTiming.swift — word timings from the LACI alignment probe (AB-A-0288).
// Upstream's LACI (zonos3/tts/laci.py, arXiv 2609.16989) reads the reading position from alignment heads to catch skips
// and stalls. This port uses the same readout (zonos3/tts/probe.py `readout`: the probed heads' softmax over the text
// rows, summed, centroid) as a timing stream. The rules below were fitted against Qwen3-ForcedAligner on the PTQ release
// LM and are mirrored 1:1 by the reference Tools/laci/laci_timing_ref.py (parity: Tests/WordTimingTests):
//   trace   s_i = clamp(median(m_{i-2...i}), s_{i-1}, s_{i-1} + 1), m_i the centroid of generated row i's readout
//   onset   the row where s crosses (word position + lead), interpolated, plus `offsetRows`, at 15 rows/s
//   silence an onset inside a frame below `silenceDBFS` moves to the next voiced frame
//   ties    words sharing one onset are spread by byte position up to the next distinct onset
//   end     the next onset, or earlier the first frame after the onset frame that starts two silent frames
// Heads: (7, 14) and (7, 4), two of upstream's four mect_60k heads, re-picked on the released rate30_20k_r2grpo LM.
import Foundation

/// One word of the request text and when it is spoken, in seconds from the start of the synthesized audio.
public struct WordTiming: Sendable, Codable, Equatable {
    public var text: String
    public var start: Double
    public var duration: Double
    public init(text: String, start: Double, duration: Double) {
        self.text = text; self.start = start; self.duration = duration
    }
}

/// The timing rules and the alignment heads (defaults: measured, see MEASUREMENTS.md "Word timings").
public struct WordTimingConfig: Sendable {
    public var heads: [(layer: Int, head: Int)] = [(7, 14), (7, 4)]
    /// Tokens past a word's first-byte position that the trace must reach (the heads read ahead of the speech).
    public var leadTokens: Double = 0.6
    /// Rows added to the crossing row (the codebook delay, the heads' look-ahead, the decoder's latency), on this port's
    /// timeline: sample 0 = generated frame 0. Fitted as 2.5 rows on upstream's offline output, whose decode keeps the
    /// 3 silence-prefill frames (0.2 s) in front; the streamed timeline drops them, so 2.5 − 3.
    public var offsetRows: Double = -0.5
    public var smoothRows: Int = 3
    public var maxAdvanceTokens: Double = 1.0
    public var silenceDBFS: Double = -50
    public init() {}
}

/// Words of a text with their fractional text-span positions (0 = BOS): a word is a whitespace run with a letter, digit
/// or apostrophe, trimmed to those; its position is the token holding its first byte plus the byte's fraction of that
/// token (SuperBPE tokens can span words).
public struct TimedWords: Sendable {
    public struct Word: Sendable { public let text: String; public let firstByte: Int; public let position: Double }
    public let words: [Word]
    public let textBytes: Int

    /// `tokenBytes`: the UTF-8 byte range of every text-span position (BOS and EOS empty), in order.
    public init(text: String, tokenBytes: [Range<Int>]) {
        var out: [Word] = []
        let utf8 = Array(text.utf8)
        textBytes = utf8.count
        var i = text.startIndex
        while i < text.endIndex {
            while i < text.endIndex && Self.isBreak(text[i]) { i = text.index(after: i) }
            guard i < text.endIndex else { break }
            var j = i
            while j < text.endIndex && !Self.isBreak(text[j]) { j = text.index(after: j) }
            let piece = text[i..<j]
            let keep: (Character) -> Bool = { $0.isLetter || $0.isNumber || $0 == "'" }
            if let a = piece.firstIndex(where: keep), let z = piece.lastIndex(where: keep) {
                let b = text.utf8.distance(from: text.utf8.startIndex, to: a.samePosition(in: text.utf8) ?? text.utf8.startIndex)
                var position = Double(tokenBytes.count - 1)
                for (t, r) in tokenBytes.enumerated() where !r.isEmpty && r.contains(b) {
                    position = Double(t) + Double(b - r.lowerBound) / Double(r.count); break
                }
                var spoken = String.UnicodeScalarView()  // a pronunciation group is timed as one word, its IPA without the markers
                spoken.append(contentsOf: text[a...z].unicodeScalars.filter { !TextMarkers.isMarker($0) })
                out.append(Word(text: String(spoken), firstByte: b, position: position))
            }
            i = j
        }
        words = out
    }

    /// Whitespace, or a pause / start marker (U+E002 and up; the pronunciation group markers stay inside their word).
    private static func isBreak(_ c: Character) -> Bool {
        c.isWhitespace || c.unicodeScalars.first.map { $0 != TextMarkers.phonemeOpen && $0 != TextMarkers.phonemeClose && TextMarkers.isMarker($0) } == true
    }
}

/// Streaming word timings for one request: feed one probe readout per generated row (`observe`) and the output PCM as
/// it is emitted (`addPCM`); `drain()` returns the words whose timing no later input can change, `drain(final: true)`
/// the rest. The streamed words equal the whole-request result.
public final class WordTimingTracker {
    public let config: WordTimingConfig
    let words: TimedWords
    let framesPerSecond: Double
    let samplesPerFrame: Int
    private var trace: [Double] = []
    private var centroids: [Double] = []
    private var frameDB: [Double] = []
    private var pending: [Float] = []
    private var emitted = 0

    public init(words: TimedWords, config: WordTimingConfig = WordTimingConfig(), sampleRate: Int = 44100, framesPerSecond: Double = 15) {
        self.words = words; self.config = config; self.framesPerSecond = framesPerSecond
        samplesPerFrame = Int((Double(sampleRate) / framesPerSecond).rounded())
    }

    /// One generated row's readout: the probed heads' summed distribution over the text span.
    public func observe(readout: [Float]) {
        var num = 0.0, den = 0.0
        for (t, p) in readout.enumerated() { num += Double(p) * Double(t); den += Double(p) }
        observe(centroid: num / max(den, 1e-30))
    }

    func observe(centroid m: Double) {
        centroids.append(m)
        let window = centroids.suffix(config.smoothRows).sorted()
        let v = window.count % 2 == 1 ? window[window.count / 2] : (window[window.count / 2 - 1] + window[window.count / 2]) / 2
        if let cur = trace.last { trace.append(min(max(cur, v), cur + config.maxAdvanceTokens)) } else { trace.append(v) }
    }

    /// Output samples, in order, from the first sample of the response.
    public func addPCM(_ samples: [Float]) {
        pending += samples
        var at = 0
        while pending.count - at >= samplesPerFrame {
            var s = 0.0
            for k in at..<(at + samplesPerFrame) { s += Double(pending[k]) * Double(pending[k]) }
            addFrameLevel(10 * log10(s / Double(samplesPerFrame) + 1e-12))
            at += samplesPerFrame
        }
        if at > 0 { pending.removeFirst(at) }
    }

    func addFrameLevel(_ db: Double) { frameDB.append(db) }

    /// Words that became final since the last drain; with `final`, every remaining word.
    public func drain(final: Bool = false) -> [WordTiming] {
        let all = compute(final: final)
        guard all.count > emitted else { return [] }
        let out = Array(all[emitted...])
        emitted = all.count
        return out
    }

    private func voiced(_ f: Int) -> Bool { frameDB[f] > config.silenceDBFS }

    /// The final words: a prefix of the text (every word when `final`).
    func compute(final: Bool) -> [WordTiming] {
        let ws = words.words, fps = framesPerSecond, s = trace
        let nF = frameDB.count
        let endSpeech: Double? = final ? (frameDB.indices.last(where: voiced).map { Double($0 + 1) / fps } ?? Double(nF) / fps) : nil
        // onsets: a prefix of resolved words; nil = never reached (only meaningful when final)
        var starts: [Double?] = []
        for w in ws {
            let thr = w.position + config.leadTokens
            guard let i = s.firstIndex(where: { $0 >= thr }) else {
                if final { starts.append(nil); continue } else { break }
            }
            var x = Double(i)
            if i > 0 && s[i] > s[i - 1] { x = Double(i - 1) + (thr - s[i - 1]) / (s[i] - s[i - 1]) }
            var t = (x + config.offsetRows) / fps
            let f = Int(t * fps)
            if f >= nF && !final { break }  // its frame is not decoded yet
            if f >= 0 && f < nF && !voiced(f) {
                var j = f
                while j < nF && !voiced(j) { j += 1 }
                if j == nF && !final { break }  // still inside a silence
                t = Double(j) / fps
            }
            starts.append(t)
        }
        if final, let firstMissing = starts.firstIndex(where: { $0 == nil }) {
            // never-reached words: by byte position between the last onset and the end of speech
            let k0 = firstMissing - 1
            let t0 = k0 >= 0 ? starts[k0]! : 0, base = k0 >= 0 ? ws[k0].firstByte : 0
            for k in firstMissing..<ws.count {
                starts[k] = t0 + (endSpeech! - t0) * Double(ws[k].firstByte - base) / Double(max(1, words.textBytes - base))
            }
        }
        var st = starts.map { $0! }
        for k in st.indices.dropFirst() { st[k] = max(st[k], st[k - 1]) }
        // ties: spread a run of equal onsets up to the next distinct one; an open run at the end waits (unless final)
        let bpos = ws.map(\.firstByte) + [words.textBytes]
        var resolved = st.count
        var k = 0
        while k < st.count {
            var k1 = k + 1
            while k1 < st.count && st[k1] - st[k] < 1e-9 { k1 += 1 }
            if k1 - k > 1 || k1 == st.count {
                let t2: Double
                if k1 < st.count { t2 = st[k1] } else if let endSpeech, st.count == ws.count { t2 = endSpeech } else { resolved = k; break }
                if k1 - k > 1 && t2 > st[k] {
                    let t0 = st[k]
                    for j in (k + 1)..<k1 { st[j] = t0 + (t2 - t0) * Double(bpos[j] - bpos[k]) / Double(max(1, bpos[k1] - bpos[k])) }
                }
            }
            k = k1
        }
        st = Array(st.prefix(resolved))
        // ends: need the next onset (or the end of speech) and the frames up to it
        var out: [WordTiming] = []
        for k in st.indices {
            let next: Double
            if k + 1 < st.count { next = st[k + 1] } else if let endSpeech, st.count == ws.count { next = endSpeech } else { break }
            let f = Int(st[k] * fps), last = Int(next * fps)
            if !final && last + 1 >= nF { break }
            var e = next
            if f + 1 <= min(last, nF - 1) {
                for j in (f + 1)...min(last, nF - 1) where !voiced(j) && (j + 1 >= nF || !voiced(j + 1)) { e = Double(j) / fps; break }
            }
            out.append(WordTiming(text: ws[k].text, start: st[k], duration: max(e, st[k]) - st[k]))
        }
        return out
    }
}
