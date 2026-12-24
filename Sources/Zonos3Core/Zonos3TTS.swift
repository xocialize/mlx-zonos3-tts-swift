// Zonos3TTS.swift — the pipeline: prompt rows, generation, incremental decode.
// Prompt layout and decode rules are ports of zonos3/tts/plan.py + prompt.py (speaker row, condition rows, text rows,
// codec-matched silence prefill) and zonos3/tts/stream.py (`PrefixDecoder`, `undelay_window`) @ 4c66cea, with the extra
// text rows and short texts @ afa8e4b (Zyphra, MIT).
// First cut: the 192-d embedding voice (or none). Not ported: raw-reference prefix, speaker CFG, LACI rollback / retry,
// steering, accents, editing. The text is tokenized as given: normalization is the caller's (Zonos3TextNorm). LACI's
// alignment readout is ported for word timings (WordTiming.swift) and short texts (ShortText.swift).
import Foundation
import MLX

/// Raw values of the three acoustic condition rows; nil = the table's "unknown" row.
public struct Conditions: Sendable {
    public var loudnessLUFS: Double?
    public var fmaxHz: Double?
    public var speakingRate: Double?  // UTF-8 bytes per second
    public init(loudnessLUFS: Double? = nil, fmaxHz: Double? = nil, speakingRate: Double? = nil) {
        self.loudnessLUFS = loudnessLUFS; self.fmaxHz = fmaxHz; self.speakingRate = speakingRate
    }
}

public struct SynthesisOptions: Sendable {
    public var sampling = Sampling()
    public var conditions = Conditions()
    public var seed: UInt64 = 0
    public var maxFrames = 2000
    /// nil: 3, or none for a text that opens with the start marker (which asks for speech from the first frame).
    public var silencePrefillFrames: Int? = nil
    /// The text's language (any name `TextTables.language` knows). Short-text handling needs it; nil leaves it off.
    public var language: String? = nil
    /// A text of one or two words is generated before a filler sentence and cut from it. Its audio arrives in one piece,
    /// once the cut is known.
    public var shortText = true
    public var headroomDB: Double? = nil
    /// Early partial-frame decode of the first chunk: a frame is decoded once its first `streamCodebooks` codebooks
    /// arrived (n_codebooks = complete frames only).
    public var streamCodebooks = 1
    public var chunkFrames = 15
    public var firstChunkFrames = 1
    /// Word timings from the alignment probe (nil: off; the probe adds two heads' text softmax per row).
    public var wordTimings: WordTimingConfig? = nil
    public init() {}
}

public struct SynthesisResult: Sendable {
    public let pcm: [Float]
    public let sampleRate: Int
    public let generatedRows: Int
    public let eosFrame: Int?
    public let hitFrameLimit: Bool
    public let firstAudioSeconds: Double
    public let totalSeconds: Double
    /// Every word of the text with its start and duration in seconds from the first sample (nil: timings were off).
    public var wordTimings: [WordTiming]? = nil
    /// How a short text ended (nil: an ordinary take).
    public var shortText: ShortTextOutcome? = nil
}

public struct ShortTextOutcome: Sendable, Equatable {
    /// Frames kept; `clean`: cut at a silence rather than where the reading reached the filler.
    public let frames: Int, clean: Bool, attempts: Int
}

/// One request's incremental decode (zonos3/tts/stream.py `StreamDecoder` in prefix mode + `PrefixDecoder`): the stream
/// decodes [silence-prefill frames | generated frames] from frame 0 and drops the prefill samples.
final class PrefixStream {
    let stream: CodecStream
    let nCodebooks, pad, eoa, hop, prefill, chunk, firstChunk, codebooks: Int
    var buffer: [[Int32]]
    var emitted: Int
    var produced = 0
    var skip: Int
    var eos: Int? = nil

    init(stream: CodecStream, nCodebooks: Int, audioPadID: Int, hop: Int, prefillRows: [[Int32]], chunk: Int, firstChunk: Int, codebooks: Int) {
        self.stream = stream; self.nCodebooks = nCodebooks; pad = audioPadID; eoa = audioPadID - 1; self.hop = hop
        buffer = prefillRows; prefill = prefillRows.count; emitted = prefill
        self.chunk = chunk; self.firstChunk = firstChunk; self.codebooks = codebooks
        skip = prefill * hop
    }

    private var target: Int {
        let t = buffer.count - (nCodebooks - 1)
        return eos.map { min(t, $0) } ?? t
    }
    private var need: Int { min(chunk, firstChunk + emitted - prefill) }

    /// Frames decodable now: the complete ones, or with early decode (first chunk only) every frame whose first
    /// `codebooks` codebooks arrived, before any frame whose semantic code is not a code.
    private func ready(_ complete: Int) -> Int {
        if codebooks >= nCodebooks || emitted > prefill { return complete }
        var r = buffer.count - (codebooks - 1)
        if let eos { r = min(r, eos) }
        while r > max(complete, emitted) && Int(buffer[r - 1][0]) >= pad - 1 { r -= 1 }
        return r
    }

    /// Undelayed frames [start, end) of the delayed rows (row r holds codebook j of frame r - j).
    private func undelay(_ start: Int, _ end: Int) -> [[Int32]] {
        let rawEnd = min(end + nCodebooks - 1, buffer.count)
        return (start..<end).map { f in
            (0..<nCodebooks).map { j in f + j < rawEnd ? buffer[f + j][j] : Int32(pad) }
        }
    }

    private func decode(to end: Int) throws -> [Float] {
        let start = stream.frames == 0 ? 0 : emitted  // the first call decodes the prefill rows too
        var codes = undelay(start, end)
        if codebooks < nCodebooks {
            for i in codes.indices { for j in 1..<nCodebooks where Int(codes[i][j]) == pad { codes[i][j] = -1 } }
        }
        emitted = end
        return out(try stream.decode(codes))
    }

    private func out(_ raw: [Float]) -> [Float] {
        produced += raw.count
        let drop = min(raw.count, skip)
        skip -= drop
        return drop == 0 ? raw : Array(raw[drop...])
    }

    /// One generated row (`eosFrame`: the aligned EOS frame in generated rows) -> the PCM it completes (maybe none).
    func push(_ row: [Int32], eosFrame: Int?) throws -> [Float] {
        let codes = Array(row[0..<nCodebooks])
        buffer.append(codes)
        var candidates: [Int] = []
        if let eosFrame { candidates.append(max(0, eosFrame) + prefill) }
        if let top = (0..<nCodebooks).filter({ Int(codes[$0]) == eoa }).max() { candidates.append(max(0, buffer.count - 1 - top)) }
        if let observed = candidates.min() { eos = eos.map { min($0, observed) } ?? observed }
        let decodable = ready(target)
        if decodable - emitted < need { return [] }
        return try decode(to: decodable)
    }

    /// End of stream: frames up to the target, then the stream's flush (no samples past the target's end).
    func finish() throws -> [Float] {
        let t = target
        var parts: [Float] = t > emitted ? try decode(to: t) : []
        let tail = stream.flush()
        let cap = max(0, max(t, emitted) * hop - produced)
        parts += out(Array(tail.prefix(cap)))
        return parts
    }
}

public final class Zonos3TTS {
    public let lm: Zonos3LM
    public let decoder: CodecDecoder
    public let tokenizer: SuperBPETokenizer
    public private(set) var speakerEncoder: SpeakerEncoder?
    let checkpoint: CheckpointConfig
    public var sampleRate: Int { decoder.sampleRate }
    /// The extra text rows, languages and short-text tables; nil in a checkpoint converted before them.
    public var text: TextTables? { checkpoint.text }

    /// `directory`: a converted checkpoint (Tools/convert_gguf.py). `fullDecoder`: the `full_mr` head instead of
    /// `keep2_plain`. The speaker encoder loads on first use.
    public init(directory: URL, fullDecoder: Bool = false) throws {
        checkpoint = try CheckpointConfig(directory: directory)
        lm = try Zonos3LM(config: checkpoint)
        decoder = try CodecDecoder(config: checkpoint, file: fullDecoder ? "codec-full/model.safetensors" : "codec/model.safetensors")
        let sha = (try checkpoint.meta("lm/model.safetensors"))["tokenizer_sha256"] as? String
        tokenizer = try SuperBPETokenizer(url: directory.appendingPathComponent("tokenizer.json"), sha256: sha)
        guard lm.config.textVocab == 8192 + 4 else { throw Zonos3Error.invalid("SuperBPE ID convention mismatch") }
    }

    /// The 192-d speaker embedding of mono 44.1 kHz audio (at most its first 60 s are read).
    public func embedSpeaker(pcm44100: [Float]) throws -> [Float] {
        if speakerEncoder == nil { speakerEncoder = try SpeakerEncoder(config: checkpoint) }
        return try speakerEncoder!.embed(pcm44100: pcm44100)
    }

    /// Bucket id of a raw condition value: bucket i = [edge_{i-1}, edge_i) (bisect_right); nil = the unknown row.
    func bucket(_ value: Double?, _ name: String, _ table: Int) -> Int {
        guard let value, let edges = lm.config.conditionEdges[name] else { return lm.config.conditionBucketCounts[table] }
        return edges.filter { $0 <= value }.count
    }

    /// Prompt rows: [speaker row] [condition rows] [text rows] [silence prefill rows].
    public func prompt(text: String, speakerEmbedding: [Float]?, conditions: Conditions = Conditions(), silencePrefillFrames: Int? = nil) throws -> (PromptRows, [[Int32]]) {
        let c = lm.config, nCB = c.nCodebooks
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { throw Zonos3Error.invalid("text is empty") }
        let slot = [Int32](repeating: Int32(c.audioPadID), count: nCB) + [Int32(c.textVocab)]
        var rows: [[Int32]] = []
        var speakerRows: [Int: MLXArray] = [:]
        if let e = speakerEmbedding {
            guard e.count == c.speakerEmbeddingDim else { throw Zonos3Error.invalid("speaker embedding must have \(c.speakerEmbeddingDim) values") }
            speakerRows[0] = MLXArray(e)
            rows.append(slot)
        }
        var conditionRows: [Int: Int] = [:]
        let values = [conditions.loudnessLUFS, conditions.fmaxHz, conditions.speakingRate]
        for (i, name) in c.conditionNames.enumerated() {
            conditionRows[rows.count] = bucket(i < values.count ? values[i] : nil, name, i)
            rows.append(slot)
        }
        let textStart = rows.count
        let textIDs = try tokenizer.textIDs(text, tables: self.text)
        let silence = silencePrefillFrames ?? (TextMarkers.hasStart(text) ? 0 : 3)
        for id in textIDs { rows.append([Int32](repeating: Int32(c.audioPadID), count: nCB) + [Int32(id)]) }
        // codec-matched silence prefill: `frames` copies of the silence frame, sheared, without the flushed tail
        var prefill: [[Int32]] = []
        for r in 0..<max(0, silence) {
            var row = slot
            for j in 0...min(r, nCB - 1) { row[j] = Int32(c.silenceFrame[j]) }
            prefill.append(row); rows.append(row)
        }
        let ids = MLXArray(rows.flatMap { $0 }, [rows.count, nCB + 1])
        return (PromptRows(ids: ids, speakerRows: speakerRows, conditionRows: conditionRows, prefillFrames: prefill.count,
                           textStart: textStart, textLength: textIDs.count), prefill)
    }

    /// The words of `text` with their positions in the prompt's text span (BOS, the tokens, EOS).
    public func timedWords(_ text: String) throws -> TimedWords {
        let tokens = try tokenizer.spanTokens(text, tables: self.text)
        let bytes = text.utf8.count
        return TimedWords(text: text, tokenBytes: [0..<0] + tokens.map(\.bytes) + [bytes..<bytes])
    }

    /// Synthesize `text`. `onChunk` receives each PCM chunk as it becomes final (44.1 kHz mono, output gain and soft
    /// limiter applied); returning false stops the generation. With `options.wordTimings`, `onWords` receives after each
    /// chunk the words whose timing became final (seconds from the first sample; a word can finalize after its audio went
    /// out), and the result carries all of them.
    /// `onRow` runs once per generated row (15 rows = 1 s of audio) with the row count; what it throws stops the
    /// generation and propagates unchanged (the host's progress and cancellation seam).
    public func synthesize(text: String, speakerEmbedding: [Float]?, options: SynthesisOptions = SynthesisOptions(),
                           onRow: ((Int) throws -> Void)? = nil, onChunk: (([Float]) -> Bool)? = nil,
                           onWords: (([WordTiming]) -> Void)? = nil) throws -> SynthesisResult {
        let c = lm.config
        let t0 = Date()
        var short: ShortTextPrompt? = nil
        var shortHeads: [(layer: Int, head: Int)] = []
        if options.shortText, let name = options.language, let tables = self.text, let language = tables.language(name), let heads = tables.alignmentHeads[language.code] {
            short = try shortTextPrompt(text, language: language.code, tokenizer: tokenizer, tables: tables)
            shortHeads = heads.map { ($0[0], $0[1]) }
        }
        let (prompt, prefill) = try self.prompt(text: short?.text ?? text, speakerEmbedding: speakerEmbedding, conditions: options.conditions, silencePrefillFrames: options.silencePrefillFrames)
        let tracker = try options.wordTimings.map {
            WordTimingTracker(words: try timedWords(text), config: $0, sampleRate: decoder.sampleRate, framesPerSecond: Double(decoder.sampleRate) / Double(decoder.hop))
        }
        let probe = (short == nil ? options.wordTimings?.heads : shortHeads).map { AlignProbe(heads: $0, textStart: prompt.textStart, textLength: prompt.textLength) }
        let codebooks = decoder.earlyDecode ? min(max(options.streamCodebooks, 1), c.nCodebooks) : c.nCodebooks
        let ps = PrefixStream(stream: try decoder.stream(), nCodebooks: c.nCodebooks, audioPadID: c.audioPadID, hop: decoder.hop,
                              prefillRows: prefill.map { Array($0[0..<c.nCodebooks]) }, chunk: options.chunkFrames, firstChunk: options.firstChunkFrames, codebooks: codebooks)
        let gain = decoder.outputGain(headroomDB: options.headroomDB)
        var pcm: [Float] = []
        var first: Double? = nil
        var eos: Int? = nil
        var finished = false, stopped = false
        var pcmHeld: [Float] = []
        var words: [WordTiming] = []
        func emit(_ raw: [Float], last: Bool = false) {
            guard !raw.isEmpty || last else { return }
            let out = outputPCM(raw, gain: gain)
            if !out.isEmpty {
                if first == nil { first = Date().timeIntervalSince(t0) }
                pcm += out
            }
            if let tracker {
                tracker.addPCM(out)
                let fresh = tracker.drain(final: last)
                words += fresh
                if !fresh.isEmpty { onWords?(fresh) }
            }
            if !out.isEmpty, let onChunk, !onChunk(out) { stopped = true }
        }
        var generatedRows = 0
        if let short {
            let take = try shortTake(short, prompt: prompt, probe: probe!, options: options, onRow: onRow)
            generatedRows = take.generated; eos = take.end; finished = true
            // the take is final: only the kept frames reach the decoder
            for r in take.rows {
                if let readout = r.readout { tracker?.observe(readout: readout) }
                pcmHeld += try ps.push(r.row, eosFrame: take.end)
            }
            pcmHeld += try ps.finish()
            emit(pcmHeld, last: true)
            var result = SynthesisResult(pcm: pcm, sampleRate: decoder.sampleRate, generatedRows: generatedRows, eosFrame: eos,
                                         hitFrameLimit: eos == nil, firstAudioSeconds: first ?? 0, totalSeconds: Date().timeIntervalSince(t0))
            if tracker != nil { result.wordTimings = words }
            result.shortText = take.outcome
            return result
        }
        let gen = try RowGenerator(lm: lm, prompt: prompt, sampling: options.sampling, maxTokens: options.maxFrames, seed: options.seed, probe: probe)
        while !finished && !stopped {
            try Task.checkCancellation()
            let r = try gen.next()
            try onRow?(gen.generated)
            if let readout = r.readout { tracker?.observe(readout: readout) }
            eos = r.eosFrame; finished = r.finished
            emit(try ps.push(r.row, eosFrame: r.eosFrame))
        }
        if !stopped { emit(try ps.finish(), last: true) }
        var result = SynthesisResult(pcm: pcm, sampleRate: decoder.sampleRate, generatedRows: gen.generated, eosFrame: eos,
                                     hitFrameLimit: eos == nil && finished, firstAudioSeconds: first ?? 0, totalSeconds: Date().timeIntervalSince(t0))
        if tracker != nil { result.wordTimings = words }
        return result
    }

    /// A short text's take: regenerated with another seed while it runs into the filler (laci.py: seed + 1000 per retake).
    private func shortTake(_ short: ShortTextPrompt, prompt: PromptRows, probe: AlignProbe, options: SynthesisOptions,
                           onRow: ((Int) throws -> Void)?) throws -> (rows: [GeneratedRow], end: Int?, generated: Int, outcome: ShortTextOutcome?) {
        let tables = self.text!.shortText, c = lm.config
        var total = 0, attempt = 0
        while true {
            let gen = try RowGenerator(lm: lm, prompt: prompt, sampling: options.sampling, maxTokens: options.maxFrames, seed: options.seed &+ UInt64(1000 * attempt), probe: probe)
            var cut = ShortCut(tables: tables, fillerToken: short.fillerToken, nCodebooks: c.nCodebooks, codebookSize: c.codebookSize)
            var rows: [GeneratedRow] = [], eos: Int? = nil
            while cut.decided == nil {
                try Task.checkCancellation()
                let r = try gen.next()
                total += 1
                try onRow?(total)
                // upstream reads its decode steps only: the prompt's own forward, which predicts row 0, gives no reading
                if !rows.isEmpty, let p = r.readout { cut.observe(reading: p.indices.max { p[$0] < p[$1] }!, frame: rows.count) }
                rows.append(r); eos = r.eosFrame
                cut.observe(row: r.row)
                if r.finished { break }
            }
            attempt += 1
            if case .runOn? = cut.decided, attempt <= tables.maxRetries { continue }
            guard let end = cut.end(eosFrame: eos) else { return (rows, eos, total, nil) }
            var clean = false
            if case .cut? = cut.decided { clean = true }
            return (rows, end, total, ShortTextOutcome(frames: end, clean: clean, attempts: attempt))
        }
    }
}
