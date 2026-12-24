// ShortText.swift — a text of one or two words, generated with a filler sentence after it and cut where the filler
// starts. A port of zonos3/tts/short_text.py @ afa8e4b (Zyphra, MIT) and of the short-text ends of laci.py `LaciSession`.
// Not ported: upstream also runs its skip / hallucination detector over these takes; here only a run-on is retaken.
import Foundation

public struct ShortTextTables: Codable, Sendable {
    public let pause: Int
    public let maxWords: Int
    public let maxRatio: [Int]
    public let lookback, minVoiced, maxFrames, maxRetries: Int
    public let fillers: [String: String]
    public let silenceThreshold: Int
    public let silenceWeights: Data  // int8 [n_codebooks][codebook_size], row-major
    enum CodingKeys: String, CodingKey {
        case pause, lookback, fillers, maxWords = "max_words", maxRatio = "max_ratio", minVoiced = "min_voiced", maxFrames = "max_frames"
        case maxRetries = "max_retries", silenceThreshold = "silence_threshold", silenceWeights = "silence_weights"
    }
}

public struct ShortTextPrompt: Equatable, Sendable {
    /// The text, the pause marker and the language's filler sentence.
    public let text: String
    /// Text-span position (0 = BOS) of the filler's first token.
    public let fillerToken: Int
}

/// `text` (normalized) as a short-text prompt in `language` (a server code); nil when it does not qualify.
public func shortTextPrompt(_ text: String, language: String, tokenizer: SuperBPETokenizer, tables: TextTables) throws -> ShortTextPrompt? {
    let t = tables.shortText
    guard let filler = t.fillers[language], !text.unicodeScalars.contains(where: TextMarkers.isMarker),
          text.unicodeScalars.split(whereSeparator: { $0.properties.isWhitespace }).count <= t.maxWords else { return nil }
    let n = try tokenizer.spanTokens(text, tables: tables).count
    guard n > 0, n * t.maxRatio[1] <= (try tokenizer.spanTokens(filler, tables: tables).count) * t.maxRatio[0] else { return nil }
    let full = text + String(Unicode.Scalar(0xE003 + UInt32(t.pause))!) + filler
    let bytes = Array(full.utf8), end = text.utf8.count
    for (i, token) in try tokenizer.spanTokens(full, tables: tables).enumerated() where token.bytes.lowerBound > end {
        if !String(decoding: bytes[token.bytes], as: UTF8.self).allSatisfy(\.isWhitespace) { return ShortTextPrompt(text: full, fillerToken: i + 1) }
    }
    throw Zonos3Error.invalid("short text: the filler has no token")
}

/// The cut of one short-text take, over its generated frames (frame f = codebook k of generated row f + k).
public struct ShortCut {
    public enum Decision: Equatable, Sendable { case cut(Int), runOn(Int) }
    let tables: ShortTextTables
    let fillerToken, nCodebooks, codebookSize: Int
    public private(set) var enter: Int? = nil
    public private(set) var decided: Decision? = nil
    private var rows: [[Int32]] = []
    private var silent: [Bool] = []

    public init(tables: ShortTextTables, fillerToken: Int, nCodebooks: Int, codebookSize: Int) {
        self.tables = tables; self.fillerToken = fillerToken; self.nCodebooks = nCodebooks; self.codebookSize = codebookSize
    }

    /// The reading position of the step that generates row `frame`.
    public mutating func observe(reading pos: Int, frame: Int) {
        if enter == nil && pos >= fillerToken { enter = frame; decide() }
    }

    public mutating func observe(row: [Int32]) {
        rows.append(Array(row[0..<nCodebooks]))
        let f = rows.count - nCodebooks
        if f >= 0 { silent.append(isSilent(f)); decide() }
    }

    private func isSilent(_ f: Int) -> Bool {
        var sum = 0
        for k in 0..<nCodebooks {
            let c = Int(rows[f + k][k])
            guard c >= 0 && c < codebookSize else { return false }
            sum += Int(Int8(bitPattern: tables.silenceWeights[tables.silenceWeights.startIndex + k * codebookSize + c]))
        }
        return sum > tables.silenceThreshold
    }

    private mutating func decide() {
        guard decided == nil, let enter else { return }
        var voiced = 0
        for (f, quiet) in silent.enumerated() {
            if !quiet { voiced += 1 }
            if f < enter - tables.lookback { continue }
            if f + 1 - enter > tables.maxFrames { decided = .runOn(enter); return }
            if quiet && voiced >= tables.minVoiced { decided = .cut(f + 1); return }
        }
    }

    /// Generated frames to keep once the take ended; nil when the reading never reached the filler (the take's own end).
    public func end(eosFrame: Int?) -> Int? {
        if case .cut(let frames)? = decided { return frames }
        guard let enter else { return nil }
        return max(0, min(enter, rows.count - (nCodebooks - 1), eosFrame ?? .max))
    }
}
