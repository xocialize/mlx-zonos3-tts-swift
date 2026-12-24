// TextMarkers.swift — the extra text rows (`zonos-text-extra/1`): pause, start and pronunciation markers typed in the
// text. A port of zonos3/tts/superbpe.py `payload_ids` and span_follow.py `token_char_ranges` @ afa8e4b (Zyphra, MIT).
// Everything here walks Unicode scalars, never Characters: IPA has combining marks that would merge with a marker.
import Foundation

/// The markers a text can carry, and helpers that write them.
public enum TextMarkers {
    public static let phonemeOpen: Unicode.Scalar = "\u{E000}", phonemeClose: Unicode.Scalar = "\u{E001}"
    public static let start: Unicode.Scalar = "\u{E002}"
    static let pauses: ClosedRange<UInt32> = 0xE003...0xE00A
    /// Nominal lengths of the released pause rows, in seconds. The model pauses for less: the 2 s row left about 0.5 s in
    /// upstream's runtime and here (MEASUREMENTS.md), so treat them as four strengths. For an exact gap, join two takes.
    public static let pauseSeconds = [0.2475, 0.495, 0.9899, 1.9799]

    /// The marker whose nominal length is closest (in ratio) to `seconds`; put it right after a word and its punctuation.
    public static func pause(seconds: Double) -> String {
        let s = max(seconds, 1e-3)
        let i = pauseSeconds.indices.min { abs(log(pauseSeconds[$0] / s)) < abs(log(pauseSeconds[$1] / s)) }!
        return String(Unicode.Scalar(0xE003 + UInt32(i))!)
    }
    /// A pronunciation group: `ipa` spoken in place of a word (phones only: no stress marks, syllable dots or spaces).
    public static func pronounce(ipa: String) -> String { "\u{E000}" + ipa + "\u{E001}" }

    static func isPause(_ s: Unicode.Scalar) -> Bool { pauses.contains(s.value) }
    static func isMarker(_ s: Unicode.Scalar) -> Bool { (0xE000...0xE00A).contains(s.value) }
    static func hasStart(_ text: String) -> Bool { text.unicodeScalars.first == start }
}

/// config.json `text`: the ids of the extra rows, the languages, their alignment heads and the short-text tables.
public struct TextTables: Codable, Sendable {
    public struct Phonemes: Codable, Sendable {
        public let openID: Int, closeID: Int
        public let symbols: [String]
        enum CodingKeys: String, CodingKey { case openID = "open_id", closeID = "close_id", symbols }
    }
    public struct Language: Codable, Sendable {
        public let code: String, label: String, speech: String, normalizer: String
    }
    public let phonemes: Phonemes
    public let startID: Int
    public let pauseIDs: [Int]
    public let pauseSeconds: [Double]
    public let languages: [Language]
    /// Per language code: the (layer, head) pairs whose summed text attention gives the reading position.
    public let alignmentHeads: [String: [[Int]]]
    public let shortText: ShortTextTables
    enum CodingKeys: String, CodingKey {
        case phonemes, languages, startID = "start_id", pauseIDs = "pause_ids", pauseSeconds = "pause_seconds"
        case alignmentHeads = "alignment_heads", shortText = "short_text"
    }
    public var rowCount: Int { 2 + phonemes.symbols.count + 1 + pauseIDs.count }

    /// The rows must directly follow the padding row: phonemes, start, pauses.
    func validate(textVocab: Int, rows: Int) throws {
        let first = textVocab + 1, start = first + 2 + phonemes.symbols.count
        guard rows == rowCount, phonemes.openID == first, phonemes.closeID == first + 1, startID == start,
              pauseIDs == Array((start + 1)..<(start + 1 + pauseIDs.count)), phonemes.symbols.allSatisfy({ $0.unicodeScalars.count == 1 })
        else { throw Zonos3Error.invalid("config.json text: the extra rows are not phonemes, start, pauses after the padding row") }
    }

    /// The language a caller names: a server code (`en_us`), its speech code (`en`), a BCP-47 tag (`pt-BR`) or a label.
    public func language(_ name: String) -> Language? {
        let n = name.trimmingCharacters(in: .whitespaces).lowercased().replacingOccurrences(of: "-", with: "_")
        if let l = languages.first(where: { $0.code == n || $0.speech == n || $0.label.lowercased() == n }) { return l }
        if let speech = ["english": "en", "chinese": "zh"][n] { return languages.first { $0.speech == speech } }
        let base = n.split(separator: "_").first.map(String.init) ?? n
        return base == n ? nil : languages.first { $0.speech == base }
    }
}

/// One text-span token: its prompt id and the UTF-8 bytes of the text it covers.
public struct SpanToken: Equatable, Sendable {
    public let id: Int
    public let bytes: Range<Int>
}

extension SuperBPETokenizer {
    /// The prompt ids of `text` without BOS / EOS, markers included. `tables` nil: a checkpoint without the extra rows,
    /// which refuses markers. Text without markers encodes exactly as `encode`.
    public func spanTokens(_ text: String, tables: TextTables?) throws -> [SpanToken] {
        let s = Array(text.unicodeScalars)
        guard s.contains(where: TextMarkers.isMarker) else { return stretch(s[...], at: 0) }
        guard let tables else { throw Zonos3Error.invalid("this checkpoint has no pause, start or pronunciation tokens: remove the U+E000-U+E00A markers") }
        var out: [SpanToken] = [], at = 0, rest = s[...]
        func add(_ id: Int, _ n: Int) { out.append(SpanToken(id: id, bytes: at..<(at + n))); at += n }
        if rest.first == TextMarkers.start { add(tables.startID, 3); rest = rest.dropFirst() }
        guard !rest.contains(TextMarkers.start) else { throw Zonos3Error.invalid("the start marker (U+E002) must be the first character of the text, once") }
        let phones = Dictionary(uniqueKeysWithValues: tables.phonemes.symbols.enumerated().map { ($1.unicodeScalars.first!, tables.phonemes.openID + 2 + $0) })
        /// The text between two pause markers: SuperBPE stretches and pronunciation groups.
        func groups(_ part: ArraySlice<Unicode.Scalar>) throws {
            var p = part
            while !p.isEmpty {
                let open = p.firstIndex(of: TextMarkers.phonemeOpen) ?? p.endIndex
                let plain = p[..<open]
                guard !plain.contains(TextMarkers.phonemeClose) else { throw Zonos3Error.invalid("unbalanced pronunciation group markers") }
                let tokens = stretch(plain, at: at)
                out += tokens
                at = tokens.last?.bytes.upperBound ?? at
                guard open < p.endIndex else { return }
                let body = p[(open + 1)...]
                guard let close = body.firstIndex(of: TextMarkers.phonemeClose), close > body.startIndex, !body[..<close].contains(TextMarkers.phonemeOpen) else {
                    throw Zonos3Error.invalid("unbalanced or empty pronunciation group")
                }
                add(tables.phonemes.openID, 3)
                for u in body[..<close] {
                    guard let id = phones[u] else { throw Zonos3Error.invalid("phone \"\(u)\" (U+\(String(u.value, radix: 16, uppercase: true))) is outside the model's inventory") }
                    add(id, String(u).utf8.count)
                }
                add(tables.phonemes.closeID, 3)
                p = p[(close + 1)...]
            }
        }
        while let i = rest.firstIndex(where: TextMarkers.isPause) {
            try groups(rest[..<i])
            let bucket = Int(rest[i].value) - 0xE003
            guard bucket < tables.pauseIDs.count else { throw Zonos3Error.invalid("pause marker U+\(String(rest[i].value, radix: 16, uppercase: true)) is outside the \(tables.pauseIDs.count) pause lengths") }
            add(tables.pauseIDs[bucket], 3)
            rest = rest[(i + 1)...]
        }
        try groups(rest)
        return out
    }

    private func stretch(_ s: ArraySlice<Unicode.Scalar>, at base: Int) -> [SpanToken] {
        guard !s.isEmpty else { return [] }
        var text = String.UnicodeScalarView(); text.append(contentsOf: s)
        return encodeWithByteRanges(String(text)).map { SpanToken(id: $0.id + 4, bytes: ($0.bytes.lowerBound + base)..<($0.bytes.upperBound + base)) }
    }
}
