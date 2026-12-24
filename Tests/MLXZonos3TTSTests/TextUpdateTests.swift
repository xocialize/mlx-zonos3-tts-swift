// TextUpdateTests.swift — the request plane and the pure parts of the text update (no weights, no GPU). Id-for-id parity
// with upstream is `zonos3-gates --text`, `--normalize` and `--short-replay`.
import MLXToolKit
import XCTest

@testable import MLXZonos3TTS
@testable import Zonos3Core
@testable import Zonos3TextNorm

final class TextUpdateTests: XCTestCase {
    func testPlanReadsTheTextKeys() throws {
        let plain = try Zonos3Package.plan(TTSRequest(text: "Hi there."))
        XCTAssertNil(plain.language, "no language: spoken as written")
        XCTAssertTrue(plain.textNormalization && plain.shortText && !plain.startImmediately)
        let p = try Zonos3Package.plan(TTSRequest(text: "Hi.", metaData: ["language": .string("en"), "textNormalization": .bool(false), "shortText": .bool(false), "startImmediately": .bool(true)]))
        XCTAssertEqual(p.language, "en")
        XCTAssertFalse(p.textNormalization || p.shortText || p.options.shortText)
        XCTAssertTrue(p.startImmediately)
        XCTAssertThrowsError(try Zonos3Package.plan(TTSRequest(text: "Hi.", metaData: ["language": .int(3)])))
        XCTAssertThrowsError(try Zonos3Package.plan(TTSRequest(text: "Hi.", metaData: ["shortText": .string("off")])))
    }

    func testMarkerHelpers() {
        XCTAssertEqual(TextMarkers.pause(seconds: 0.2), "\u{E003}")
        XCTAssertEqual(TextMarkers.pause(seconds: 0.5), "\u{E004}")
        XCTAssertEqual(TextMarkers.pause(seconds: 1), "\u{E005}")
        XCTAssertEqual(TextMarkers.pause(seconds: 30), "\u{E006}")
        XCTAssertEqual(TextMarkers.pronounce(ipa: "wɜd"), "\u{E000}wɜd\u{E001}")
    }

    func testNormalizerKeepsMarkersAndPronunciations() {
        let n = TextNormalizer()
        XCTAssertEqual(n.normalize("$5.32", language: "en"), "five dollars thirty two cents")
        let out = n.normalize("\u{E002}Wait 5\u{E004} for \u{E000}t̃a\u{E001}.", language: "en")
        XCTAssertTrue(out.hasPrefix("\u{E002}Wait five\u{E004}"), out)
        XCTAssertTrue(out.contains("\u{E000}t̃a\u{E001}"), out)
        XCTAssertEqual(n.normalize("a\nb 5", language: "xx"), "a b 5", "an unsupported language only loses its line breaks")
        XCTAssertEqual(n.normalize("", language: "en"), "")
    }

    /// Markers separate words and never reach a timed word's text.
    func testTimedWordsSkipMarkers() {
        let text = "\u{E002}Go\u{E004}now \u{E000}wɜd\u{E001}, please."
        let n = text.utf8.count
        let words = TimedWords(text: text, tokenBytes: [0..<0] + (0..<n).map { $0..<($0 + 1) } + [n..<n]).words
        XCTAssertEqual(words.map(\.text), ["Go", "now", "wɜd", "please"])
        XCTAssertEqual(words.map(\.firstByte), [3, 8, 15, 24])
    }

    private func tables() -> ShortTextTables {
        // silent = code 1 in both codebooks
        ShortTextTables(pause: 1, maxWords: 2, maxRatio: [2, 5], lookback: 2, minVoiced: 3, maxFrames: 5, maxRetries: 2, fillers: [:], silenceThreshold: 1, silenceWeights: Data([0, 1, 0, 1]))
    }

    func testShortCutEndsAtTheSilence() {
        var cut = ShortCut(tables: tables(), fillerToken: 4, nCodebooks: 2, codebookSize: 2)
        for f in 0..<12 where cut.decided == nil {
            if f > 0 { cut.observe(reading: f / 2, frame: f) }
            cut.observe(row: f >= 6 ? [1, 1] : [0, 0])
        }
        XCTAssertEqual(cut.enter, 8)
        XCTAssertEqual(cut.end(eosFrame: nil), 7)
    }

    func testShortCutRunOnAndEarlyEnd() {
        var cut = ShortCut(tables: tables(), fillerToken: 2, nCodebooks: 2, codebookSize: 2)
        for f in 0..<20 where cut.decided == nil { cut.observe(reading: f / 2, frame: f); cut.observe(row: [0, 0]) }
        XCTAssertEqual(cut.decided, .runOn(4))
        XCTAssertEqual(cut.end(eosFrame: nil), 4)
        XCTAssertEqual(cut.end(eosFrame: 2), 2)
        XCTAssertNil(ShortCut(tables: tables(), fillerToken: 2, nCodebooks: 2, codebookSize: 2).end(eosFrame: 9), "never reached: the take's own end")
    }

    /// A store filled by 0.2.0 (no text rows) has to be reported incomplete, or the engine never downloads the update.
    func testStoreOfTheFirstReleaseIsIncomplete() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = try XCTUnwrap(ModelStore(root: root).directory(for: Zonos3Configuration.repo))
        func put(_ path: String) throws {
            let url = dir.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0]).write(to: url)
        }
        for f in ["config.json", "tokenizer.json", "voices.json", "lm/model.safetensors", "codec/model.safetensors", "speaker_encoder/model.safetensors"] { try put(f) }
        XCTAssertEqual(Zonos3Configuration().missingWeightSources(storeRoot: root).count, 1)
        try put("lm/text_rows.safetensors")
        XCTAssertTrue(Zonos3Configuration().missingWeightSources(storeRoot: root).isEmpty)
    }
}
