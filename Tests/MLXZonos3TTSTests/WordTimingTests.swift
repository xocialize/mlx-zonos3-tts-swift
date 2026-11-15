// WordTimingTests.swift — the word-timing tracker against its reference (WIP/zonos3-eval/harness/laci_timing_ref.py) on
// three oracle takes (Fixtures/word-timing: the summed (7, 14) + (7, 4) readouts of upstream zonos3_mlx on the PTQ LM,
// the takes' frame levels and the reference's words). Pure Swift: no kernel runs.

import Foundation
import XCTest

@testable import Zonos3Core

private struct Fixture: Decodable {
    struct Word: Decodable { let text: String; let start: Double; let duration: Double }
    let name: String
    let text: String
    let ranges: [[Int]]
    let acc: [[Float]]
    let frame_db: [Double]
    let words: [Word]
}

private func fixtures() throws -> [Fixture] {
    let dir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/word-timing")
    let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil).filter { $0.pathExtension == "json" }.sorted { $0.path < $1.path }
    XCTAssertEqual(files.count, 3)
    return try files.map { try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: $0)) }
}

/// The fixtures are on upstream's offline timeline (3 prefill frames in front): the reference's offset, 2.5 rows.
private func tracker(_ f: Fixture) -> WordTimingTracker {
    var config = WordTimingConfig()
    config.offsetRows = 2.5
    return WordTimingTracker(words: TimedWords(text: f.text, tokenBytes: f.ranges.map { $0[0]..<$0[1] }), config: config)
}

private func assertMatches(_ got: [WordTiming], _ f: Fixture, file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(got.map(\.text), f.words.map(\.text), f.name, file: file, line: line)
    for (g, w) in zip(got, f.words) {
        XCTAssertEqual(g.start, w.start, accuracy: 1e-9, "\(f.name) \(w.text) start", file: file, line: line)
        XCTAssertEqual(g.duration, w.duration, accuracy: 1e-9, "\(f.name) \(w.text) duration", file: file, line: line)
    }
}

final class WordTimingTests: XCTestCase {

    /// The whole request at once equals the reference.
    func testWholeRequestMatchesReference() throws {
        for f in try fixtures() {
            let t = tracker(f)
            for row in f.acc { t.observe(readout: row) }
            for db in f.frame_db { t.addFrameLevel(db) }
            assertMatches(t.drain(final: true), f)
        }
    }

    /// Streamed (readouts ahead of the decoded frames, drained after every row): the words come out in order, each once,
    /// and equal the whole-request result; most are final before the end.
    func testStreamedEqualsWholeRequest() throws {
        for f in try fixtures() {
            for lag in [0, 4, 15] {
                let t = tracker(f)
                var got: [WordTiming] = []
                var frames = 0
                for (i, row) in f.acc.enumerated() {
                    t.observe(readout: row)
                    while frames < min(f.frame_db.count, max(0, i + 1 - lag)) { t.addFrameLevel(f.frame_db[frames]); frames += 1 }
                    got += t.drain()
                }
                let early = got.count
                while frames < f.frame_db.count { t.addFrameLevel(f.frame_db[frames]); frames += 1 }
                got += t.drain(final: true)
                assertMatches(got, f)
                XCTAssertGreaterThan(early, f.words.count / 2, "\(f.name) lag \(lag): only \(early) words final before the end")
            }
        }
    }

    /// Frame levels from PCM: one level per 2940 samples at 44.1 kHz, silence below -50 dBFS.
    func testPCMFramesAndSilence() {
        let words = TimedWords(text: "Hi there", tokenBytes: [0..<0, 0..<2, 2..<8, 8..<8])
        XCTAssertEqual(words.words.map(\.text), ["Hi", "there"])
        XCTAssertEqual(words.words.map(\.position), [1.0, 2 + 1.0 / 6])
        let t = WordTimingTracker(words: words)
        t.addPCM([Float](repeating: 0, count: 2940 * 2 + 100))
        t.addPCM([Float](repeating: 0.1, count: 2940 - 100))
        // two silent frames, one at -20 dBFS: nothing is final without readouts
        XCTAssertEqual(t.drain(), [])
        let all = t.drain(final: true)
        XCTAssertEqual(all.map(\.text), ["Hi", "there"])  // never reached: spread over the speech by byte position
        XCTAssertEqual(all[0].start, 0, accuracy: 1e-12)
        XCTAssertEqual(all.last!.start + all.last!.duration, 3.0 / 15, accuracy: 1e-9)
    }
}
