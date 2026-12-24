// zonos3-gates — parity and validation CLI. Gates read goldens from Tools/oracle_dump.py (upstream zonos3_mlx @ 4c66cea).
//   zonos3-gates --s0 <checkpoint dir>
//   zonos3-gates --s1-lm <checkpoint dir> <goldens dir>
import Foundation
import MLX
import Zonos3Core
import Zonos3TextNorm

func err(_ s: String) { FileHandle.standardError.write((s + "\n").data(using: .utf8)!) }
func npy(_ dir: URL, _ rel: String) throws -> MLXArray { try NPY.load(dir.appendingPathComponent(rel + ".npy")) }
func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self) }
func relErr(_ a: MLXArray, _ b: MLXArray) -> Float {
    let d = (a.asType(.float32) - b.asType(.float32)); let n = sqrt((d * d).sum()).item(Float.self)
    let m = sqrt((b.asType(.float32) * b.asType(.float32)).sum()).item(Float.self)
    return n / max(m, 1e-12)
}

let args = CommandLine.arguments
guard args.count >= 3 else { err("usage: zonos3-gates --s0|--s1-lm|--s1-codec|--s1-spk|--s1-tok|--s2-gen|--s2-prompt <checkpoint dir> <goldens dir>\n       zonos3-gates --synth <checkpoint dir> <out.wav> <text> [--ref ref.wav] [--seed N] [--full] [--runs N]"); exit(2) }
let mode = args[1]
if mode == "validate" || mode == "validate-store" {
    guard args.count >= 5 else { err("validate <checkpoint dir> <reference clip> <out dir>"); exit(2) }
    do {
        let ok = try await validate(checkpoint: mode == "validate" ? URL(fileURLWithPath: args[2]) : nil, store: mode == "validate-store" ? URL(fileURLWithPath: args[2]) : nil, reference: URL(fileURLWithPath: args[3]), out: URL(fileURLWithPath: args[4]))
        exit(ok ? 0 : 1)
    } catch { err("error: \(error)"); exit(1) }
}
let ckpt = URL(fileURLWithPath: args[2])
var failed = false
func check(_ name: String, _ ok: Bool, _ detail: String) {
    print("\(ok ? "PASS" : "FAIL")  \(name)  \(detail)"); if !ok { failed = true }
}

do {
    let config = try CheckpointConfig(directory: ckpt)
    switch mode {
    case "--s0":
        let lm = try Zonos3LM(config: config)
        let want = lm.expectedKeys(), have = lm.loadedKeys
        check("lm key contract", want == have, "expected \(want.count), on disk \(have.count), missing \(want.subtracting(have).sorted().prefix(5)), unused \(have.subtracting(want).sorted().prefix(5))")
    case "--s1-lm":
        let gold = URL(fileURLWithPath: args[3])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
        let plan = meta["plan"] as! [String: Any]
        let lm = try Zonos3LM(config: config)
        let ids = try npy(gold, "lm/prompt_ids")
        let spk = try npy(gold, "lm/speaker_embedding_row")
        let condStart = plan["condition_token_start"] as! Int
        let condValues = plan["condition_values"] as! [Int]
        var cond: [Int: Int] = [:]
        for (i, v) in condValues.enumerated() { cond[condStart + i] = v }
        lm.capture = [:]
        let state = LMState()
        err("loaded; forward…")
        let logits = try lm.forward(ids, state: state, speakerRows: [plan["speaker_row"] as! Int: spk], conditionRows: cond)
        err("graph built; eval…")
        if ProcessInfo.processInfo.environment["Z3_BISECT"] != nil {
            for name in (meta["lm_captures"] as! [String]) { if let a = lm.capture![name] { err("  eval \(name) \(a.shape)"); eval(a) } }
        }
        eval(logits)
        err("evaluated")
        let names = (meta["lm_captures"] as! [String])
        var worst: (String, Float) = ("", 0)
        var missing = 0
        for name in names {
            guard let mine = lm.capture![name] else { missing += 1; continue }
            if ProcessInfo.processInfo.environment["Z3_BISECT"] != nil { err("  cmp \(name) \(mine.shape)") }
            let g = try npy(gold, "lm/prefill/\(name)")
            let r = relErr(mine.reshaped(g.shape), g)
            if r > worst.1 { worst = (name, r) }
            if ["emb_norm", "attn_out_0", "ffn_out_0", "ffn_out_1", "attn_out_3", "layer_x_5", "layer_x_10", "out_norm", "logits"].contains(name) {
                print(String(format: "   %@ rel %.3e  max_abs %.3e", name.padding(toLength: 16, withPad: " ", startingAt: 0), r, maxAbs(mine.reshaped(g.shape), g)))
            }
        }
        lm.capture = nil
        check("prefill captures (\(names.count))", missing == 0 && worst.1 < 2e-3, String(format: "worst %@ rel %.3e, missing %d", worst.0, worst.1, missing))
        let last = try npy(gold, "lm/prefill_logits_last")
        let mineLast = logits[logits.shape[0] - 1]
        let agree = (argMax(mineLast, axis: -1) .== argMax(last, axis: -1)).asType(.int32).sum().item(Int32.self)
        check("prefill last-row logits", relErr(mineLast, last) < 2e-3 && agree == 10, String(format: "rel %.3e, argmax agree %d/10", relErr(mineLast, last), agree))
        // teacher-forced decode: rows[k] in, logits predicting rows[k + 1]
        let rows = try npy(gold, "gen/rows")
        let tf = try npy(gold, "gen/tf_logits")
        var worstTF: Float = relErr(mineLast, tf[0]); var agreeTF = 0
        for k in 0..<11 {
            let l = try lm.forward(rows[k].expandedDimensions(axis: 0), state: state)[0]
            eval(l, state.arrays())
            worstTF = max(worstTF, relErr(l, tf[k + 1]))
            agreeTF += Int((argMax(l, axis: -1) .== argMax(tf[k + 1], axis: -1)).asType(.int32).sum().item(Int32.self))
        }
        check("teacher-forced decode (11 steps)", worstTF < 2e-3 && agreeTF == 110, String(format: "worst rel %.3e, argmax agree %d/110", worstTF, agreeTF))
    case "--s2-gen":
        // the seeded generation of the oracle, replayed with its own noise: the sampled rows must be identical
        let gold = URL(fileURLWithPath: args[3])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
        let plan = meta["plan"] as! [String: Any]
        let lm = try Zonos3LM(config: config)
        let condStart = plan["condition_token_start"] as! Int
        var cond: [Int: Int] = [:]
        for (i, v) in (plan["condition_values"] as! [Int]).enumerated() { cond[condStart + i] = v }
        let prompt = PromptRows(ids: try npy(gold, "lm/prompt_ids"), speakerRows: [plan["speaker_row"] as! Int: try npy(gold, "lm/speaker_embedding_row")],
                                conditionRows: cond, prefillFrames: plan["prefill_frames"] as! Int)
        let rows = try npy(gold, "gen/rows")
        let want = rows.asArray(Int32.self), width = rows.shape[1], n = rows.shape[0]
        let gen = try RowGenerator(lm: lm, prompt: prompt, maxTokens: plan["max_tokens"] as! Int)
        gen.injectedNoise = try npy(gold, "gen/noise")
        // (a) teacher-forced: every step sees the oracle's history, so one flipped near-tie cannot cascade
        gen.forcedRows = rows
        var flips = 0, flippedRows: [Int] = [], count = 0
        let t0 = Date()
        while count < n {
            let r = try gen.next(); count += 1
            let w = Array(want[(count - 1) * width ..< count * width])
            let d = zip(w, r.row).filter { $0 != $1 }.count
            if d > 0 { flips += d; flippedRows.append(count - 1) }
        }
        let dt = Date().timeIntervalSince(t0)
        check("teacher-forced sampling, oracle noise", flips <= max(1, n * 10 / 200),
              "\(n) rows x 10 codes: \(flips) flipped codes in rows \(flippedRows), \(String(format: "%.1f", Double(count) / dt)) rows/s")
        // (b) free-running: identical until the first flip
        let free = try RowGenerator(lm: lm, prompt: prompt, maxTokens: plan["max_tokens"] as! Int)
        free.injectedNoise = try npy(gold, "gen/noise")
        var firstBad = -1, k = 0, eos: Int? = nil
        while k < n {
            let r = try free.next(); k += 1
            if firstBad < 0 && Array(want[(k - 1) * width ..< k * width]) != r.row { firstBad = k - 1 }
            eos = r.eosFrame
            if r.finished { break }
        }
        let wantEOS = (meta["gen"] as! [String: Any])["eos_frame"] as? Int
        let expectFirst = flippedRows.first ?? -1
        check("free-running generation", firstBad == expectFirst,
              "first divergent row \(firstBad) (teacher-forced first flip \(expectFirst)); rows \(k), eos \(String(describing: eos)) vs oracle \(String(describing: wantEOS))")
    case "--s1-codec":
        let gold = URL(fileURLWithPath: args[3])
        let dec = try CodecDecoder(config: config)
        let want = dec.expectedKeys(), have = dec.loadedKeys
        check("codec key contract", want == have, "expected \(want.count), on disk \(have.count), missing \(want.subtracting(have).sorted().prefix(5)), unused \(have.subtracting(want).sorted().prefix(5))")
        let codesA = try npy(gold, "codec/codes")
        let flat = codesA.asArray(Int32.self), F = codesA.shape[0]
        let codes = (0..<F).map { Array(flat[$0 * 10 ..< $0 * 10 + 10]) }
        func run(_ sizes: [Int]) throws -> ([Float], Double) {
            let st = try dec.stream(); var out: [Float] = []; var i = 0
            let t0 = Date()
            for n in sizes { if i >= F { break }; out += try st.decode(Array(codes[i..<min(i + n, F)])); i += n }
            out += st.flush()
            return (out, Date().timeIntervalSince(t0))
        }
        func cmp(_ a: [Float], _ g: MLXArray) -> (Float, Float, Int) {
            let b = g.asArray(Float.self); let n = min(a.count, b.count)
            var m: Float = 0, e: Double = 0, s: Double = 0
            for i in 0..<n { let d = abs(a[i] - b[i]); m = max(m, d); e += Double(d * d); s += Double(b[i] * b[i]) }
            return (m, Float(10 * log10(s / max(e, 1e-30))), a.count - b.count)
        }
        let ramp = [3, 1, 2, 4, 8] + Array(repeating: 15, count: 50)
        _ = try run(ramp)  // warm-up (kernel compiles)
        let (a, dtA) = try run(ramp)
        let (m1, snr1, d1) = cmp(a, try npy(gold, "codec/pcm_stream"))
        check("stream decode vs oracle stream", d1 == 0 && snr1 > 50, String(format: "max_abs %.2e, SNR %.1f dB, length diff %d, %.1fx real time", m1, snr1, d1, Double(a.count) / 44100 / dtA))
        let (b, _) = try run([F])
        let (m2, snr2, d2) = cmp(b, try npy(gold, "codec/pcm_whole"))
        check("one-chunk decode vs oracle whole decode", d2 == 0 && snr2 > 40, String(format: "max_abs %.2e, SNR %.1f dB, length diff %d", m2, snr2, d2))
        var m3: Float = 0; for i in 0..<min(a.count, b.count) { m3 = max(m3, abs(a[i] - b[i])) }
        check("chunking invariance (ramp vs one chunk)", a.count == b.count && m3 < 1e-2, String(format: "max_abs %.2e", m3))
    case "--s1-spk":
        let gold = URL(fileURLWithPath: args[3])
        let enc = try SpeakerEncoder(config: config)
        let pcm = try npy(gold, "spk/pcm_44100").asArray(Float.self)
        var dump: [String: MLXArray] = [:]
        let t0 = Date()
        let emb = try enc.embed(pcm44100: pcm, dump: &dump)
        let dt = Date().timeIntervalSince(t0)
        for name in ["fbank", "fbank_cmn", "feat_1", "feat_2", "feat_3", "feat_4", "pooled", "embedding"] {
            let g = try npy(gold, "spk/\(name)")
            guard let mine = dump[name], mine.size == g.size else { check("spk \(name)", false, "shape \(String(describing: dump[name]?.shape)) vs \(g.shape)"); continue }
            let r = relErr(mine.reshaped(g.shape), g)
            check("spk \(name)", r < (name.hasPrefix("fbank") ? 1e-4 : 2e-3), String(format: "rel %.3e, max_abs %.3e", r, maxAbs(mine.reshaped(g.shape), g)))
        }
        let g = try npy(gold, "spk/embedding").reshaped(-1)
        let e = MLXArray(emb)
        let cosv = ((e * g).sum() / (sqrt((e * e).sum()) * sqrt((g * g).sum()))).item(Float.self)
        check("speaker embedding cosine", cosv > 0.9999, String(format: "cosine %.6f, %.2f s for %.1f s of audio", cosv, dt, Double(pcm.count) / 44100))
    case "--s1-tok":
        let gold = URL(fileURLWithPath: args[3])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
        let tok = try SuperBPETokenizer(url: ckpt.appendingPathComponent("tokenizer.json"))
        var bad = 0
        for case let item as [String: Any] in meta["tokenizer"] as! [Any] {
            let text = item["text"] as! String, want = (item["ids"] as! [NSNumber]).map(\.intValue)
            let got = try tok.textIDs(text)
            if got != want { bad += 1; print("   MISMATCH \(text.debugDescription)\n     want \(want)\n     got  \(got)") }
        }
        check("tokenizer ids (\((meta["tokenizer"] as! [Any]).count) texts)", bad == 0, "\(bad) mismatched")
    case "--text":
        // pause / start / pronunciation markers and short-text prompts against upstream @ afa8e4b (Tools/oracle_text.py)
        let gold = URL(fileURLWithPath: args[3])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
        let tok = try SuperBPETokenizer(url: ckpt.appendingPathComponent("tokenizer.json"))
        guard let tables = config.text else { throw Zonos3Error.missing("config.json text") }
        let lm = try Zonos3LM(config: config)
        for (i, item) in (meta["texts"] as! [[String: Any]]).enumerated() {
            let text = item["text"] as! String, tokens = try tok.spanTokens(text, tables: tables), n = text.utf8.count
            let same = [2] + tokens.map(\.id) + [3] == (item["ids"] as! [Int])
            let ranges = [[0, 0]] + tokens.map { [$0.bytes.lowerBound, $0.bytes.upperBound] } + [[n, n]]
            let ids = try npy(gold, "ids_\(i)"), want = try npy(gold, "logits_\(i)")
            let got = try lm.forward(ids, state: LMState())[0..., 0..., 0..<4097]
            let r = relErr(got, want), tol = max(2e-3, Float((item["split_drift"] as! NSNumber).doubleValue))  // upstream against itself, prompt split
            check("markers \(i)", same && ranges == (item["bytes"] as! [[Int]]) && r < tol, String(format: "ids %@, ranges %@, logits rel %.3e (tolerance %.1e)", same ? "equal" : "DIFFER", ranges == (item["bytes"] as! [[Int]]) ? "equal" : "DIFFER", r, tol))
        }
        // the same texts as whole requests: speaker row, condition rows, silence prefill
        let tts = try Zonos3TTS(directory: ckpt)
        let emb = try npy(gold, "speaker_embedding").asArray(Float.self)
        for (i, item) in (meta["texts"] as! [[String: Any]]).enumerated() {
            let (prompt, _) = try tts.prompt(text: item["text"] as! String, speakerEmbedding: emb)
            let ids = try npy(gold, "request_ids_\(i)"), want = try npy(gold, "request_logits_\(i)")
            let same = prompt.ids.shape == ids.shape && (prompt.ids .== ids).all().item(Bool.self)
            guard same else { check("request \(i)", false, "rows differ: \(prompt.ids.shape) vs \(ids.shape)"); continue }
            let got = try tts.lm.forward(prompt.ids, state: LMState(), speakerRows: prompt.speakerRows, conditionRows: prompt.conditionRows)
            let last = got[got.shape[0] - 1][0..., 0..<4097]
            let r = relErr(last, want), agree = (argMax(last, axis: -1) .== argMax(want, axis: -1)).asType(.int32).sum().item(Int32.self)
            check("request \(i)", r < 2e-3 && agree == 10, String(format: "rows equal, prefill \(prompt.prefillFrames), last-row logits rel %.3e, argmax %d/10", r, agree))
        }
        var accepted = 0
        for item in meta["refused"] as! [[String: Any]] { if (try? tok.spanTokens(item["text"] as! String, tables: tables)) != nil { accepted += 1; print("   ACCEPTED \((item["text"] as! String).debugDescription)") } }
        check("malformed markers refused", accepted == 0, "\((meta["refused"] as! [Any]).count) texts")
        check("markers refused without the rows", (try? tok.spanTokens("Wait.\u{E003} Now.", tables: nil)) == nil, "")
        var bad = 0
        for item in meta["short"] as! [[String: Any]] {
            let got = try shortTextPrompt(item["text"] as! String, language: item["language"] as! String, tokenizer: tok, tables: tables)
            if got?.text != item["prompt"] as? String || got?.fillerToken != item["filler"] as? Int { bad += 1; print("   MISMATCH \(item) got \(String(describing: got))") }
        }
        check("short-text prompts", bad == 0, "\((meta["short"] as! [Any]).count) texts, \(bad) mismatched")
    case "--normalize":
        // the linked normalizer against upstream's Python wheel of the same version, every server language
        let gold = URL(fileURLWithPath: args[3])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
        guard let tables = config.text else { throw Zonos3Error.missing("config.json text") }
        let normalizer = TextNormalizer(), items = meta["normalize"] as! [[String: Any]]
        var bad = 0
        let t0 = Date()
        for item in items {
            let got = normalizer.normalize(item["text"] as! String, language: tables.language(item["language"] as! String)!.normalizer)
            if got != item["out"] as! String { bad += 1; print("   MISMATCH \(item["language"]!) \((item["text"] as! String).debugDescription)\n     want \(item["out"]!)\n     got  \(got)") }
        }
        check("normalizer (\(tables.languages.count) languages, \(items.count) texts)", bad == 0, "\(bad) mismatched, \(String(format: "%.0f", Date().timeIntervalSince(t0) * 1000)) ms; \(tables.languages.filter { TextNormalizer.supports($0.normalizer) }.count) codes have a grammar, \(Set(tables.languages.map(\.normalizer)).count) languages")
        print(String(format: "phys_footprint with every language used: %.0f MB", physGB().now * 1000))
    case "--short-replay":
        // upstream's laci-replay fixtures (servers/ggml/tests/fixtures/laci-replay), the short-text takes: same end, same frames
        let dir = URL(fileURLWithPath: args[3])
        guard let tables = config.text else { throw Zonos3Error.missing("config.json text") }
        for name in ["short_text_cut", "short_text_run_on"] {
            func load(_ kind: String) throws -> [String: Any] { try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("\(name).\(kind).json"))) as! [String: Any] }
            let trace = try load("trace"), want = try load("expected")
            let nCB = trace["n_codebooks"] as! Int, prefill = trace["n_prefill"] as! Int
            var end: Int? = nil, runOns = 0, clean = false
            for attempt in trace["attempts"] as! [[String: Any]] {
                var cut = ShortCut(tables: tables.shortText, fillerToken: trace["short_text"] as! Int, nCodebooks: nCB, codebookSize: 4096)
                let steps = attempt["steps"] as! [[NSNumber]], rows = attempt["codes"] as! [[NSNumber]]
                for k in rows.indices where cut.decided == nil {
                    if k > 0 && k <= steps.count { cut.observe(reading: steps[k - 1][0].intValue, frame: k) }  // step k reads for row k
                    let row = rows[k].map(\.int32Value)
                    cut.observe(row: row)
                }
                end = cut.end(eosFrame: nil)
                if case .runOn? = cut.decided { runOns += 1 } else { clean = true; break }
            }
            let wantEnd = want["end"] as! [Any]
            check(name, end.map { $0 + prefill } == (wantEnd[1] as! Int) && clean == (wantEnd[0] as! String == "short_text"),
                  "kept \(String(describing: end)) frames after \(runOns) run-ons, upstream ends \(wantEnd)")
        }
    case "--s2-prompt":
        // the Swift prompt builder against the oracle's rows (speaker embedding from the Swift encoder)
        let gold = URL(fileURLWithPath: args[3])
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
        let plan = meta["plan"] as! [String: Any]
        let tts = try Zonos3TTS(directory: ckpt)
        let emb = try tts.embedSpeaker(pcm44100: try npy(gold, "spk/pcm_44100").asArray(Float.self))
        let (prompt, _) = try tts.prompt(text: meta["text"] as! String, speakerEmbedding: emb)
        let wantIDs = try npy(gold, "lm/prompt_ids")
        let same = prompt.ids.shape == wantIDs.shape && (prompt.ids .== wantIDs).all().item(Bool.self)
        let condStart = plan["condition_token_start"] as! Int
        var cond: [Int: Int] = [:]
        for (i, v) in (plan["condition_values"] as! [Int]).enumerated() { cond[condStart + i] = v }
        check("prompt rows", same && prompt.conditionRows == cond && Array(prompt.speakerRows.keys) == [plan["speaker_row"] as! Int],
              "shape \(prompt.ids.shape) vs \(wantIDs.shape), condition rows \(prompt.conditionRows.sorted { $0.key < $1.key }), speaker row \(Array(prompt.speakerRows.keys))")
    case "--laci-probe":
        // AB-A-0288: the alignment probe's readout (heads (7,14)+(7,4) summed) against upstream zonos3_mlx on the oracle's
        // own rows, teacher-forced; and the word positions (Swift tokenizer byte ranges vs upstream character ranges)
        let root = URL(fileURLWithPath: args[3])
        let lm = try Zonos3LM(config: config)
        let tok = try SuperBPETokenizer(url: ckpt.appendingPathComponent("tokenizer.json"))
        let takes = try FileManager.default.contentsOfDirectory(atPath: root.path).filter { !$0.hasPrefix(".") }.sorted()
        var worstAbs: Float = 0, worstM = 0.0, worstPos = 0.0, rowsSeen = 0
        let cfg = WordTimingConfig()
        for take in takes {
            let gold = root.appendingPathComponent(take)
            let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: gold.appendingPathComponent("meta.json"))) as! [String: Any]
            var cond: [Int: Int] = [:]
            for (i, v) in (meta["condition_values"] as! [Int]).enumerated() { cond[(meta["condition_token_start"] as! Int) + i] = v }
            let prompt = PromptRows(ids: try npy(gold, "prompt_ids"), speakerRows: [meta["speaker_row"] as! Int: try npy(gold, "speaker_embedding")],
                                    conditionRows: cond, prefillFrames: meta["prefill"] as! Int,
                                    textStart: meta["text_start"] as! Int, textLength: meta["text_len"] as! Int)
            let rows = try npy(gold, "rows"), want = try npy(gold, "readout")
            let gen = try RowGenerator(lm: lm, prompt: prompt, maxTokens: rows.shape[0] + 1,
                                       probe: AlignProbe(heads: cfg.heads, textStart: prompt.textStart, textLength: prompt.textLength))
            gen.forcedRows = rows
            var got: [[Float]] = []
            for _ in 0..<rows.shape[0] { got.append(try gen.next().readout!) }
            let mine = MLXArray(got.flatMap { $0 }, [got.count, got[0].count])
            worstAbs = max(worstAbs, maxAbs(mine, want))
            let T = want.shape[1]
            let w = want.asArray(Float.self)
            for r in 0..<got.count {
                var a = 0.0, b = 0.0, c = 0.0, d = 0.0
                for t in 0..<T { a += Double(got[r][t]) * Double(t); b += Double(got[r][t]); c += Double(w[r * T + t]) * Double(t); d += Double(w[r * T + t]) }
                worstM = max(worstM, abs(a / b - c / d))
            }
            rowsSeen += got.count
            // word positions: Swift byte ranges vs upstream character ranges (ASCII lines: equal)
            let text = meta["text"] as! String
            let up = (meta["ranges"] as! [[Int]]).map { $0[0]..<$0[1] }
            let tokens = tok.encodeWithByteRanges(text)
            let mineWords = TimedWords(text: text, tokenBytes: [0..<0] + tokens.map(\.bytes) + [text.utf8.count..<text.utf8.count])
            let theirs = TimedWords(text: text, tokenBytes: up)
            for (x, y) in zip(mineWords.words, theirs.words) { worstPos = max(worstPos, abs(x.position - y.position)) }
            if mineWords.words.count != theirs.words.count { worstPos = .infinity }
        }
        // the centroid is the gated quantity (1 token ~ 4.5 rows); the per-entry bound allows the fp16-stored goldens and
        // the backbone's 6e-4 drift (S1) through two sharp heads
        check("probe readout (\(takes.count) takes, \(rowsSeen) rows, teacher-forced)", worstAbs < 5e-2 && worstM < 0.05,
              String(format: "max abs %.2e (of 2.0), worst centroid diff %.4f tokens", worstAbs, worstM))
        check("word positions vs upstream ranges", worstPos < 1e-9, String(format: "worst %.2e tokens", worstPos))
    case "--timings":
        // synthesize lines with word timings: <ckpt> <lines.tsv: id<TAB>text> <ref 44.1 kHz wav> <out dir> [--seeds 0,1,2] [--stream]
        guard args.count >= 6 else { err("--timings <checkpoint dir> <lines.tsv> <ref.wav> <out dir> [--seeds 0,1,2]"); exit(2) }
        let lines = try String(contentsOfFile: args[3], encoding: .utf8).split(separator: "\n").dropFirst().map { $0.split(separator: "\t", maxSplits: 1).map(String.init) }.filter { $0.count == 2 }
        let out = URL(fileURLWithPath: args[5]); try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        var seeds: [UInt64] = [0, 1, 2]
        if let i = args.firstIndex(of: "--seeds") { seeds = args[i + 1].split(separator: ",").map { UInt64($0)! } }
        let tts = try Zonos3TTS(directory: ckpt)
        let (samples, sr) = try WAV.read(URL(fileURLWithPath: args[4]))
        guard sr == 44100 else { err("reference must be 44.1 kHz"); exit(2) }
        let emb = try tts.embedSpeaker(pcm44100: samples)
        var manifest: [[String: Any]] = []
        for line in lines {
            for seed in seeds {
                var opt = SynthesisOptions(); opt.seed = seed; opt.wordTimings = WordTimingConfig()
                var offSeconds: Double? = nil
                if args.contains("--ab") {  // the same take without the probe first (same seed, same rows)
                    var plain = opt; plain.wordTimings = nil
                    offSeconds = try tts.synthesize(text: line[1], speakerEmbedding: emb, options: plain).totalSeconds
                }
                var streamed: [WordTiming] = [], chunks = 0, wordsAtChunk: [Int] = []
                // playback margin: a player starting at the first chunk reaches word w at first + w.start; its timing
                // arrived at `known` (wall clock) — margin = (first + start) - known, negative = too late
                let t0 = Date(); var firstWall: Double? = nil; var known: [Double] = []
                let r = try tts.synthesize(text: line[1], speakerEmbedding: emb, options: opt,
                                           onChunk: { _ in chunks += 1; if firstWall == nil { firstWall = Date().timeIntervalSince(t0) }; return true },
                                           onWords: { w in streamed += w; wordsAtChunk.append(chunks); known += w.map { _ in Date().timeIntervalSince(t0) } })
                let margins = zip(streamed, known).map { (firstWall ?? 0) + $0.start - $1 }
                let name = "\(line[0])_s\(seed)"
                try WAV.write(r.pcm, sampleRate: r.sampleRate, to: out.appendingPathComponent(name + ".wav"))
                let words = r.wordTimings ?? []
                let secs = Double(r.pcm.count) / Double(r.sampleRate)
                manifest.append(["name": name, "id": line[0], "seed": seed, "text": line[1], "audio_s": secs, "total_s": r.totalSeconds,
                                 "first_audio_s": r.firstAudioSeconds, "chunks": chunks, "playback_margin_min_s": margins.min() ?? 0,
                                 "playback_margins_s": margins, "total_s_without_timings": offSeconds as Any, "streamed_equal": streamed == words,
                                 "words": words.map { ["text": $0.text, "start": $0.start, "duration": $0.duration] }])
                print(String(format: "%@: %.2f s audio, %.1fx RT, %d words (streamed equal: %@)%@", name, secs, secs / r.totalSeconds, words.count, streamed == words ? "yes" : "NO",
                             offSeconds.map { String(format: ", without timings %.1fx RT (%.3f vs %.3f s)", secs / $0, $0, r.totalSeconds) } ?? ""))
            }
        }
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted]).write(to: out.appendingPathComponent("manifest.json"))
    case "--synth":
        guard args.count >= 5 else { err("--synth <checkpoint dir> <out.wav> <text> [--ref ref.wav] [--seed N] [--full] [--runs N]"); exit(2) }
        var ref: String? = nil, seed: UInt64 = 0, full = false, runs = 1, language: String? = nil, shortText = true
        var i = 5
        while i < args.count {
            switch args[i] {
            case "--ref": ref = args[i + 1]; i += 2
            case "--seed": seed = UInt64(args[i + 1])!; i += 2
            case "--runs": runs = Int(args[i + 1])!; i += 2
            case "--full": full = true; i += 1
            case "--language": language = args[i + 1]; i += 2
            case "--no-short": shortText = false; i += 1
            default: err("unknown option \(args[i])"); exit(2)
            }
        }
        let t0 = Date()
        let tts = try Zonos3TTS(directory: ckpt, fullDecoder: full)
        err(String(format: "loaded in %.2f s", Date().timeIntervalSince(t0)))
        var emb: [Float]? = nil
        if let ref {
            let (samples, sr) = try WAV.read(URL(fileURLWithPath: ref))
            guard sr == 44100 else { err("reference must be 44.1 kHz mono WAV in this CLI (got \(sr) Hz)"); exit(2) }
            let t1 = Date()
            emb = try tts.embedSpeaker(pcm44100: samples)
            err(String(format: "speaker embedding in %.2f s", Date().timeIntervalSince(t1)))
        }
        for run in 0..<runs {
            var opt = SynthesisOptions(); opt.seed = seed + UInt64(run); opt.language = language; opt.shortText = shortText
            let r = try tts.synthesize(text: args[4], speakerEmbedding: emb, options: opt)
            let secs = Double(r.pcm.count) / Double(r.sampleRate)
            print(String(format: "run %d seed %llu: %.2f s audio, %d rows, eos %@, first audio %.3f s, total %.3f s (%.1fx real time)%@",
                         run, opt.seed, secs, r.generatedRows, r.eosFrame.map(String.init) ?? "none", r.firstAudioSeconds, r.totalSeconds, secs / r.totalSeconds, (r.hitFrameLimit ? " HIT FRAME LIMIT" : "") + (r.shortText.map { " short text: \($0)" } ?? "")))
            let out = runs == 1 ? args[3] : args[3].replacingOccurrences(of: ".wav", with: "_\(run).wav")
            try WAV.write(r.pcm, sampleRate: r.sampleRate, to: URL(fileURLWithPath: out))
        }
    default:
        err("unknown mode \(mode)"); exit(2)
    }
} catch {
    err("error: \(error)"); exit(1)
}
exit(failed ? 1 : 0)
