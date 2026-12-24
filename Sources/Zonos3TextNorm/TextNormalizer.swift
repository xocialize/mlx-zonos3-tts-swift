// TextNormalizer.swift — written text to its spoken form ("$5.32" -> "five dollars thirty two cents") with Zyphra's
// zyphra-textnorm (Rust ports of the NeMo grammars) through its C ABI. A port of zonos3/tokenizer/textnorm.py @ afa8e4b.
import CZyphraTextNorm
import Foundation

/// Thread-safe: the library's calls are, and it memoizes inside.
public final class TextNormalizer: @unchecked Sendable {
    private let handle: OpaquePointer

    public init() { handle = zyphra_textnorm_new(nil, 0) }
    deinit { zyphra_textnorm_delete(handle) }

    /// The spoken form of `text` in a grammar language (`TextTables.Language.normalizer`). Pronunciation groups and the
    /// pause / start markers stay as typed; a sentence the grammars cannot read stays as written.
    public func normalize(_ text: String, language: String) -> String {
        // the pause / start markers go through as one-character pronunciation groups, which the library keeps verbatim
        var wrapped = String.UnicodeScalarView()
        for u in Self.collapseLineBreaks(text).unicodeScalars {
            if Self.isMarker(u) { wrapped.append("\u{E000}"); wrapped.append(u); wrapped.append("\u{E001}") } else { wrapped.append(u) }
        }
        var input = String(wrapped)
        let out = input.withUTF8 { t in
            t.withMemoryRebound(to: CChar.self) { zyphra_textnorm_normalize(handle, $0.baseAddress, $0.count, language, language.utf8.count) }
        }
        let s = Array(Self.take(out).unicodeScalars)
        var unwrapped = String.UnicodeScalarView(), i = 0
        while i < s.count {
            if s[i] == "\u{E000}", i + 2 < s.count, Self.isMarker(s[i + 1]), s[i + 2] == "\u{E001}" { unwrapped.append(s[i + 1]); i += 3 }
            else { unwrapped.append(s[i]); i += 1 }
        }
        return String(unwrapped)
    }

    public static func supports(_ language: String) -> Bool { zyphra_textnorm_supported(language, language.utf8.count) != 0 }

    /// One space for every whitespace run that contains a line break or tab.
    public static func collapseLineBreaks(_ text: String) -> String {
        var text = text
        return take(text.withUTF8 { t in t.withMemoryRebound(to: CChar.self) { zyphra_textnorm_collapse_line_breaks($0.baseAddress, $0.count) } })
    }

    private static func isMarker(_ u: Unicode.Scalar) -> Bool { (0xE002...0xE00A).contains(u.value) }
    private static func take(_ p: UnsafeMutablePointer<CChar>?) -> String {
        guard let p else { return "" }
        defer { zyphra_textnorm_free(p) }
        return String(cString: p)
    }
}
