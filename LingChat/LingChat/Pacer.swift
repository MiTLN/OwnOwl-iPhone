// Showing a slow answer sentence by sentence: where the last finished sentence ends in the text so far.
// A sentence ends at . ! ? … (with closing quotes or brackets) followed by a space, or at a line break.
// Not an end: "т.е.", "e.g.", "3.5", "1. " at the start of a list item; inside a ``` code block only line breaks count.
import Foundation

enum Pacer {
    private static let enders: Set<Character> = [".", "!", "?", "…"]
    private static let closers: Set<Character> = ["\"", "»", "”", "'", ")", "]", "*"]
    private static let abbrev: Set<String> = ["т", "е", "г", "гг", "др", "пр", "см", "напр", "тыс", "млн", "млрд", "руб", "стр", "им", "ул", "д",
                                              "e", "g", "i", "mr", "mrs", "ms", "dr", "vs", "etc", "st", "no", "fig"]

    /// Character count of the text up to and including the last finished sentence after `from`, or nil.
    static func sentenceEnd(_ text: String, from: Int) -> Int? { ends(text).last { $0 > from } }

    /// For display: every sentence on its own line (the space after a sentence becomes a line break).
    static func oneSentencePerLine(_ text: String) -> String {
        var c = Array(text)
        for e in ends(text) where e < c.count && c[e] == " " && (e == 0 || c[e - 1] != "\n") { c[e] = "\n" }
        return String(c)
    }

    /// Positions right after each finished sentence (before the following space or after the line break).
    static func ends(_ text: String) -> [Int] {
        let c = Array(text)
        var inCode = false, out: [Int] = [], i = 0
        var lineStart = 0
        while i < c.count {
            if c[i] == "`", i + 2 < c.count, c[i + 1] == "`", c[i + 2] == "`" { inCode.toggle(); i += 3; continue }
            if c[i] == "\n" {
                out.append(i + 1)
                lineStart = i + 1; i += 1; continue
            }
            if !inCode, enders.contains(c[i]) {
                var j = i + 1
                while j < c.count, enders.contains(c[j]) || closers.contains(c[j]) { j += 1 }
                if j < c.count, c[j] == " " || c[j] == "\n", !notAnEnd(c, at: i, lineStart: lineStart) { out.append(j) }
                i = j; continue
            }
            i += 1
        }
        return out
    }

    private static func notAnEnd(_ c: [Character], at i: Int, lineStart: Int) -> Bool {
        guard c[i] == "." else { return false }
        var k = i - 1, word = ""
        while k >= 0, c[k].isLetter || c[k].isNumber { word = String(c[k]) + word; k -= 1 }
        if word.isEmpty { return false }
        if word.allSatisfy(\.isNumber) && k < lineStart { return true }            // "1. " list item
        if word.allSatisfy(\.isNumber) && i + 1 < c.count && c[i + 1].isNumber { return true }
        return abbrev.contains(word.lowercased())
    }

    /// For a sentence that runs too long: the last comma, semicolon, colon or dash after `from`, else the last space.
    static func softEnd(_ text: String, from: Int) -> Int? {
        let c = Array(text)
        guard c.count > from else { return nil }
        var space: Int? = nil
        for i in stride(from: c.count - 1, to: from, by: -1) {
            if c[i] == " " {
                if i > 0, [",", ";", ":", "—", "–"].contains(c[i - 1]) { return i + 1 }
                if space == nil { space = i + 1 }
            }
        }
        return space
    }
}
