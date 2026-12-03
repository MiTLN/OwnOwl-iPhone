// On-device document search (local RAG). Import a PDF/txt, split into chunks, embed them with Apple's
// NaturalLanguage framework (no network, no key), and retrieve the most relevant chunks for a question.
// Falls back to keyword overlap when the language has no sentence embedding.
import Foundation
import NaturalLanguage
import PDFKit

struct DocChunk: Codable { let text: String; let vec: [Float] }
struct IndexedDoc: Codable, Identifiable {
    let id: String; let name: String; let date: Date; let chunks: [DocChunk]
    var chat: String? = nil          // the chat this file was attached in (nil = added from Settings = shared library)
}

enum DocStore {
    static func embedding(for text: String) -> NLEmbedding? {
        let r = NLLanguageRecognizer(); r.processString(String(text.prefix(400)))
        let lang = r.dominantLanguage ?? .english
        return NLEmbedding.sentenceEmbedding(for: lang) ?? NLEmbedding.sentenceEmbedding(for: .english)
    }
    static func embed(_ s: String, _ emb: NLEmbedding?) -> [Float] {
        guard let emb, let v = emb.vector(for: s) else { return [] }
        return v.map { Float($0) }
    }
    static func extractText(from url: URL) -> String {
        if url.pathExtension.lowercased() == "pdf", let pdf = PDFDocument(url: url) {
            return (0 ..< pdf.pageCount).compactMap { pdf.page(at: $0)?.string }.joined(separator: "\n")
        }
        return (try? String(contentsOf: url, encoding: .utf8)) ?? ""
    }
    /// Pack paragraphs into ~`size`-character chunks.
    static func chunk(_ text: String, size: Int = 700) -> [String] {
        let paras = text.components(separatedBy: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        var chunks: [String] = []; var cur = ""
        for p in paras {
            if cur.count + p.count > size, !cur.isEmpty { chunks.append(cur); cur = "" }
            cur += (cur.isEmpty ? "" : "\n") + p
            if cur.count >= size { chunks.append(cur); cur = "" }
        }
        if !cur.isEmpty { chunks.append(cur) }
        return chunks
    }
    static func index(url: URL, id: String, name: String, chat: String? = nil) -> IndexedDoc {
        let text = extractText(from: url)
        let parts = Array(chunk(text).prefix(400))         // cap very large docs
        let emb = embedding(for: text)
        let chunks = parts.map { DocChunk(text: $0, vec: embed($0, emb)) }
        return IndexedDoc(id: id, name: name, date: Date(), chunks: chunks, chat: chat)
    }
    static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        for i in 0 ..< a.count { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
        return na > 0 && nb > 0 ? dot / (na.squareRoot() * nb.squareRoot()) : 0
    }
    static func keywordScore(_ q: String, _ t: String) -> Float {
        let qs = Set(q.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count > 2 })
        guard !qs.isEmpty else { return 0 }
        let tl = t.lowercased()
        return Float(qs.filter { tl.contains($0) }.count) / Float(qs.count)
    }
    /// Top-K chunks across the given docs for a query, but only ones that are ACTUALLY about the question.
    /// Measured on a real document (NLEmbedding cosine of the best chunk): questions about it scored 0.33–0.50,
    /// unrelated chit-chat 0.18–0.31. The default bar 0.32 sits between the two groups; 0.42 (my earlier choice)
    /// rejected 5 of 6 genuine document questions. Pass a lower `minScore` to force a recall. Also returns the
    /// best score seen, so it can be logged and the bar tuned from real use instead of guessed.
    static func retrieve(_ query: String, docs: [IndexedDoc], k: Int = 3, minScore: Float = 0.32)
        -> (hits: [(doc: String, text: String)], best: Float) {
        let qv = embed(query, embedding(for: query))
        let haveEmb = !qv.isEmpty
        var scored: [(Float, String, String)] = []
        for d in docs {
            for c in d.chunks {
                let s = (haveEmb && !c.vec.isEmpty) ? cosine(qv, c.vec) : keywordScore(query, c.text)
                scored.append((s, d.name, c.text))
            }
        }
        let bar = haveEmb ? minScore : max(0.34, minScore)   // keyword fraction needs a real overlap too
        let top = scored.sorted { $0.0 > $1.0 }
        return (top.prefix(k).filter { $0.0 >= bar }.map { (doc: $0.1, text: $0.2) }, top.first?.0 ?? 0)
    }
}
