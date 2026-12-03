// Chat memory on the phone, kept like a git repository:
//   memory/objects/<sha256>.json  immutable snapshot of a dialog (messages + parent snapshot), named by its hash
//   memory/index.json             one entry per chat: title, dates, model, head snapshot (like a branch ref)
//   memory/log.jsonl              append-only history of every commit, title change and deletion
import CryptoKit
import Foundation

struct Msg: Identifiable, Codable, Equatable {
    var id = UUID()
    let role: String
    var text: String
    var date = Date()
    var perLine: Bool? = nil     // shown one sentence per line (answers paced by sentence); display only
    var attach: String? = nil    // text recognized from an attached image (OCR); sent to the model as context
}

struct ChatMeta: Identifiable, Codable, Equatable {
    var id: String
    var title: String
    var titleByModel: Bool
    var model: String
    var created: Date
    var updated: Date
    var head: String
    var objects: [String]
    var preview: String
    var previewFromUser: Bool
    var count: Int
}

private struct Snapshot: Codable {
    let chat: String
    let parent: String?
    let model: String
    let date: Date
    let messages: [Msg]
}

final class MemoryStore {
    let root: URL
    private let objects: URL
    private let indexURL: URL
    private let logURL: URL
    private let enc: JSONEncoder = { let e = JSONEncoder(); e.dateEncodingStrategy = .iso8601; e.outputFormatting = [.sortedKeys]; return e }()
    private let dec: JSONDecoder = { let d = JSONDecoder(); d.dateDecodingStrategy = .iso8601; return d }()

    init(root: URL) {
        self.root = root
        objects = root.appendingPathComponent("objects")
        indexURL = root.appendingPathComponent("index.json")
        logURL = root.appendingPathComponent("log.jsonl")
        try? FileManager.default.createDirectory(at: objects, withIntermediateDirectories: true)
    }

    func loadIndex() -> [ChatMeta] {
        guard let d = try? Data(contentsOf: indexURL), let v = try? dec.decode([ChatMeta].self, from: d) else { return [] }
        return v.sorted { $0.updated > $1.updated }
    }

    private func saveIndex(_ idx: [ChatMeta]) {
        if let d = try? enc.encode(idx) { try? d.write(to: indexURL, options: .atomic) }
    }

    func log(_ rec: [String: Any]) {
        var r = rec; r["t"] = ISO8601DateFormatter().string(from: Date())
        guard var d = try? JSONSerialization.data(withJSONObject: r, options: [.sortedKeys]) else { return }
        d.append(10)
        if !FileManager.default.fileExists(atPath: logURL.path) { FileManager.default.createFile(atPath: logURL.path, contents: nil) }
        if let h = try? FileHandle(forWritingTo: logURL) { h.seekToEndOfFile(); h.write(d); try? h.close() }
    }

    func messages(of meta: ChatMeta) -> [Msg] {
        let u = objects.appendingPathComponent(meta.head + ".json")
        guard let d = try? Data(contentsOf: u), let s = try? dec.decode(Snapshot.self, from: d) else { return [] }
        return s.messages
    }

    /// New immutable snapshot of the chat; the index entry moves to it (like a commit on a branch).
    @discardableResult
    func commit(chat id: String, model: String, messages: [Msg], fallbackTitle: String) -> ChatMeta {
        var idx = loadIndex()
        let old = idx.first { $0.id == id }
        let snap = Snapshot(chat: id, parent: old?.head, model: model, date: Date(), messages: messages)
        let data = (try? enc.encode(snap)) ?? Data()
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        try? data.write(to: objects.appendingPathComponent(hash + ".json"), options: .atomic)
        let last = messages.last
        var meta = old ?? ChatMeta(id: id, title: fallbackTitle, titleByModel: false, model: model, created: Date(),
                                   updated: Date(), head: hash, objects: [], preview: "", previewFromUser: false, count: 0)
        meta.updated = Date(); meta.head = hash; meta.model = model
        if !meta.objects.contains(hash) { meta.objects.append(hash) }
        meta.preview = String((last?.text ?? "").prefix(200)); meta.previewFromUser = last?.role == "user"
        meta.count = messages.count
        idx.removeAll { $0.id == id }; idx.append(meta)
        saveIndex(idx)
        log(["op": "commit", "chat": id, "head": hash, "parent": old?.head ?? NSNull(), "messages": messages.count])
        return meta
    }

    func setTitle(chat id: String, title: String) -> ChatMeta? {
        var idx = loadIndex()
        guard let i = idx.firstIndex(where: { $0.id == id }) else { return nil }
        idx[i].title = title; idx[i].titleByModel = true
        saveIndex(idx)
        log(["op": "title", "chat": id, "title": title])
        return idx[i]
    }

    /// Removes the chat and all its snapshots for good (deletion is not kept in history beyond the fact of it).
    func delete(chat id: String) {
        var idx = loadIndex()
        guard let m = idx.first(where: { $0.id == id }) else { return }
        for o in m.objects { try? FileManager.default.removeItem(at: objects.appendingPathComponent(o + ".json")) }
        idx.removeAll { $0.id == id }
        saveIndex(idx)
        log(["op": "delete", "chat": id])
    }

    /// Plain-text search over titles and full dialog text.
    func search(_ q: String, in idx: [ChatMeta]) -> [ChatMeta] {
        let words = q.lowercased().split(separator: " ").map(String.init)
        guard !words.isEmpty else { return idx }
        return idx.filter { m in
            let hay = (m.title + " " + messages(of: m).map(\.text).joined(separator: " ")).lowercased()
            return words.allSatisfy { hay.contains($0) }
        }
    }

    /// One zip of the whole memory folder (system zip via file coordination).
    func exportArchive() -> URL? {
        var out: URL?
        var err: NSError?
        NSFileCoordinator().coordinate(readingItemAt: root, options: .forUploading, error: &err) { zip in
            let stamp = ISO8601DateFormatter().string(from: Date()).prefix(10)
            let dst = FileManager.default.temporaryDirectory.appendingPathComponent("chat-memory-\(stamp).zip")
            try? FileManager.default.removeItem(at: dst)
            if (try? FileManager.default.copyItem(at: zip, to: dst)) != nil { out = dst }
        }
        return out
    }

    var sizeBytes: Int64 {
        let e = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.fileSizeKey])
        var n: Int64 = 0
        while let u = e?.nextObject() as? URL { n += Int64((try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
        return n
    }
}
