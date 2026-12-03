// Models on the phone: the catalog, downloads from Hugging Face and removal.
// Downloads run in a background URLSession, so they go on while the app is in the background or suspended.
// Files land in Documents/<id>.download/; when every file is there with the expected size the folder is
// renamed to Documents/<id>, so the app never sees a half-downloaded model.
import Foundation
import SwiftUI

struct CatalogModel: Identifiable {
    let id: String, repo: String, sizeGB: Double
    var name: String { ChatVM.name(id) }
    var note: String {
        switch id {
        case "gemma": return tr("Many languages, the smartest; slower (about 3 words/s on iPhone 13 Pro)",
                                "Много языков, самая умная; медленнее (около 3 слов/с на iPhone 13 Pro)")
        case "giga": return tr("Russian and English, fast (about 7 words/s)", "Русский и английский, быстрая (около 7 слов/с)")
        default: return tr("English only, the fastest (about 12 words/s)", "Только английский, самая быстрая (около 12 слов/с)")
        }
    }
}

enum Catalog {
    static let models: [CatalogModel] = [
        CatalogModel(id: "gemma", repo: "MihhailTLN/ownowl-gemma4-26b-a4b", sizeGB: 14.4),
        CatalogModel(id: "giga", repo: "MihhailTLN/ownowl-gigachat3.1", sizeGB: 6.1),
        CatalogModel(id: "ling", repo: "MihhailTLN/ownowl-ling-mini-2.0", sizeGB: 9.2),
    ]
    static func model(_ id: String) -> CatalogModel? { models.first { $0.id == id } }
}

struct Manifest: Codable { var repo: String; var files: [String: Int64] }   // path -> size

final class ModelDownloader: NSObject, ObservableObject, URLSessionDownloadDelegate, @unchecked Sendable {
    static let shared = ModelDownloader()
    static let sessionID = "ownowl.models"

    @Published var progress: [String: Double] = [:]    // model id -> 0...1 while downloading or paused
    @Published var bytes: [String: (done: Int64, total: Int64)] = [:]
    @Published var active: Set<String> = []            // ids with running tasks
    @Published var failed: [String: String] = [:]      // id -> message (paused, can continue)
    var onInstalled: ((String) -> Void)?
    var backgroundDone: (() -> Void)?

    private let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    private let lock = NSLock()
    private var manifests: [String: Manifest] = [:]
    private var written: [Int: Int64] = [:]             // task id -> bytes written so far
    private var taskModel: [Int: String] = [:]
    private var lastPublish = Date.distantPast
    private lazy var session: URLSession = {
        let c = URLSessionConfiguration.background(withIdentifier: Self.sessionID)
        c.isDiscretionary = false; c.sessionSendsLaunchEvents = true; c.allowsCellularAccess = true
        return URLSession(configuration: c, delegate: self, delegateQueue: nil)
    }()

    override init() {
        super.init()
        restore()
    }

    func staging(_ id: String) -> URL { docs.appendingPathComponent(id + ".download") }
    func installed(_ id: String) -> Bool { FileManager.default.fileExists(atPath: docs.appendingPathComponent("\(id)/config.json").path) }
    var freeBytes: Int64 {
        (try? docs.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]).volumeAvailableCapacityForImportantUsage).flatMap { $0 } ?? 0
    }

    private func fileSize(_ u: URL) -> Int64 { (try? FileManager.default.attributesOfItem(atPath: u.path)[.size] as? Int64) ?? -1 }

    /// Bytes of the model's files already complete on disk.
    private func doneBytes(_ id: String, _ m: Manifest) -> Int64 {
        m.files.reduce(0) { $0 + (fileSize(staging(id).appendingPathComponent($1.key)) == $1.value ? $1.value : 0) }
    }

    /// After a relaunch: pick up running tasks and paused downloads.
    private func restore() {
        for c in Catalog.models {
            let mu = staging(c.id).appendingPathComponent("manifest.json")
            guard let d = try? Data(contentsOf: mu), let m = try? JSONDecoder().decode(Manifest.self, from: d) else { continue }
            manifests[c.id] = m
            let total = m.files.values.reduce(0, +), done = doneBytes(c.id, m)
            bytes[c.id] = (done, total); progress[c.id] = Double(done) / Double(max(1, total))
        }
        session.getAllTasks { tasks in
            var ids = Set<String>()
            for t in tasks {
                guard let desc = t.taskDescription, let id = desc.split(separator: "|").first.map(String.init) else { continue }
                ids.insert(id); self.lock.lock(); self.taskModel[t.taskIdentifier] = id; self.lock.unlock()
            }
            DispatchQueue.main.async {
                self.active = ids
                for id in self.manifests.keys where !ids.contains(id) && !self.installed(id) {
                    self.failed[id] = tr("Paused", "Пауза")
                }
            }
        }
    }

    // MARK: start / continue / cancel

    /// Reads the repository's file list, checks free space and queues every file not yet on the phone.
    func start(_ c: CatalogModel) async throws {
        await MainActor.run { failed[c.id] = nil; active.insert(c.id) }
        do {
            var m = manifests[c.id]
            if m == nil {
                let url = URL(string: "https://huggingface.co/api/models/\(c.repo)/tree/main?recursive=true")!
                let (d, resp) = try await URLSession.shared.data(from: url)
                guard (resp as? HTTPURLResponse)?.statusCode == 200,
                      let list = try JSONSerialization.jsonObject(with: d) as? [[String: Any]] else {
                    throw NSError(domain: "ownowl", code: 1, userInfo: [NSLocalizedDescriptionKey: tr("Could not read the model list from Hugging Face", "Не удалось получить список файлов с Hugging Face")])
                }
                var files: [String: Int64] = [:]
                for f in list where (f["type"] as? String) == "file" {
                    let p = f["path"] as! String
                    if p == "README.md" || p.hasPrefix(".") { continue }
                    files[p] = (f["size"] as? NSNumber)?.int64Value ?? 0
                }
                m = Manifest(repo: c.repo, files: files)
                try FileManager.default.createDirectory(at: staging(c.id), withIntermediateDirectories: true)
                try JSONEncoder().encode(m!).write(to: staging(c.id).appendingPathComponent("manifest.json"))
                lock.lock(); manifests[c.id] = m; lock.unlock()
            }
            let total = m!.files.values.reduce(0, +), done = doneBytes(c.id, m!)
            let need = total - done
            if need > freeBytes - 300_000_000 {
                throw NSError(domain: "ownowl", code: 2, userInfo: [NSLocalizedDescriptionKey: String(format: tr("Not enough space: needs %.1f GB, free %.1f GB", "Не хватает места: нужно %.1f ГБ, свободно %.1f ГБ"), Double(need) / 1e9, Double(freeBytes) / 1e9)])
            }
            await MainActor.run { bytes[c.id] = (done, total); progress[c.id] = Double(done) / Double(max(1, total)) }
            let running = await session.allTasks.compactMap { $0.taskDescription }
            for (p, size) in m!.files where fileSize(staging(c.id).appendingPathComponent(p)) != size {
                let desc = "\(c.id)|\(p)"
                if running.contains(desc) { continue }
                let t = session.downloadTask(with: URL(string: "https://huggingface.co/\(c.repo)/resolve/main/\(p)")!)
                t.taskDescription = desc
                lock.lock(); taskModel[t.taskIdentifier] = c.id; lock.unlock()
                t.resume()
            }
            if need == 0 { finishIfComplete(c.id) }
        } catch {
            await MainActor.run { active.remove(c.id); failed[c.id] = error.localizedDescription }
        }
    }

    /// Stops the download and deletes what was downloaded so far.
    func cancel(_ id: String) {
        session.getAllTasks { tasks in
            for t in tasks where t.taskDescription?.hasPrefix(id + "|") == true { t.cancel() }
            self.lock.lock(); self.manifests[id] = nil; self.lock.unlock()
            try? FileManager.default.removeItem(at: self.staging(id))
            DispatchQueue.main.async {
                self.active.remove(id); self.failed[id] = nil; self.progress[id] = nil; self.bytes[id] = nil
            }
        }
    }

    private func finishIfComplete(_ id: String) {
        lock.lock(); let m = manifests[id]; lock.unlock()
        guard let m, doneBytes(id, m) == m.files.values.reduce(0, +) else { return }
        let dst = docs.appendingPathComponent(id)
        try? FileManager.default.removeItem(at: staging(id).appendingPathComponent("manifest.json"))
        try? FileManager.default.removeItem(at: dst)
        do { try FileManager.default.moveItem(at: staging(id), to: dst) } catch { return }
        lock.lock(); manifests[id] = nil; lock.unlock()
        DispatchQueue.main.async {
            self.active.remove(id); self.progress[id] = nil; self.bytes[id] = nil; self.failed[id] = nil
            self.onInstalled?(id)
        }
    }

    // MARK: URLSession delegate

    func urlSession(_ s: URLSession, downloadTask t: URLSessionDownloadTask, didWriteData: Int64, totalBytesWritten w: Int64, totalBytesExpectedToWrite: Int64) {
        lock.lock()
        written[t.taskIdentifier] = w
        let id = taskModel[t.taskIdentifier] ?? t.taskDescription?.split(separator: "|").first.map(String.init)
        let now = Date(), due = now.timeIntervalSince(lastPublish) > 0.5
        if due { lastPublish = now }
        let m = id.flatMap { manifests[$0] }
        let inflight = written.filter { taskModel[$0.key] == id }.values.reduce(0, +)
        lock.unlock()
        guard due, let id, let m else { return }
        let total = m.files.values.reduce(0, +)
        let done = min(total, doneBytes(id, m) + inflight)
        DispatchQueue.main.async { self.bytes[id] = (done, total); self.progress[id] = Double(done) / Double(max(1, total)) }
    }

    func urlSession(_ s: URLSession, downloadTask t: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let desc = t.taskDescription, let bar = desc.firstIndex(of: "|") else { return }
        let id = String(desc[..<bar]), path = String(desc[desc.index(after: bar)...])
        guard (t.response as? HTTPURLResponse)?.statusCode == 200 else { return }
        let dst = staging(id).appendingPathComponent(path)
        try? FileManager.default.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: dst)
        try? FileManager.default.moveItem(at: location, to: dst)
        lock.lock(); written[t.taskIdentifier] = nil; lock.unlock()
    }

    func urlSession(_ s: URLSession, task t: URLSessionTask, didCompleteWithError error: Error?) {
        guard let desc = t.taskDescription, let id = desc.split(separator: "|").first.map(String.init) else { return }
        lock.lock(); written[t.taskIdentifier] = nil; taskModel[t.taskIdentifier] = nil; lock.unlock()
        if let error = error as NSError? {
            if error.code == NSURLErrorCancelled { return }
            if let rd = error.userInfo[NSURLSessionDownloadTaskResumeData] as? Data {   // network drop: continue where it stopped
                let nt = session.downloadTask(withResumeData: rd)
                nt.taskDescription = desc
                lock.lock(); taskModel[nt.taskIdentifier] = id; lock.unlock()
                nt.resume(); return
            }
            DispatchQueue.main.async { self.failed[id] = error.localizedDescription }
        } else if let code = (t.response as? HTTPURLResponse)?.statusCode, code != 200 {
            DispatchQueue.main.async { self.failed[id] = "HTTP \(code)" }
        }
        session.getAllTasks { tasks in
            let left = tasks.contains { $0.taskDescription?.hasPrefix(id + "|") == true && $0.state != .completed }
            if !left {
                self.finishIfComplete(id)
                DispatchQueue.main.async {
                    if !self.installed(id) { self.active.remove(id); if self.failed[id] == nil { self.failed[id] = tr("Paused", "Пауза") } }
                }
            }
        }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        DispatchQueue.main.async { self.backgroundDone?(); self.backgroundDone = nil }
    }
}

/// Lets iOS wake the app when background downloads finish.
final class AppDelegate: NSObject, UIApplicationDelegate {
    func application(_ application: UIApplication, handleEventsForBackgroundURLSession identifier: String,
                     completionHandler: @escaping () -> Void) {
        ModelDownloader.shared.backgroundDone = completionHandler
    }
}
