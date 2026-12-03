import SwiftUI

@main
struct LingChatApp: App {
    @UIApplicationDelegateAdaptor(AppDelegate.self) var appDelegate
    @StateObject var vm = ChatVM()
    var body: some Scene {
        WindowGroup { RootView().environmentObject(vm) }
    }
}

/// Thread-safe stop flag for the running answer.
final class StopFlag: @unchecked Sendable {
    private let l = NSLock(); private var v = false
    func set(_ x: Bool) { l.lock(); v = x; l.unlock() }
    var isSet: Bool { l.lock(); defer { l.unlock() }; return v }
}

@MainActor
final class ChatVM: ObservableObject {
    // language of the interface and of the model's instructions (English by default)
    @Published var lang = UserDefaults.standard.string(forKey: "lang") ?? "en" {
        didSet {
            save("lang", lang)
            status = rt != nil ? tr("\(Self.name(current)) ready", "\(Self.name(current)) готова")
                               : tr("loading \(Self.name(current))…", "загрузка \(Self.name(current))…")
        }
    }
    // chats
    @Published var chats: [ChatMeta] = []
    @Published var chatId: String?
    @Published var msgs: [Msg] = []
    @Published var path: [String] = []          // navigation: ["chat"] while a chat is open
    @Published var showSettings = false
    @Published var showModels = false            // the models screen as a sheet (first launch, no model yet)
    let downloader = ModelDownloader.shared
    // model
    @Published var rt: LingRuntime?
    @Published var models: [String] = []
    @Published var current = ""
    @Published var status = tr("loading the model…", "загрузка модели…")
    @Published var busy = false                  // generating an answer
    @Published var typing = false                // answer started, no text yet
    @Published var genPhase = ""                 // header stage: "thinking" -> "typing"
    @Published var testing = false               // speed test running (Settings → Speed test)
    @Published var speed = ""
    @Published var log = ""
    private var pendingRun = false
    // background: iOS gives a backgrounded app no GPU, so an answer can't keep generating off-screen.
    // Instead we stop cleanly, save what's written, and unload the model from RAM; on return we reload it.
    private var wantLoaded = true                // the model should be in RAM while the app is on screen
    private var loadingNow = false               // a load is in flight (guards a double reload)
    private var bgTask: UIBackgroundTaskIdentifier = .invalid
    private var unloadWork: DispatchWorkItem?    // pending "unload from RAM" if we don't come back
    private let unloadDelay = 60.0               // sec in the background before the model leaves RAM
    nonisolated let stop = StopFlag()
    nonisolated let bgStop = StopFlag()          // titles / facts in the background give way to a new question
    // persona: who the assistant is and how to address the user (settings, applies to every chat)
    @Published var aiName = UserDefaults.standard.string(forKey: "aiName") ?? "" { didSet { save("aiName", aiName) } }
    @Published var aiGender = UserDefaults.standard.string(forKey: "aiGender") ?? "" { didSet { save("aiGender", aiGender) } }
    @Published var aiStyle = UserDefaults.standard.string(forKey: "aiStyle") ?? "" { didSet { save("aiStyle", aiStyle) } }
    @Published var userName = UserDefaults.standard.string(forKey: "userName") ?? "" { didSet { save("userName", userName) } }
    @Published var userGender = UserDefaults.standard.string(forKey: "userGender") ?? "" { didSet { save("userGender", userGender) } }
    // memory, stages 2–3
    @Published var facts: [Fact] = []
    @Published var factNotice: String?           // chat id where new facts were just proposed
    @Published var learnFacts = UserDefaults.standard.object(forKey: "learnFacts") as? Bool ?? true { didSet { UserDefaults.standard.set(learnFacts, forKey: "learnFacts") } }
    @Published var useMemory = UserDefaults.standard.object(forKey: "useMemory") as? Bool ?? true { didSet { UserDefaults.standard.set(useMemory, forKey: "useMemory") } }
    @Published var lastMemoryUse = ""            // what was added to the latest question, for the chat header
    private func save(_ k: String, _ v: String) { UserDefaults.standard.set(v, forKey: k) }

    var proposedFacts: [Fact] { facts.filter { $0.status == "proposed" } }
    var confirmedFacts: [Fact] { facts.filter { $0.status == "confirmed" } }

    var displayName: String {
        let n = aiName.trimmingCharacters(in: .whitespaces)
        return n.isEmpty ? Self.name(current) : n
    }

    /// The chat template's `system` message (below Sber's developer instruction in priority).
    var systemPrompt: String? {
        let ru = Lang.ru
        // the app language is also the main language of the conversation
        var parts: [String] = [ru ? "Всегда отвечай по-русски, даже если пользователь пишет на другом языке, пока он сам явно не попросит отвечать на другом языке."
                                  : "Always answer in English, even if the user writes in another language, unless the user explicitly asks you to answer in another language."]
        let n = aiName.trimmingCharacters(in: .whitespaces)
        if !n.isEmpty { parts.append(ru ? "Тебя зовут \(n). Если спросят, как тебя зовут или кто ты, отвечай, что ты \(n)."
                                        : "Your name is \(n). If asked your name or who you are, say that you are \(n).") }
        if aiGender == "f" { parts.append(ru ? "Ты девушка: всегда говори о себе в женском роде (например, «я рада», «я поняла», «я подумала»)."
                                             : "You are a woman: always speak about yourself in the feminine form (in Russian, for example, «я рада», «я поняла»).") }
        if aiGender == "m" { parts.append(ru ? "Ты мужчина: всегда говори о себе в мужском роде (например, «я рад», «я понял», «я подумал»)."
                                             : "You are a man: always speak about yourself in the masculine form (in Russian, for example, «я рад», «я понял»).") }
        let st = aiStyle.trimmingCharacters(in: .whitespacesAndNewlines)
        if !st.isEmpty { parts.append((ru ? "Твой характер и стиль общения: " : "Your personality and style: ") + st) }
        let u = userName.trimmingCharacters(in: .whitespaces)
        if !u.isEmpty { parts.append(ru ? "Собеседника зовут \(u)." : "The user's name is \(u).") }
        if userGender == "f" { parts.append(ru ? "Собеседник — женщина, обращайся к ней в женском роде." : "The user is a woman; address her in the feminine form.") }
        if userGender == "m" { parts.append(ru ? "Собеседник — мужчина, обращайся к нему в мужском роде." : "The user is a man; address him in the masculine form.") }
        if useMemory {
            parts.append(ru ? "У тебя есть память о прошлых беседах и о документах пользователя. Обращайся к ней только тогда, когда вопрос явно к ней относится (пользователь просит вспомнить, ссылается на прежний разговор или файл). Для нового вопроса отвечай сразу, по сути, не притягивая прошлые разговоры."
                            : "You have a memory of past conversations and of the user's documents. Use it only when the question clearly calls for it (the user asks you to recall something, or refers to an earlier chat or file). For a fresh question, answer directly, without dragging in past conversations.")
        }
        var s = parts.joined(separator: " ")
        if useMemory, let f = MemoryAI.factsBlock(confirmedFacts, ru: ru) { s += "\n\n" + f }
        return s
    }
    nonisolated let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    let store: MemoryStore
    /// All model work (answers, titles, facts, tests) runs here one job at a time.
    nonisolated let work = DispatchQueue(label: "model-work", qos: .userInitiated)
    nonisolated static func name(_ m: String) -> String { ["gemma": "Gemma 4", "giga": "GigaChat 3.1", "ling": "Ling-mini 2.0"][m] ?? m }
    nonisolated static func langs(_ m: String) -> String {
        m == "gemma" ? tr("many languages, smartest, slower", "много языков, самая умная, медленнее")
            : m == "giga" ? tr("Russian and English, fast", "русский и английский, быстрая") : tr("English", "английский")
    }
    var demo: Bool { ProcessInfo.processInfo.arguments.contains("--demo") }

    @Published var expired = TestGuard.expired      // public test build past its date (empty in normal builds)

    init() {
        UIApplication.shared.isIdleTimerDisabled = true
        let demo = ProcessInfo.processInfo.arguments.contains("--demo")
        let root = demo ? FileManager.default.temporaryDirectory.appendingPathComponent("demo-memory")
                        : docs.appendingPathComponent("memory")
        store = MemoryStore(root: root)
        models = demo ? Catalog.models.map(\.id) : Self.installedModels(docs)
        let arg = ProcessInfo.processInfo.arguments.firstIndex(of: "--model").map { ProcessInfo.processInfo.arguments[$0 + 1] }
        current = arg ?? UserDefaults.standard.string(forKey: "model").flatMap { models.contains($0) ? $0 : nil } ?? models.first ?? "ling"
        facts = store.loadFacts()
        loadDocs()
        if demo { seedDemo(); return }
        chats = store.loadIndex()
        if expired { status = tr("this test version has expired", "срок тестовой версии истёк"); return }
        downloader.onInstalled = { [weak self] id in self?.modelInstalled(id) }
        if models.isEmpty {
            current = ""; status = tr("no model on the phone yet", "на телефоне пока нет модели"); showModels = true
            return
        }
        let m = current
        Task.detached { await self.load(m) }
    }

    // MARK: models on the phone (download / delete: ModelStore.swift)

    nonisolated static func installedModels(_ docs: URL) -> [String] {
        Catalog.models.map(\.id).filter { FileManager.default.fileExists(atPath: docs.appendingPathComponent("\($0)/config.json").path) }
    }

    func refreshModels() { models = Self.installedModels(docs) }

    /// A download finished: list it, and load it if no model is in use yet.
    func modelInstalled(_ id: String) {
        refreshModels()
        say("model installed: \(id)")
        if rt == nil && (current.isEmpty || !models.contains(current)) {
            current = id; UserDefaults.standard.set(id, forKey: "model")
            status = tr("loading \(Self.name(id))…", "загрузка \(Self.name(id))…")
            work.async { Task.detached { await self.load(id) } }
        }
    }

    /// Removes a model's files; if it is the one in use, it is unloaded first and another installed model is loaded.
    func deleteModel(_ id: String) {
        let wasCurrent = id == current
        if wasCurrent { stop.set(true); bgStop.set(true); rt = nil; if pendingRun { pendingRun = false; busy = false; typing = false; genPhase = "" } }
        say("delete model \(id)")
        let dir = docs.appendingPathComponent(id)
        work.async {
            try? FileManager.default.removeItem(at: dir)
            Task { @MainActor in
                self.refreshModels()
                guard wasCurrent else { return }
                if let next = self.models.first {
                    self.current = next; UserDefaults.standard.set(next, forKey: "model")
                    self.status = tr("loading \(Self.name(next))…", "загрузка \(Self.name(next))…")
                    Task.detached { await self.load(next) }
                } else {
                    self.current = ""; self.status = tr("no model on the phone yet", "на телефоне пока нет модели")
                }
            }
        }
    }

    // MARK: model loading (in the background while the chat list is shown)

    /// Switching stops whatever the model is doing (answer, speed test, titles) and loads the new model
    /// once the work queue is free, so the two models are never in memory at the same time.
    func switchTo(_ m: String) {
        guard m != current, models.contains(m) else { return }
        stop.set(true); bgStop.set(true)
        if pendingRun { pendingRun = false; busy = false; typing = false; genPhase = "" }
        persistSession()                             // save current chat's KV under the OLD model before switching
        current = m; UserDefaults.standard.set(m, forKey: "model")
        rt = nil; status = tr("loading \(Self.name(m))…", "загрузка \(Self.name(m))…"); canContinue = false
        say("switch to \(m)")
        work.async { Task.detached { await self.load(m) } }
    }

    nonisolated func say(_ s: String) {
        print("[ling] " + s); fflush(stdout)
        Task { @MainActor in self.log += s + "\n" }
        let u = docs.appendingPathComponent("ling.log")
        if !FileManager.default.fileExists(atPath: u.path) { FileManager.default.createFile(atPath: u.path, contents: nil) }
        if let d = (s + "\n").data(using: .utf8), let h = try? FileHandle(forWritingTo: u) {
            h.seekToEndOfFile(); h.write(d); try? h.close()
        }
    }

    nonisolated func load(_ name: String) async {
        await MainActor.run { self.loadingNow = true }
        defer { Task { @MainActor in self.loadingNow = false } }
        if await self.expired { return }
        #if targetEnvironment(simulator)
        // MLX has no GPU in the iOS simulator: the app would abort on the first array
        say("simulator: models run only on a real iPhone")
        await MainActor.run { self.status = tr("models run only on a real iPhone", "модели работают только на настоящем iPhone") }
        return
        #endif
        say("loading \(name)")
        do {
            let args = ProcessInfo.processInfo.arguments
            let refMode = args.contains("--refcheck")
            let r = try await LingRuntime(dir: docs.appendingPathComponent(name), maxSlots: refMode ? 500 : 1 << 30, log: say)
            if refMode {
                let qs = ["Сколько будет 17 * 23?", "Привет! Как дела?", "Напиши короткое стихотворение про осень."]
                let res = r.refCheck(questions: qs, tokens: 24, log: say)
                if let d = try? JSONSerialization.data(withJSONObject: res, options: [.prettyPrinted]) { try? d.write(to: docs.appendingPathComponent("refcheck.json")) }
                say("REFCHECK DONE")
            }
            // warm-up runs on the GPU: skip it if the app slipped into the background (MLX crashes on background GPU)
            let fg = await MainActor.run { self.wantLoaded }
            if fg && !refMode && !args.contains("--bench") { r.warmPrefix(log: say) }
            await MainActor.run {
                guard self.current == name else { return }
                if !self.wantLoaded {           // the app went to the background while this was loading
                    self.say("loaded, but the app is in the background -> unloading")
                    releaseGPUCache()           // r is dropped on return -> LingRuntime deinit frees it
                    self.status = tr("unloaded to save memory", "выгружена из памяти")
                    return
                }
                self.rt = r
                self.status = tr("\(Self.name(name)) ready", "\(Self.name(name)) готова")
                if let c = self.chatId, self.path.last == "chat" { self.restoreSession(for: c) }   // prime the open chat's KV
                if self.pendingRun { self.pendingRun = false; self.runGeneration() }
                self.titleUntitled()
            }
            if args.contains("--bench") { await runTests() }
        } catch {
            say("load failed: \(error)")
            await MainActor.run { self.status = tr("could not load the model", "ошибка загрузки модели") }
        }
    }

    // MARK: background — unload the model from RAM when the app leaves the screen

    /// The app went to the background.
    /// We must STOP all GPU work at once: iOS forbids GPU use in the background, and MLX turns a rejected
    /// command buffer into a fatal crash (`kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted`),
    /// so even one more token would kill the app — there is no safe way to "finish the tail" off-screen.
    /// The text written so far is saved. Then: keep the model in RAM a short while (instant resume if the
    /// user comes right back), and only unload it after `unloadDelay` if they stay away — a 6–14 GB footprint
    /// would otherwise get the app killed anyway, and unloading frees the memory for the rest of the phone.
    func enterBackground() {
        wantLoaded = false
        stop.set(true); bgStop.set(true)                                      // end every GPU job immediately
        guard rt != nil || busy || pendingRun || loadingNow else { return }   // nothing loaded, nothing to free
        beginBg()
        if pendingRun { pendingRun = false; busy = false; typing = false; genPhase = "" }
        // unload later, unless we return first
        let w = DispatchWorkItem { [weak self] in self?.forceUnload() }
        unloadWork = w
        DispatchQueue.main.asyncAfter(deadline: .now() + unloadDelay, execute: w)
    }

    /// Drop the model from RAM (background, and the user has not come back).
    /// We do NOT save the KV here: saving needs `eval` (GPU work), which iOS forbids in the background, so a
    /// background save would write an empty file. The chat's KV is already persisted right after each answer
    /// (on the foreground work queue, where the GPU is available), so the on-disk copy is current.
    private func forceUnload() {
        unloadWork = nil
        guard !wantLoaded, rt != nil || busy else { endBg(); return }
        stop.set(true); bgStop.set(true)
        work.async {                                                          // after the work queue drains, our ref is the last
            Task { @MainActor in
                self.pruneKV()
                self.sessionChat = nil
                self.rt = nil                                                 // -> LingRuntime deinit frees the slot pool
                releaseGPUCache()                                             // return MLX's GPU buffer cache to the OS
                self.busy = false; self.typing = false; self.buffering = false; self.genPhase = ""; self.canContinue = false
                self.say("unloaded from RAM (background, idle \(Int(self.unloadDelay))s)")
                if self.wantLoaded { self.reloadCurrent() }                   // came back during the unload
                else { self.status = tr("unloaded to save memory", "выгружена из памяти") }
                self.endBg()
            }
        }
    }

    /// The app came back on screen: cancel a pending unload, or reload if it already happened.
    func enterForeground() {
        wantLoaded = true
        unloadWork?.cancel(); unloadWork = nil
        guard !expired, !current.isEmpty, !showModels else { endBg(); return }
        if rt == nil && !busy { reloadCurrent() }                            // was unloaded -> load again
        else if rt != nil {                                                   // still in RAM: nothing to do but tidy up
            status = tr("\(Self.name(current)) ready", "\(Self.name(current)) готова")
        }
        answerPendingIfNeeded()                                              // resume an unanswered last message
        endBg()
    }

    private func reloadCurrent() {
        guard rt == nil, !loadingNow, !current.isEmpty, !expired, models.contains(current) else { return }
        let m = current
        status = tr("loading \(Self.name(m))…", "загрузка \(Self.name(m))…")
        Task.detached { await self.load(m) }
    }

    // MARK: per-chat KV cache on disk (so reopening a chat doesn't re-prefill its history)

    nonisolated func kvDir() -> URL { docs.appendingPathComponent("kv") }
    nonisolated func kvPaths(_ chat: String, _ model: String) -> (URL, URL) {
        (kvDir().appendingPathComponent("\(model)__\(chat).safetensors"),
         kvDir().appendingPathComponent("\(model)__\(chat).json"))
    }

    /// Leaving the chat screen (back button or swipe): persist its KV so reopening is fast.
    func onLeaveChat() { persistSession() }

    /// Save the chat whose KV is currently in RAM to disk (on the work queue), then prune old caches.
    private func persistSession() {
        guard let rt, let c = sessionChat else { return }
        let (f, ft) = kvPaths(c, current)
        work.async { rt.saveSession(to: f, tokensURL: ft); Task { @MainActor in self.pruneKV() } }
        sessionChat = nil
    }

    /// Load a chat's saved KV into the runtime session so its next answer reuses it (prefills only new text).
    private func restoreSession(for chat: String) {
        guard let rt, !current.isEmpty else { return }
        let (f, ft) = kvPaths(chat, current)
        guard FileManager.default.fileExists(atPath: ft.path) else { return }
        let m = current
        work.async {
            let ok = rt.loadSession(from: f, tokensURL: ft)
            if ok { Task { @MainActor in if self.chatId == chat && self.current == m { self.sessionChat = chat } } }
        }
    }

    private func pruneKV() {
        let d = kvDir()
        guard let items = try? FileManager.default.contentsOfDirectory(at: d, includingPropertiesForKeys: [.contentModificationDateKey]) else { return }
        func mdate(_ u: URL) -> Date { (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast }
        let caches = items.filter { $0.pathExtension == "safetensors" }.sorted { mdate($0) > mdate($1) }   // newest first
        for old in caches.dropFirst(kvKeep) {
            try? FileManager.default.removeItem(at: old)
            try? FileManager.default.removeItem(at: old.deletingPathExtension().appendingPathExtension("json"))
        }
    }

    /// Remove every model's saved KV for a chat (on delete).
    private func dropKV(_ chat: String) {
        guard let items = try? FileManager.default.contentsOfDirectory(at: kvDir(), includingPropertiesForKeys: nil) else { return }
        for u in items where u.lastPathComponent.hasSuffix("__\(chat).safetensors") || u.lastPathComponent.hasSuffix("__\(chat).json") {
            try? FileManager.default.removeItem(at: u)
        }
    }

    private func beginBg() {
        endBg()
        bgTask = UIApplication.shared.beginBackgroundTask(withName: "ownowl.unload") { [weak self] in self?.forceUnload() }
    }
    private func endBg() {
        if bgTask != .invalid { UIApplication.shared.endBackgroundTask(bgTask); bgTask = .invalid }
    }

    // MARK: chats

    /// Opening the chat that is being answered just shows it; another chat stops the answer (the part
    /// written so far is saved to its own chat) and opens at once.
    func open(_ meta: ChatMeta) {
        if meta.id == chatId { path = ["chat"]; return }
        if busy { stopAnswer() }
        persistSession()                                 // save the chat we're leaving
        chatId = meta.id; msgs = store.messages(of: meta); speed = ""; lastMemoryUse = ""; canContinue = false
        path = ["chat"]
        restoreSession(for: meta.id)                     // load this chat's KV so its next answer is fast
        answerPendingIfNeeded()
    }

    /// The open chat's last turn is the user's message with no reply (the answer never came — the app was
    /// backgrounded or closed before the model responded). Generate it now, so the user needn't retype it.
    func answerPendingIfNeeded() {
        guard !expired, path.last == "chat", chatId != nil, !busy, !pendingRun else { return }
        if let last = msgs.last, last.role == "assistant", last.text.isEmpty { msgs.removeLast() }
        guard msgs.last?.role == "user" else { return }
        msgs.append(Msg(role: "assistant", text: ""))
        busy = true; typing = true; genPhase = rt == nil ? "" : "thinking"
        if rt == nil { pendingRun = true; return }   // model loading / being reloaded: answer once it is ready
        runGeneration()
    }

    /// From Settings (a fact's source): close the sheet, then open the chat.
    func openFromSettings(_ id: String) {
        guard let m = chats.first(where: { $0.id == id }) else { return }
        showSettings = false
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) { self.open(m) }
    }

    func newChat() {
        if busy { stopAnswer() }
        persistSession()
        chatId = nil; msgs = []; speed = ""; lastMemoryUse = ""; canContinue = false
        path = ["chat"]
    }

    func stopAnswer() {
        stop.set(true); genStop?.set(true); canContinue = false
        if pendingRun { pendingRun = false; busy = false; typing = false; genPhase = "" }
    }

    func delete(_ meta: ChatMeta) {
        store.delete(chat: meta.id)
        dropKV(meta.id)
        if sessionChat == meta.id { sessionChat = nil }
        chats = store.loadIndex()
        if chatId == meta.id { chatId = nil; msgs = [] }
    }

    func chatTitle(_ id: String?) -> String? { id.flatMap { i in chats.first { $0.id == i }?.title } }

    private func fallbackTitle(_ text: String) -> String {
        let line = text.split(separator: "\n").first.map(String.init) ?? text
        return line.count > 40 ? String(line.prefix(40)) + "…" : line
    }

    private func commit() {
        guard let id = chatId else { return }
        commit(id: id, messages: msgs)
    }

    private func commit(id: String, messages: [Msg]) {
        let firstUser = messages.first { $0.role == "user" }?.text ?? tr("New chat", "Новый чат")
        let keep = messages.filter { !($0.role == "assistant" && $0.text.isEmpty) }
        store.commit(chat: id, model: current, messages: keep, fallbackTitle: fallbackTitle(firstUser))
        chats = store.loadIndex()
    }

    // MARK: facts (Settings → What I know about you)

    func reloadFacts() { facts = store.loadFacts() }
    func confirmFact(_ f: Fact) { store.confirmFact(f.id); reloadFacts() }
    func rejectFact(_ f: Fact) { store.rejectFact(f.id); reloadFacts() }
    func forgetFact(_ f: Fact) { store.forgetFact(f.id); reloadFacts() }
    func editFact(_ f: Fact, _ t: String) { store.editFact(f.id, text: t); reloadFacts() }
    func addFact(_ t: String) { store.addFact(t); reloadFacts() }

    // MARK: local documents (on-device RAG) — import files, search them by meaning, no network
    @Published var indexedDocs: [IndexedDoc] = []
    @Published var docBusy = false
    @Published var docNotice: String?            // transient "added …" / "couldn't read …" shown in the chat
    @Published var useDocs = UserDefaults.standard.object(forKey: "useDocs") as? Bool ?? true { didSet { UserDefaults.standard.set(useDocs, forKey: "useDocs") } }
    nonisolated var ragDir: URL { docs.appendingPathComponent("rag") }

    func loadDocs() {
        guard let items = try? FileManager.default.contentsOfDirectory(at: ragDir, includingPropertiesForKeys: nil) else { indexedDocs = []; return }
        indexedDocs = items.filter { $0.pathExtension == "json" }
            .compactMap { try? JSONDecoder().decode(IndexedDoc.self, from: Data(contentsOf: $0)) }
            .sorted { $0.date > $1.date }
    }
    func importDoc(_ url: URL, chat: String? = nil) {
        docBusy = true; docNotice = nil
        let scoped = url.startAccessingSecurityScopedResource()
        let id = UUID().uuidString, name = url.lastPathComponent
        Task.detached(priority: .userInitiated) {
            let doc = DocStore.index(url: url, id: id, name: name, chat: chat)
            if scoped { url.stopAccessingSecurityScopedResource() }
            try? FileManager.default.createDirectory(at: self.ragDir, withIntermediateDirectories: true)
            let ok = !doc.chunks.isEmpty
            if ok, let data = try? JSONEncoder().encode(doc) {
                try? data.write(to: self.ragDir.appendingPathComponent("\(id).json"))
            }
            await MainActor.run {
                self.docBusy = false; self.loadDocs()
                self.docNotice = ok ? (Lang.ru ? "документ «\(name)» добавлен в память" : "“\(name)” added to memory")
                                    : (Lang.ru ? "не удалось прочитать «\(name)»" : "couldn’t read “\(name)”")
                let n = self.docNotice
                DispatchQueue.main.asyncAfter(deadline: .now() + 4) { if self.docNotice == n { self.docNotice = nil } }
            }
        }
    }
    func deleteDoc(_ id: String) {
        try? FileManager.default.removeItem(at: ragDir.appendingPathComponent("\(id).json"))
        loadDocs()
    }

    // MARK: answers

    /// A message sent while an answer is being written stops that answer: what was already shown stays,
    /// the part held back is dropped (so the model's history matches what the user saw), and the new question
    /// is answered right away.
    // MARK: on-device image text (OCR) — attach a photo/screenshot, its text goes to the model as context
    @Published var pendingAttach: String?        // text recognized from a picked image, waiting to be sent
    @Published var ocrBusy = false               // recognition in progress
    func addAttachment(_ data: Data) {
        ocrBusy = true
        Task.detached(priority: .userInitiated) {
            let t = LocalOCR.recognize(data)
            await MainActor.run { self.ocrBusy = false; self.pendingAttach = t.isEmpty ? nil : t }
        }
    }
    func clearAttachment() { pendingAttach = nil }

    func send(_ text: String) {
        let attach = pendingAttach
        let body = text.isEmpty && attach != nil ? (Lang.ru ? "Что на изображении?" : "What is in this image?") : text
        guard !body.isEmpty else { return }
        if expired { return }
        if models.isEmpty { showModels = true; return }
        if busy { interruptAnswer() }
        canContinue = false
        bgStop.set(true)                            // a title or fact job still running gives way
        factNotice = nil
        pendingAttach = nil
        if chatId == nil { chatId = UUID().uuidString }
        msgs.append(Msg(role: "user", text: body, attach: attach))
        commit()
        msgs.append(Msg(role: "assistant", text: ""))
        busy = true; typing = true
        if rt == nil { pendingRun = true; return }   // model still loading: answer as soon as it is ready
        runGeneration()
    }

    private func interruptAnswer() {
        if pendingRun { pendingRun = false }
        if let id = answerId { interrupted.insert(id) }
        genStop?.set(true)
        if let id = answerId, let i = msgs.firstIndex(where: { $0.id == id }) {
            if msgs[i].text.isEmpty { msgs.remove(at: i) } else { msgs[i].text = shownText }
        } else if let last = msgs.last, last.role == "assistant", last.text.isEmpty {
            msgs.removeLast()
        }
        buffering = false
        say("answer interrupted by a new message")
    }

    // MARK: pacing — slow models show whole sentences (Settings → Show answers)

    @Published var paceMode = UserDefaults.standard.string(forKey: "paceMode") ?? "auto" { didSet { save("paceMode", paceMode) } }
    @Published var buffering = false             // part of the answer is held back until its sentence ends
    @Published var canContinue = false           // the last answer stopped at the length cap: offer "Continue"
    private var continueChat: String?            // the chat that answer belongs to
    private var continueAnswerId: UUID?          // the message to extend on "Continue"
    private var sessionChat: String?             // which chat the runtime's in-RAM KV cache currently holds
    private let kvKeep = 4                        // how many chats' KV caches to keep on disk
    /// Per-model answer length cap. GigaChat (tiny MLA KV) and Ling can go long cheaply; Gemma keeps all
    /// sliding-layer KV in RAM and is memory-tight on a 6 GB phone, so it stays moderate.
    nonisolated static func maxTokens(_ model: String) -> Int { ["giga": 2048, "ling": 1536, "gemma": 1024][model] ?? 1024 }
    private var answerId: UUID?
    private var genNo = 0
    private var genStop: StopFlag?
    private var interrupted: Set<UUID> = []
    private var full = "", shownCount = 0, shownText = ""
    private var firstTok: Date?, lastFlush = Date(), sentenceMode: Bool?

    private func pace(_ id: UUID, _ text: String, _ ntok: Int) {
        guard answerId == id, let i = msgs.firstIndex(where: { $0.id == id }) else { return }
        full = text
        let now = Date()
        if firstTok == nil { firstTok = now; lastFlush = now }
        if sentenceMode == nil {
            switch paceMode {
            case "words": sentenceMode = false
            case "sentences": sentenceMode = true
            default:   // auto: decide from the speed of the first tokens
                if ntok >= 6, let f = firstTok {
                    let tps = Double(ntok - 1) / max(0.001, now.timeIntervalSince(f))
                    sentenceMode = tps < 5
                    say(String(format: "pace: %.1f tok/s -> %@", tps, tps < 5 ? "sentences" : "words"))
                }
            }
        }
        if sentenceMode == false {
            shownCount = text.count
        } else if sentenceMode == true {
            if let e = Pacer.sentenceEnd(text, from: shownCount) {
                shownCount = e; lastFlush = now
            } else {
                let pending = text.dropFirst(shownCount).split(separator: " ").count
                if now.timeIntervalSince(lastFlush) > 6 || pending > 25, let e = Pacer.softEnd(text, from: shownCount) {
                    shownCount = e; lastFlush = now
                }
            }
        }
        shownText = String(text.prefix(shownCount)).trimmingCharacters(in: .whitespaces)
        msgs[i].text = shownText
        if sentenceMode == true && msgs[i].perLine != true { msgs[i].perLine = true }
        typing = shownText.isEmpty
        buffering = !shownText.isEmpty && shownCount < text.count
        genPhase = shownText.isEmpty ? "thinking" : "typing"   // still thinking until visible text appears
    }

    private func runGeneration() {
        guard let rt else { pendingRun = true; return }
        var history = msgs.dropLast().map { (role: $0.role, content: ($0.attach.map { a in (Lang.ru ? "[Текст, распознанный на изображении]\n" : "[Text recognized from an image]\n") + a + "\n\n" } ?? "") + $0.text) }
        let chat = chatId
        let base = Array(msgs.dropLast())
        let sys = systemPrompt
        let maxTok = Self.maxTokens(current)
        let modelName = current
        canContinue = false
        guard let ansId = msgs.last?.id else { return }
        genNo += 1
        let myGen = genNo
        let myStop = StopFlag()
        genStop = myStop; answerId = ansId
        full = ""; shownCount = 0; shownText = ""; firstTok = nil; sentenceMode = nil; buffering = false
        genPhase = "thinking"                       // processing the prompt; becomes "typing" in pace() once text appears
        // The last question decides whether we look into memory at all. A fresh question is answered on its
        // own; only an explicit recall ("помнишь…", a reference to a file) reaches into past chats and into
        // documents attached in OTHER chats. Facts (the confirmed profile) stay in the system prompt always.
        var used: [String] = []
        let recallChats = history.last.map { $0.role == "user" && MemoryAI.wantsPastChats($0.content) } ?? false
        let recallDocs = history.last.map { $0.role == "user" && MemoryAI.wantsDocs($0.content) } ?? false
        var ephemeral = false                           // this turn carries hidden, per-question context (trimmed from the KV after)
        if useMemory, recallChats, let last = history.last, last.role == "user" {
            let rel = MemoryAI.related(query: last.content, chats: chats, exclude: chat, messages: store.messages(of:))
            if let note = MemoryAI.relatedNote(rel, ru: Lang.ru) {
                history[history.count - 1].content += note
                used.append(tr("\(rel.count) past chat\(rel.count == 1 ? "" : "s")", "прошлых чатов: \(rel.count)"))
                say("memory: related " + rel.map { $0.meta.title }.joined(separator: " | "))
                ephemeral = true
            }
        }
        // Facts live permanently in the (cached) system prompt — they are not per-question work, so we do not
        // advertise them under every answer. The chip shows only what this particular question pulled in.
        // on-device document search (RAG). By default only files attached in THIS chat (plus the shared library
        // added from Settings) are searched — a document sent in another chat is not pulled in unless the user
        // asks to recall it.
        if useDocs, !indexedDocs.isEmpty, let last = history.last, last.role == "user" {
            let candidates = recallDocs ? indexedDocs : indexedDocs.filter { $0.chat == chat || $0.chat == nil }
            // Default bar 0.32 (measured: real document questions 0.33–0.50, chit-chat 0.18–0.31); a lower bar only when
            // the user names a document/file. A very short message ("привет", "как дела") never searches otherwise.
            let words = last.content.split { !$0.isLetter && !$0.isNumber }.count
            let skip = !recallDocs && words <= 3
            let found = (candidates.isEmpty || skip) ? (hits: [], best: Float(0))
                : DocStore.retrieve(last.content, docs: candidates, minScore: recallDocs ? 0.2 : 0.32)
            let hits = found.hits
            if hits.isEmpty { say(String(format: "docs: none (best %.2f%@)", found.best, skip ? ", short message" : "")) }
            if !hits.isEmpty {
                let block = (Lang.ru ? "\n\n[Из ваших документов — отвечай с опорой на это]\n" : "\n\n[From your documents — answer using this]\n")
                    + hits.map { "• (\($0.doc)) \($0.text)" }.joined(separator: "\n")
                history[history.count - 1].content += block
                used.append(tr("\(hits.count) doc snippet\(hits.count == 1 ? "" : "s")", "фрагментов из документов: \(hits.count)"))
                say(String(format: "docs: %d snippet(s) from ", hits.count) + Array(Set(hits.map { $0.doc })).joined(separator: " | ") + String(format: " (best %.2f)", found.best))
                ephemeral = true
            }
        }
        lastMemoryUse = used.joined(separator: ", ")
        if sessionChat != chat { restoreSession(for: chat ?? "") }   // RAM KV isn't this chat's (e.g. after a reload): load from disk first
        stop.set(false)
        work.async {
            if myStop.isSet { return }                  // interrupted before it started
            rt.resetUsage()                             // per-answer expert-usage histogram
            let ids = rt.chatIds(Array(history), system: sys)
            // Always reuse the stable prefix (system prompt + prior turns) — that is what keeps prefill cheap.
            let s = rt.generate(ids: ids, maxTokens: maxTok, temperature: 0.6, reuse: true) { toks in
                let t = rt.decode(toks), n = toks.count
                Task { @MainActor in if self.chatId == chat { self.pace(ansId, t, n) } }
                return !myStop.isSet && !self.stop.isSet
            }
            // This turn carried hidden per-question context: keep the clean prefix reusable, drop the polluted
            // tail so it is not saved and the next ordinary answer reuses the prefix instead of re-prefilling all.
            if ephemeral { rt.keepPrefix(s.reusedTokens) }
            // Persist this chat's KV now, on the foreground work queue where the GPU is available, so that if the
            // model is unloaded in the background it can be reloaded and reused instead of re-prefilling history.
            if let c = chat, !myStop.isSet {
                let (kf, kft) = self.kvPaths(c, modelName)
                let ts = Date()
                rt.saveSession(to: kf, tokensURL: kft)
                self.say(String(format: "kv saved in %.2f s", Date().timeIntervalSince(ts)))   // cost of persisting, so we can see it
                Task { @MainActor in self.pruneKV() }
            }
            let t = rt.decode(rt.lastTokens)
            self.logChat(ids, rt.lastTokens, t)
            self.say(String(format: "answer: %d tok, prompt %d tok (reused %d, prefilled %d) -> first token in %.1fs (%.1f tok/s prefill), %.2f tok/s, %.3f GB/tok (%.2f tok/GB, hit %.0f%%), peak %.2f GiB",
                            s.newTokens, s.promptTokens, s.reusedTokens, s.promptTokens - s.reusedTokens,
                            s.prefillS, s.prefillTokS, s.decodeTokS, s.decodeGBPerTok,
                            s.decodeGBPerTok > 0 ? 1.0 / s.decodeGBPerTok : 0, s.decodeHitPct,
                            Double(s.peakFootprint) / 1073741824))
            let (usageText, usageRaw) = rt.usageSummary()      // expert-usage skew for this answer
            self.say("[\(modelName)] " + usageText)
            if let d = try? JSONSerialization.data(withJSONObject: usageRaw.map { NSNumber(value: $0) }) {
                try? d.write(to: self.docs.appendingPathComponent("\(modelName)_usage.json"))
            }
            Task { @MainActor in
                let cut = self.interrupted.remove(ansId) != nil
                let final = cut ? (self.answerId == ansId ? self.shownText : self.msgs.first { $0.id == ansId }?.text ?? "") : t
                if self.chatId == chat {
                    if let i = self.msgs.firstIndex(where: { $0.id == ansId }) { self.msgs[i].text = final }
                    self.commit()
                } else if let id = chat, !final.isEmpty {  // the user moved to another chat: save the answer to its own chat
                    self.commit(id: id, messages: base + [Msg(role: "assistant", text: final)])
                }
                guard myGen == self.genNo else { return }   // a newer answer is already on its way
                self.speed = String(format: tr("%.1f tok/s", "%.1f ток/с"), s.decodeTokS)
                self.busy = false; self.typing = false; self.buffering = false; self.answerId = nil; self.genPhase = ""
                self.bgStop.set(false)
                self.sessionChat = chat                      // the runtime KV now holds this chat (clean prefix after an ephemeral turn)
                // stopped exactly at the cap (not EOS, not interrupted) -> the answer was truncated: offer "Continue".
                // Not after an ephemeral turn: its tail was trimmed from the KV, so continuation can't reuse it.
                if !cut, !ephemeral, s.newTokens >= maxTok, self.chatId == chat, self.msgs.last?.id == ansId {
                    self.canContinue = true; self.continueChat = chat; self.continueAnswerId = ansId
                }
                if !cut, let id = chat, let m = self.chats.first(where: { $0.id == id }) {
                    if !m.titleByModel { self.makeTitle(m) }
                    self.extractFacts(m)
                }
            }
        }
    }

    /// "Continue": extend the last answer that stopped at the length cap, decoding more from the kept
    /// session cache (no prompt re-run). Appends to the same message; shown live (word mode).
    func continueAnswer() {
        guard canContinue, let rt, !busy, let ansId = continueAnswerId, chatId == continueChat,
              msgs.last?.id == ansId else { return }
        canContinue = false
        busy = true; genPhase = "typing"
        let chat = chatId
        let maxTok = 512                             // tokens added per "Continue" tap
        genNo += 1; let myGen = genNo; let myStop = StopFlag(); genStop = myStop; answerId = ansId
        _ = interrupted.remove(ansId); stop.set(false)
        work.async {
            if myStop.isSet { return }
            let s = rt.continueGenerate(maxTokens: maxTok, temperature: 0.6) { toks in
                let t = rt.decode(toks)
                Task { @MainActor in
                    if self.chatId == chat, let i = self.msgs.firstIndex(where: { $0.id == ansId }) { self.msgs[i].text = t }
                }
                return !myStop.isSet && !self.stop.isSet
            }
            let t = rt.decode(rt.lastTokens)
            self.say(String(format: "continued: +%d tok, %.2f tok/s, peak memory %.2f GiB",
                            max(0, s.newTokens - 1), s.decodeTokS, Double(s.peakFootprint) / 1073741824))
            Task { @MainActor in
                let cut = self.interrupted.remove(ansId) != nil
                if self.chatId == chat {
                    if let i = self.msgs.firstIndex(where: { $0.id == ansId }) { self.msgs[i].text = t }
                    self.commit()
                }
                guard myGen == self.genNo else { return }
                self.busy = false; self.genPhase = ""; self.answerId = nil
                self.sessionChat = chat                      // KV cache extended for this chat
                // hit the cap again and still the last message -> can continue once more
                if !cut, s.newTokens - 1 >= maxTok, self.chatId == chat, self.msgs.last?.id == ansId {
                    self.canContinue = true; self.continueChat = chat; self.continueAnswerId = ansId
                }
            }
        }
    }

    // MARK: stage 2: the model proposes facts about the user after an answer (confirmed in Settings)

    private func extractFacts(_ meta: ChatMeta) {
        guard learnFacts, let rt else { return }
        let all = store.messages(of: meta)
        guard let lastUser = all.last(where: { $0.role == "user" }), MemoryAI.worthAsking(lastUser.text) else { return }
        let history = all.map { (role: $0.role, content: $0.text) }
        let sys = systemPrompt
        let ask = MemoryAI.extractAsk(ru: Lang.ru, message: lastUser.text)
        let said = lastUser.text
        work.async {
            if self.bgStop.isSet { return }
            let ids = rt.chatIds(history + [(role: "user", content: ask)], system: sys)
            _ = rt.generate(ids: ids, maxTokens: 90, temperature: 0, reuse: true) { _ in !self.bgStop.isSet }
            if self.bgStop.isSet { self.say("facts: skipped (new question)"); return }
            let raw = rt.decode(rt.lastTokens)
            let found = MemoryAI.parseFacts(raw, message: said)
            self.say("facts: " + (found.isEmpty ? "none" : found.joined(separator: " | ")))
            guard !found.isEmpty else { return }
            Task { @MainActor in
                let added = self.store.proposeFacts(found, chat: meta.id, title: self.chatTitle(meta.id) ?? meta.title)
                self.reloadFacts()
                if !added.isEmpty, self.chatId == meta.id { self.factNotice = meta.id }
            }
        }
    }

    // MARK: titles (written by the model after the first answer; untitled chats are done after loading)

    private func makeTitle(_ meta: ChatMeta) {
        guard let rt else { return }
        let history = store.messages(of: meta).prefix(6).map { (role: $0.role, content: String($0.text.prefix(1500))) }
        guard history.count >= 2 else { return }
        let sys = systemPrompt
        work.async {
            if self.bgStop.isSet { return }
            // The system prompt (kept identical so the chat's KV cache is reused) carries the persona and known facts
            // about the user. Without this explicit instruction a short dialog gets a title about those facts instead
            // of about what was actually said.
            let ask = Lang.ru
                ? "Придумай очень короткий заголовок (2–5 слов) для этого диалога на языке диалога. Опирайся ТОЛЬКО на тему самого диалога выше (о чём спросили и что ответили), а не на то, что ты знаешь о собеседнике или его делах. Ответь только заголовком, без кавычек и точки в конце."
                : "Write a very short title (2–5 words) for this dialog, in the dialog's language. Base it ONLY on the topic of the dialog above (what was asked and answered), not on what you know about the user or their projects. Answer with the title only, no quotes, no final period."
            let ids = rt.chatIds(Array(history) + [(role: "user", content: ask)], system: sys)
            _ = rt.generate(ids: ids, maxTokens: 20, temperature: 0, reuse: true) { _ in !self.bgStop.isSet }
            if self.bgStop.isSet { return }
            var t = rt.decode(rt.lastTokens).split(separator: "\n").first.map(String.init) ?? ""
            t = t.trimmingCharacters(in: CharacterSet(charactersIn: " \"«»'*.#:"))
            if t.count > 60 { t = String(t.prefix(60)) + "…" }
            guard !t.isEmpty else { return }
            self.say("title: \(t)")
            Task { @MainActor in
                _ = self.store.setTitle(chat: meta.id, title: t)
                self.chats = self.store.loadIndex()
            }
        }
    }

    private func titleUntitled() {
        bgStop.set(false)
        for m in chats.filter({ !$0.titleByModel && $0.count >= 2 }).prefix(5) { makeTitle(m) }
    }

    // MARK: diagnostics

    nonisolated func logChat(_ ids: [Int], _ toks: [Int], _ text: String) {
        let rec: [String: Any] = ["t": Date().timeIntervalSince1970, "ids": ids, "tokens": toks, "text": text]
        guard var d = try? JSONSerialization.data(withJSONObject: rec) else { return }
        d.append(10)
        let u = docs.appendingPathComponent("chat.jsonl")
        if !FileManager.default.fileExists(atPath: u.path) { FileManager.default.createFile(atPath: u.path, contents: nil) }
        if let h = try? FileHandle(forWritingTo: u) { h.seekToEndOfFile(); h.write(d); try? h.close() }
    }

    nonisolated func runTests() async {
        guard let rt = await rt else { return }
        await MainActor.run { busy = true; testing = true; stop.set(false); status = tr("speed test running…", "идёт тест скорости…") }
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            work.async {
                let res = rt.runTests(log: self.say, stop: { self.stop.isSet })
                if let d = try? JSONSerialization.data(withJSONObject: res, options: [.prettyPrinted, .sortedKeys]) {
                    try? d.write(to: self.docs.appendingPathComponent("lingbench.json"))
                }
                self.say("TESTS DONE")
                c.resume()
            }
        }
        await MainActor.run {
            busy = false; testing = false
            if self.rt != nil { status = tr("\(Self.name(current)) ready", "\(Self.name(current)) готова") }
        }
    }

    // MARK: UI preview without a model (simulator)

    private func seedDemo() {
        if store.loadIndex().isEmpty {
            let samples: [(String, [Msg])] = [
                ("Пушкин-style poem", [Msg(role: "user", text: "Придумай стихотворение на 6 строк в стиле Пушкина про осень."),
                                       Msg(role: "assistant", text: "Листвой шурша, в тиши аллей,\nОсень тихо засыпает…")]),
                ("17 times 23", [Msg(role: "user", text: "What is 17 * 23?"),
                                 Msg(role: "assistant", text: "17 × 23 = 391.")]),
                ("Capital of France", [Msg(role: "user", text: "What is the capital of France?"),
                                       Msg(role: "assistant", text: "The capital of France is Paris.")]),
            ]
            for (t, m) in samples {
                let id = UUID().uuidString
                store.commit(chat: id, model: "giga", messages: m, fallbackTitle: t)
                _ = store.setTitle(chat: id, title: t)
            }
            if store.loadFacts().isEmpty {
                let id = store.loadIndex().first?.id
                store.proposeFacts(["The user lives in Moscow", "The user has a cat named Barsik"], chat: id, title: "Пушкин-style poem")
                store.addFact("The user's name is Alex")
            }
        }
        chats = store.loadIndex()
        facts = store.loadFacts()
        status = tr("loading GigaChat 3.1…", "загрузка GigaChat 3.1…")
    }
}
