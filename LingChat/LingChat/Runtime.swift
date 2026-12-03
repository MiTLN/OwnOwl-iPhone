import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Tokenizers
import os

/// Memory iOS still lets this app use; on the Mac (test harness) the iPhone 13 Pro limit minus footprint.
func availableMemory() -> Int64 {
    #if os(iOS)
    return Int64(os_proc_available_memory())
    #else
    let limit = Double(ProcessInfo.processInfo.environment["APP_LIMIT_GIB"] ?? "2.99")! * 1073741824
    return Int64(limit) - footprintBytes()
    #endif
}

/// After the model is unloaded (its `LingRuntime` deallocated), hand MLX's GPU buffer cache
/// back to the OS so the freed memory actually leaves the app's footprint.
func releaseGPUCache() {
    #if !targetEnvironment(simulator)
    MLX.Memory.clearCache()
    #endif
}

#if !targetEnvironment(simulator)
// iOS forbids GPU work in the background, and MLX's DEFAULT handler turns a rejected command buffer into
// `fatalError` (crash). We replace it with one that only logs, so a stray GPU op in the background (e.g. the
// app slips off-screen mid-load or mid-answer) can't kill the app — the stopped work is discarded and the
// model is reloaded fresh on return. (`setErrorHandler` is deprecated but is the only process-wide hook.)
private let mlxLogHandler: @convention(c) (UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void = { msg, _ in
    let s = msg.map { String(cString: $0) } ?? "unknown"
    print("[ling] MLX error (non-fatal): " + s); fflush(stdout)
}
#endif
private var mlxHandlerSet = false
/// Install the non-fatal MLX error handler once, before the first GPU op.
func installMLXErrorHandler() {
    guard !mlxHandlerSet else { return }
    mlxHandlerSet = true
    #if !targetEnvironment(simulator)
    setErrorHandler(mlxLogHandler)
    #endif
}

func footprintBytes() -> Int64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return kr == KERN_SUCCESS ? Int64(info.phys_footprint) : 0
}

protocol ChatLM: Module {
    func callAsFunction(_ ids: MLXArray, cache: [KVCache]) -> MLXArray
    var numLayers: Int { get }
    var moeBlocks: [MoEBlock] { get }
    var moePostNorms: [MLXArray] { get }
    func setEmbedding(_ e: FlashEmbedding)
    var spec: EngineSpec { get }
}

struct GenStats {
    var promptTokens = 0, newTokens = 0, reusedTokens = 0
    var prefillS = 0.0, decodeS = 0.0
    var readBytes: Int64 = 0, decodeReadBytes: Int64 = 0
    var decodeHitPct = 0.0, decodePfHitPct = 0.0, decodeMissPct = 0.0, decodeWasted: Int64 = 0
    var decodeGBPerTok: Double { Double(decodeReadBytes) / 1e9 / Double(max(1, newTokens - 1)) }
    var peakFootprint: Int64 = 0
    var decodeTokS: Double { newTokens > 1 ? Double(newTokens - 1) / decodeS : 0 }
    var prefillTokS: Double { prefillS > 0 ? Double(promptTokens - reusedTokens) / prefillS : 0 }
}

final class LingRuntime {
    let dir: URL
    let model: any ChatLM
    let engine: ExpertEngine
    let tokenizer: any Tokenizers.Tokenizer
    let kind: String
    var eos: Set<Int> = []
    let prefillStep = 128       // = LES_PREFILL_STEP of the Mac references
    let slots: Int
    let availAtStart: Double

    init(dir: URL, maxSlots: Int = 1 << 30, log: (String) -> Void) async throws {
        self.dir = dir
        installMLXErrorHandler()        // non-fatal GPU errors (never crash on background GPU)
        Memory.cacheLimit = 32 << 20
        availAtStart = Double(availableMemory()) / 1073741824
        let cfgData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let mt = ((try JSONSerialization.jsonObject(with: cfgData)) as? [String: Any])?["model_type"] as? String ?? ""
        kind = mt
        let m: any ChatLM
        let q: LingConfig.Quant
        let embPrefix: String
        var nExp = 0
        if mt == "gemma4" {
            let f = try JSONDecoder().decode(GemmaFile.self, from: cfgData)
            m = GemmaModel(f); q = f.quantization; embPrefix = ""     // tied embedding stays in RAM (it is the lm head)
            nExp = f.textConfig.numExperts * f.textConfig.numHiddenLayers
        } else if mt == "deepseek_v3" {
            let c = try JSONDecoder().decode(GigaConfig.self, from: cfgData)
            m = GigaModel(c); q = c.quantization; embPrefix = "model.embed_tokens"
            nExp = c.nRoutedExperts * (c.numHiddenLayers - c.firstKDenseReplace)
        } else {
            let c = try JSONDecoder().decode(LingConfig.self, from: cfgData)
            m = LingModel(c); q = c.quantization; embPrefix = "model.word_embeddings"
            nExp = c.numExperts * (c.hiddenLayers - c.firstKDenseReplace)
        }
        var w = try loadArrays(url: dir.appendingPathComponent("nonexpert.safetensors"))
        if !embPrefix.isEmpty { for k in w.keys where k.hasPrefix(embPrefix) { w[k] = nil } }
        // bits per tensor from its own shapes (Gemma's routers are 8-bit in a 4-bit checkpoint)
        quantize(model: m, filter: { path, _ in
            guard let sc = w["\(path).scales"], let wt = w["\(path).weight"] else { return nil }
            let bits = wt.dim(-1) * 32 / (sc.dim(-1) * q.groupSize)
            return (q.groupSize, bits)
        })
        try m.update(parameters: ModuleParameters.unflattened(w), verify: [.all])
        eval(m)
        w.removeAll()
        if !embPrefix.isEmpty {
            m.setEmbedding(try FlashEmbedding(file: dir.appendingPathComponent("nonexpert.safetensors"),
                                              prefix: embPrefix, groupSize: q.groupSize, bits: q.bits))
        }
        model = m
        log(String(format: "non-expert weights loaded, footprint %.2f GiB", Double(footprintBytes()) / 1073741824))
        // slot pool: what iOS still allows this app, minus a reserve for KV cache, activations and MLX
        let avail = Double(availableMemory())
        let sp = m.spec
        let perSlot = Double(3 * sp.hidden * sp.moeInter * sp.bits / 8 + 3 * 2 * 2 * sp.hidden * sp.moeInter / sp.groupSize)
        // Headroom left free for the KV cache + activations during an answer (the pool takes the rest).
        // Measured on an iPhone 13 Pro: Gemma is flash-bandwidth bound, not pool bound — doubling the pool
        // (3%→7% of experts) gave the SAME speed, so a bigger pool buys nothing; meanwhile a long 768-token
        // answer's KV pushed the peak to 2.84 GiB at a 0.9 GiB reserve (only 0.14 GiB from the kill limit).
        // So Gemma keeps a generous 1.2 GiB reserve for safety (peak ~2.3–2.6 GiB, comfortable margin); the
        // smaller models (GigaChat/Ling) peak ~+0.2 GiB and are fine at 700 MB.
        let reserve = (mt == "gemma4" ? 1200.0 : 700.0) * 1048576
        let total = nExp
        slots = min(maxSlots, min(total, max(64, Int((avail - reserve) / perSlot))))
        engine = try ExpertEngine(spec: sp, moe: m.moeBlocks, postNorms: m.moePostNorms,
                                  packDir: dir.appendingPathComponent("pack"), slots: slots)
        log(String(format: "expert pool: %d slots (%.0f%% of %d experts), %.2f GiB; footprint %.2f GiB; app limit at start %.2f GiB",
                   slots, 100.0 * Double(slots) / Double(total), total, Double(slots) * perSlot / 1073741824,
                   Double(footprintBytes()) / 1073741824, availAtStart))
        tokenizer = try await AutoTokenizer.from(modelFolder: dir)
        if mt == "gemma4" {
            let top = (try? JSONSerialization.jsonObject(with: cfgData)) as? [String: Any]
            eos = Set((top?["eos_token_id"] as? [Int]) ?? [1, 106])
        } else if mt == "deepseek_v3" {
            eos = Set([tokenizer.eosTokenId].compactMap { $0 })
        } else {
            eos = [156892, 156895]
        }
        log("tokenizer ready (\(mt)), eos \(eos.sorted())")
    }

    /// Ling chat template (chat_template.jinja, thinking off, no tools).
    func chatIds(_ messages: [(role: String, content: String)], system: String? = nil) -> [Int] {
        if kind == "gemma4" {
            // Gemma 4 chat_template.jinja, thinking off: an empty thought channel opens the answer
            var s = "<bos>"
            if let system { s += "<|turn>system\n" + system + "<turn|>\n" }
            for m in messages { s += "<|turn>" + (m.role == "assistant" ? "model" : m.role) + "\n" + m.content + "<turn|>\n" }
            s += "<|turn>model\n<|channel>thought\n<channel|>"
            return tokenizer.encode(text: s, addSpecialTokens: false)
        }
        if kind == "deepseek_v3" {
            // GigaChat chat_template.jinja (no tools): fixed developer-system head (chat_head.txt, rendered by
            // the Python template), then "<role><|role_sep|>\n<content><|message_sep|>\n\n" per message.
            var s = gigaHead
            s += "system<|role_sep|>\n" + (system ?? "") + "<|message_sep|>\n\n"
            for m in messages { s += m.role + "<|role_sep|>\n" + m.content + "<|message_sep|>\n\n" }
            s += "assistant<|role_sep|>\n"
            return tokenizer.encode(text: s, addSpecialTokens: false)
        }
        var s = "<role>SYSTEM</role>"
        if let system { s += system + "\n" }
        s += "detailed thinking off<|role_end|>"
        for m in messages {
            s += (m.role == "user" ? "<role>HUMAN</role>" : "<role>ASSISTANT</role>") + m.content + "<|role_end|>"
        }
        s += "<role>ASSISTANT</role>"
        return tokenizer.encode(text: s, addSpecialTokens: false)
    }

    func decode(_ t: [Int]) -> String { tokenizer.decode(tokens: t, skipSpecialTokens: true) }

    /// Persist the current chat's KV cache so reopening the chat doesn't re-prefill its history.
    /// Saves only if there is a session (built by a prior generate(reuse: true)).
    func saveSession(to f: URL, tokensURL ft: URL) {
        guard let cache = session, !sessionTokens.isEmpty else { return }
        eval(cache.flatMap { $0.innerState() })                       // materialize (no GPU work beyond what's done)
        var d: [String: MLXArray] = [:]
        for (k, c) in cache.enumerated() { let st = c.state; guard st.count >= 2 else { return }; d["k\(k)"] = st[0]; d["v\(k)"] = st[1] }
        try? FileManager.default.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? save(arrays: d, url: f)
        try? JSONSerialization.data(withJSONObject: sessionTokens).write(to: ft)
    }

    /// Load a chat's saved KV cache into the session, so the next answer reuses it (prefills only the new text).
    @discardableResult
    func loadSession(from f: URL, tokensURL ft: URL) -> Bool {
        guard let toks = (try? JSONSerialization.jsonObject(with: Data(contentsOf: ft))) as? [Int], !toks.isEmpty,
              let arr = try? loadArrays(url: f) else { return false }
        let simple = (0 ..< model.numLayers).map { _ in KVCacheSimple() }
        for (i, c) in simple.enumerated() { guard let k = arr["k\(i)"], let v = arr["v\(i)"] else { return false }; c.state = [k, v] }
        eval(simple.flatMap { $0.innerState() })
        session = simple; sessionTokens = toks
        return true
    }

    func resetUsage() { engine.resetUsage() }
    /// Summarize how skewed expert usage is: if we PINNED the hottest experts (as many as the pool holds),
    /// what fraction of requests they would cover (= the cache-hit ceiling). A high number means pinning the
    /// hot experts would help a lot; a number near the current hit rate means usage is flat and pinning won't.
    func usageSummary() -> (text: String, raw: [Int64]) {
        let u = engine.usage(); let L = engine.layers, E = engine.expertsPerLayer
        let total = u.reduce(0, +)
        guard total > 0 else { return ("usage: no data", u) }
        let topGlobal = u.sorted(by: >).prefix(slots).reduce(0, +)      // pin top `slots` globally
        let perLayer = max(1, slots / L)
        var covLayer: Int64 = 0, usedExperts = 0
        for l in 0 ..< L {
            let seg = Array(u[l * E ..< (l + 1) * E]).sorted(by: >)
            covLayer += seg.prefix(perLayer).reduce(0, +)
            usedExperts += seg.reduce(0) { $0 + ($1 > 0 ? 1 : 0) }
        }
        let t = String(format: "usage: %lld reqs; pin top %d global -> %.0f%% covered; per-layer top %d/%d -> %.0f%% covered; distinct used %.0f/%d per layer",
                       total, slots, 100 * Double(topGlobal) / Double(total),
                       perLayer, E, 100 * Double(covLayer) / Double(total),
                       Double(usedExperts) / Double(L), E)
        return (t, u)
    }

    // MARK: KV reuse (chat): the cache holds sessionTokens; a new request only prefills what is new.
    private var session: [KVCache]?
    private var sessionTokens: [Int] = []

    private func cacheFor(_ ids: [Int], reuse: Bool) -> ([KVCache], Int) {
        if reuse, let c = session {
            var p = 0
            while p < min(sessionTokens.count, ids.count - 1), sessionTokens[p] == ids[p] { p += 1 }
            if p > 0 {
                let extra = sessionTokens.count - p
                if extra > 0 { for x in c { _ = x.trim(extra) } }
                return (c, p)
            }
        }
        return ((0 ..< model.numLayers).map { _ in KVCacheSimple() }, 0)
    }

    /// The fixed start of every conversation (system part of the chat template).
    func templatePrefix() -> [Int] {
        let a = chatIds([(role: "user", content: "a")]), b = chatIds([(role: "user", content: "b")])
        var p = 0
        while p < min(a.count, b.count), a[p] == b[p] { p += 1 }
        return Array(a[..<p])
    }

    /// Prefill the template prefix once and keep it on disk (MLA cache: ~30 KB per token for GigaChat).
    /// Compile the Metal kernels (prefill + decode paths, through the expert engine) off the first-answer
    /// critical path, so the first reply isn't slow. Runs at load for every model, even those whose template
    /// prefix is too short for `warmPrefix` to cache.
    func warmKernels(log: (String) -> Void) {
        let t0 = Date()
        let cache = (0 ..< model.numLayers).map { _ in KVCacheSimple() } as [KVCache]
        let chunk = [Int32](repeating: 1, count: prefillStep)        // realistic prefill width -> sorted MoE path
        _ = model(MLXArray(chunk)[.newAxis], cache: cache)
        eval(cache.flatMap { $0.innerState() })
        let y = model(MLXArray([Int32(1)])[.newAxis], cache: cache)  // one decode step -> decode path
        eval(y)                                                      // force evaluation (no scalar extraction)
        log(String(format: "kernels warmed in %.1f s", Date().timeIntervalSince(t0)))
    }

    func warmPrefix(log: (String) -> Void) {
        warmKernels(log: log)
        let pre = templatePrefix()
        guard pre.count > 64 else { return }
        let f = dir.appendingPathComponent("prefix_kv.safetensors"), ft = dir.appendingPathComponent("prefix_kv.json")
        let simple = (0 ..< model.numLayers).map { _ in KVCacheSimple() }
        let cache: [KVCache] = simple
        if let saved = try? JSONSerialization.jsonObject(with: Data(contentsOf: ft)) as? [Int], saved == pre,
           let arr = try? loadArrays(url: f) {
            for (i, c) in simple.enumerated() { c.state = [arr["k\(i)"]!, arr["v\(i)"]!] }
            eval(cache.flatMap { $0.innerState() })
            session = cache; sessionTokens = pre
            log("system prompt: \(pre.count) tokens loaded from cache")
            return
        }
        log("system prompt: \(pre.count) tokens, computing once…")
        let t0 = Date()
        var i = 0
        while i < pre.count {
            _ = model(MLXArray(pre[i ..< min(i + prefillStep, pre.count)].map { Int32($0) })[.newAxis], cache: cache)
            eval(cache.flatMap { $0.innerState() })
            i += prefillStep
        }
        var d: [String: MLXArray] = [:]
        for (k, c) in cache.enumerated() { let st = c.state; d["k\(k)"] = st[0]; d["v\(k)"] = st[1] }
        try? save(arrays: d, url: f)
        try? JSONSerialization.data(withJSONObject: pre).write(to: ft)
        session = cache; sessionTokens = pre
        log(String(format: "system prompt ready in %.1f s (saved)", Date().timeIntervalSince(t0)))
    }

    func resetSession() { session = nil; sessionTokens = [] }

    /// Roll the reusable session back to its first `n` tokens (drop the tail from the KV cache). Used after a
    /// turn that injected ephemeral context (memory/doc snippets) into the last message: we keep the clean
    /// prefix reusable and throw away the polluted tail, so the next ordinary answer still reuses the prefix
    /// instead of re-prefilling the whole conversation.
    func keepPrefix(_ n: Int) {
        guard let c = session, n >= 0, n < sessionTokens.count else { return }
        let extra = sessionTokens.count - n
        for x in c { _ = x.trim(extra) }
        sessionTokens = Array(sessionTokens.prefix(n))
    }

    func generate(ids: [Int], maxTokens: Int, temperature: Float = 0, reuse: Bool = false,
                  onToken: ([Int]) -> Bool) -> GenStats {
        var st = GenStats(); st.promptTokens = ids.count
        let (cache, reused) = cacheFor(ids, reuse: reuse)
        st.reusedTokens = reused
        let r0 = engine.stats()["read_bytes"] ?? 0
        func sample(_ logits: MLXArray) -> Int {
            let l = logits[0, -1]
            let y = temperature > 0 ? categorical(l * (1 / temperature)) : argMax(l, axis: -1)
            return y.item(Int.self)
        }
        var t0 = Date()
        // as les_core.Engine.generate: all but the last prompt token in chunks, then the last token alone
        var i = reused
        while i < ids.count - 1 {
            let chunk = ids[i ..< min(i + prefillStep, ids.count - 1)]
            _ = model(MLXArray(chunk.map { Int32($0) })[.newAxis], cache: cache)
            eval(cache.flatMap { $0.innerState() })
            i += prefillStep
        }
        let lg0 = model(MLXArray([Int32(ids.last!)])[.newAxis], cache: cache)
        firstLogits = lg0[0, -1].asType(.float32); eval(firstLogits!)
        var y = sample(lg0)
        st.prefillS = Date().timeIntervalSince(t0)
        let rDecode0 = engine.stats()["read_bytes"] ?? 0
        let s0 = engine.stats()
        var out = [y]
        st.peakFootprint = footprintBytes()
        t0 = Date()
        while out.count < maxTokens, !eos.contains(y), onToken(out) {
            y = sample(model(MLXArray([Int32(y)])[.newAxis], cache: cache))
            out.append(y)
            st.peakFootprint = max(st.peakFootprint, footprintBytes())
        }
        _ = onToken(out)
        st.decodeS = Date().timeIntervalSince(t0)
        st.newTokens = out.count
        st.readBytes = (engine.stats()["read_bytes"] ?? 0) - r0
        let s1 = engine.stats()
        st.decodeReadBytes = (s1["read_bytes"] ?? 0) - rDecode0
        let dh = (s1["hit"] ?? 0) - (s0["hit"] ?? 0), dp = (s1["prefetch_hit"] ?? 0) - (s0["prefetch_hit"] ?? 0)
        let dm = (s1["miss"] ?? 0) - (s0["miss"] ?? 0), dw = (s1["prefetch_wasted"] ?? 0) - (s0["prefetch_wasted"] ?? 0)
        let tot = Double(max(1, dh + dp + dm))
        st.decodeHitPct = 100 * Double(dh) / tot; st.decodePfHitPct = 100 * Double(dp) / tot
        st.decodeMissPct = 100 * Double(dm) / tot; st.decodeWasted = dw
        lastTokens = out
        if reuse { session = cache; sessionTokens = ids + out.dropLast() }
        return st
    }

    /// Continue the answer that just finished at the token cap, without re-running the prompt: feed the
    /// last produced token back into the kept session cache and keep decoding. `lastTokens` becomes the
    /// FULL answer (previous + new). Needs a session from a prior `generate(reuse: true)` and a non-EOS
    /// last token; otherwise returns empty stats (newTokens == 0). `onToken` receives the full token list.
    func continueGenerate(maxTokens: Int, temperature: Float = 0, onToken: ([Int]) -> Bool) -> GenStats {
        var st = GenStats()
        guard let cache = session, let last = lastTokens.last, !eos.contains(last) else { return st }
        func sample(_ logits: MLXArray) -> Int {
            let l = logits[0, -1]
            let y = temperature > 0 ? categorical(l * (1 / temperature)) : argMax(l, axis: -1)
            return y.item(Int.self)
        }
        var out = lastTokens
        var y = last
        let start = out.count
        let promptLen = max(0, sessionTokens.count - (start - 1))   // session = prompt + out.dropLast()
        let prompt = Array(sessionTokens.prefix(promptLen))
        st.promptTokens = sessionTokens.count
        st.peakFootprint = footprintBytes()
        let t0 = Date()
        while out.count < start + maxTokens, !eos.contains(y), onToken(out) {
            y = sample(model(MLXArray([Int32(y)])[.newAxis], cache: cache))
            out.append(y)
            st.peakFootprint = max(st.peakFootprint, footprintBytes())
        }
        _ = onToken(out)
        st.decodeS = Date().timeIntervalSince(t0)
        st.newTokens = out.count - start + 1      // tokens added by this continuation (for tok/s)
        lastTokens = out
        session = cache; sessionTokens = prompt + out.dropLast()
        return st
    }
    var lastTokens: [Int] = []
    lazy var gigaHead: String = (try? String(contentsOf: dir.appendingPathComponent("chat_head.txt"), encoding: .utf8)) ?? ""
    var firstLogits: MLXArray?

    /// Engine vs on-device stock reference (complete expert tensors per layer), greedy, same input ids.
    func refCheck(questions: [String], tokens: Int, log: (String) -> Void) -> [[String: Any]] {
        var out: [[String: Any]] = []
        for q in questions {
            let ids = chatIds([(role: "user", content: q)])
            engine.reference = false
            _ = generate(ids: ids, maxTokens: tokens) { _ in true }
            let eTok = lastTokens, eLog = firstLogits!
            engine.reference = true
            _ = generate(ids: ids, maxTokens: tokens) { _ in true }
            engine.reference = false
            let rTok = lastTokens, rLog = firstLogits!
            let maxd = abs(eLog - rLog).max().item(Float.self)
            let first = zip(eTok, rTok).enumerated().first { $0.element.0 != $0.element.1 }?.offset
            log("REF \(q.prefix(30)): tokens engine vs on-device stock \(first == nil && eTok.count == rTok.count ? "IDENTICAL" : "differ at \(first ?? -1)"); first-step logits max|diff| \(maxd)")
            out.append(["q": q, "ids": ids, "engine": eTok, "reference": rTok, "first_logits_maxdiff": maxd, "first_diff": first ?? -1])
        }
        return out
    }

    // MARK: on-device tests

    func runTests(log: (String) -> Void, stop: () -> Bool = { false }) -> [String: Any] {
        var res: [String: Any] = ["device": "iPhone", "slots": slots, "app_limit_at_start_GiB": availAtStart]
        let ref = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("reference.json")))) as? [String: [String: Any]] ?? [:]
        let quick = ProcessInfo.processInfo.arguments.contains("--quick")
        log("thermal state at start: \(ProcessInfo.processInfo.thermalState.rawValue) (0 nominal, 1 fair, 2 serious, 3 critical)")
        var exact: [[String: Any]] = []
        for name in (quick ? [] : ref.keys.sorted()) {
            if stop() { log("tests stopped"); return res }
            let r = ref[name]!
            let ids = (r["ids"] as! [Int]), want = (r["tokens"] as! [Int])
            let mine = chatIds([("user", r["prompt"] as! String)])
            _ = generate(ids: ids, maxTokens: want.count) { _ in !stop() }
            let got = lastTokens
            let same = got == want
            let firstDiff = zip(got, want).enumerated().first { $0.element.0 != $0.element.1 }?.offset
            log("\(name): template ids \(mine == ids ? "identical" : "DIFFERENT"), tokens vs Mac stock mlx-lm \(same ? "IDENTICAL" : "differ at \(firstDiff ?? -1)") (\(got.count))")
            exact.append(["prompt": name, "template_ids_identical": mine == ids, "tokens_identical": same,
                          "first_diff": firstDiff ?? -1, "tokens": got])
        }
        res["exactness"] = exact
        var speed: [[String: Any]] = []
        for rep in 0 ..< (quick ? 1 : 2) {
            for name in ref.keys.sorted() {
                if stop() { log("tests stopped"); return res }
                let ids = ref[name]!["ids"] as! [Int]
                let s = generate(ids: ids, maxTokens: 128) { _ in !stop() }
                let gbt = Double(s.readBytes) / 1e9 / Double(max(1, s.newTokens))
                log(String(format: "[thermal %d] %@ r%d: decode %.2f tok/s, prefill %.1f tok/s (%d tok), decode %.3f GB/tok (hit %.0f%%, prefetch hit %.0f%%, miss %.0f%%, wasted %lld), footprint %.2f GiB",
                           ProcessInfo.processInfo.thermalState.rawValue, name, rep, s.decodeTokS, s.prefillTokS, s.promptTokens, s.decodeGBPerTok, s.decodeHitPct,
                           s.decodePfHitPct, s.decodeMissPct, s.decodeWasted, Double(s.peakFootprint) / 1073741824))
                speed.append(["prompt": name, "rep": rep, "decode_tok_s": s.decodeTokS, "prefill_tok_s": s.prefillTokS,
                              "new_tokens": s.newTokens, "GB_per_token": gbt, "decode_GB_per_token": s.decodeGBPerTok,
                              "decode_hit_pct": s.decodeHitPct, "decode_prefetch_hit_pct": s.decodePfHitPct, "decode_miss_pct": s.decodeMissPct, "footprint_peak_GiB": Double(s.peakFootprint) / 1073741824])
            }
        }
        res["speed"] = speed
        let d = speed.map { $0["decode_tok_s"] as! Double }
        res["decode_tok_s_mean"] = d.reduce(0, +) / Double(max(1, d.count))
        res["thermal_state"] = ProcessInfo.processInfo.thermalState.rawValue
        res["engine_stats"] = engine.stats()
        log(String(format: "MEAN decode %.2f tok/s", res["decode_tok_s_mean"] as! Double))
        return res
    }
}
