// Memory stages 2 and 3 (pure Foundation, also compiled into the Mac harness):
//   - facts about the user: the model proposes them after an answer, the user confirms / rejects / edits / forgets
//     them in Settings; every fact links to the chat it came from and keeps its own history of changes;
//   - injection: confirmed facts go into the system message (cached), and up to 3 related past chats
//     (found by words of the question) go into a hidden note on the latest question.
//
// Files (next to the chat memory, exported with it):
//   memory/facts.json           current facts (proposed + confirmed) with their history
//   memory/facts_rejected.json  hashes of rejected facts, so the same fact is not proposed again
//   memory/log.jsonl            ops on facts are logged by id only: "forget" leaves no text behind
import CryptoKit
import Foundation

/// UI and prompt language: English unless the user picked Russian in Settings.
enum Lang {
    static var ru: Bool { UserDefaults.standard.string(forKey: "lang") == "ru" }
    static var locale: Locale { Locale(identifier: ru ? "ru_RU" : "en_US") }
}
func tr(_ en: String, _ ru: String) -> String { Lang.ru ? ru : en }

struct FactEvent: Codable, Equatable {
    var op: String          // proposed | confirmed | edited | added
    var date: Date
    var text: String?       // new text for "edited", original for "proposed"/"added"
}

struct Fact: Identifiable, Codable, Equatable {
    var id: String
    var text: String
    var status: String      // proposed | confirmed
    var sourceChat: String?
    var sourceTitle: String?
    var created: Date
    var updated: Date
    var history: [FactEvent]
}

extension MemoryStore {
    private var factsURL: URL { root.appendingPathComponent("facts.json") }
    private var rejectedURL: URL { root.appendingPathComponent("facts_rejected.json") }
    private static let enc: JSONEncoder = { let e = JSONEncoder(); e.dateEncodingStrategy = .iso8601; e.outputFormatting = [.sortedKeys, .prettyPrinted]; return e }()
    private static let dec: JSONDecoder = { let d = JSONDecoder(); d.dateDecodingStrategy = .iso8601; return d }()

    func loadFacts() -> [Fact] {
        guard let d = try? Data(contentsOf: factsURL), let v = try? Self.dec.decode([Fact].self, from: d) else { return [] }
        return v.sorted { $0.updated > $1.updated }
    }
    private func saveFacts(_ f: [Fact]) {
        if let d = try? Self.enc.encode(f) { try? d.write(to: factsURL, options: .atomic) }
    }
    private func rejected() -> Set<String> {
        guard let d = try? Data(contentsOf: rejectedURL), let v = try? JSONDecoder().decode([String].self, from: d) else { return [] }
        return Set(v)
    }
    private func addRejected(_ h: String) {
        var r = rejected(); r.insert(h)
        if let d = try? JSONEncoder().encode(r.sorted()) { try? d.write(to: rejectedURL, options: .atomic) }
    }

    /// Adds new proposals, skipping ones already known (same or contained text) or rejected before.
    @discardableResult
    func proposeFacts(_ texts: [String], chat: String?, title: String?) -> [Fact] {
        var all = loadFacts()
        let rej = rejected()
        var added: [Fact] = []
        for t in texts {
            let n = MemoryAI.norm(t)
            guard n.count >= 4, !rej.contains(MemoryAI.hash(n)) else { continue }
            if all.contains(where: { let m = MemoryAI.norm($0.text); return m == n || m.contains(n) || n.contains(m) }) { continue }
            let now = Date()
            let f = Fact(id: UUID().uuidString, text: t, status: "proposed", sourceChat: chat, sourceTitle: title,
                         created: now, updated: now, history: [FactEvent(op: "proposed", date: now, text: t)])
            all.append(f); added.append(f)
            log(["op": "fact_proposed", "fact": f.id, "chat": chat ?? NSNull()])
        }
        if !added.isEmpty { saveFacts(all) }
        return added
    }

    func addFact(_ text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty else { return }
        var all = loadFacts()
        let now = Date()
        let f = Fact(id: UUID().uuidString, text: t, status: "confirmed", sourceChat: nil, sourceTitle: nil,
                     created: now, updated: now, history: [FactEvent(op: "added", date: now, text: t)])
        all.append(f); saveFacts(all)
        log(["op": "fact_added", "fact": f.id])
    }

    func confirmFact(_ id: String) {
        var all = loadFacts()
        guard let i = all.firstIndex(where: { $0.id == id }) else { return }
        all[i].status = "confirmed"; all[i].updated = Date()
        all[i].history.append(FactEvent(op: "confirmed", date: Date(), text: nil))
        saveFacts(all)
        log(["op": "fact_confirmed", "fact": id])
    }

    func editFact(_ id: String, text: String) {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        var all = loadFacts()
        guard !t.isEmpty, let i = all.firstIndex(where: { $0.id == id }), all[i].text != t else { return }
        all[i].text = t; all[i].updated = Date()
        all[i].history.append(FactEvent(op: "edited", date: Date(), text: t))
        saveFacts(all)
        log(["op": "fact_edited", "fact": id])
    }

    /// Rejected proposal: gone, and only its hash is kept so it is not proposed again.
    func rejectFact(_ id: String) {
        var all = loadFacts()
        guard let f = all.first(where: { $0.id == id }) else { return }
        addRejected(MemoryAI.hash(MemoryAI.norm(f.text)))
        all.removeAll { $0.id == id }; saveFacts(all)
        log(["op": "fact_rejected", "fact": id])
    }

    /// "Forget": the fact and its whole history are erased; the log keeps only the id and the date.
    func forgetFact(_ id: String) {
        var all = loadFacts()
        guard let f = all.first(where: { $0.id == id }) else { return }
        addRejected(MemoryAI.hash(MemoryAI.norm(f.text)))
        all.removeAll { $0.id == id }; saveFacts(all)
        log(["op": "fact_forgotten", "fact": id])
    }
}

enum MemoryAI {
    static func norm(_ s: String) -> String {
        let l = s.lowercased().replacingOccurrences(of: "ё", with: "е")
        let kept = l.unicodeScalars.map { CharacterSet.alphanumerics.contains($0) ? Character($0) : " " }
        return String(kept).split(separator: " ").joined(separator: " ")
    }
    static func hash(_ s: String) -> String { SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined() }

    // MARK: stage 2 — proposing facts

    private static let firstPerson: Set<String> = [
        "я", "мне", "меня", "мной", "мой", "моя", "моё", "мое", "мои", "моего", "моей", "моих", "моим", "моему", "моими", "мою",
        "i", "im", "ive", "id", "my", "me", "mine", "myself",
    ]

    /// Cheap gate before asking the model: only messages where the user talks about themselves.
    static func worthAsking(_ userText: String) -> Bool {
        let t = userText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard t.count >= 12 else { return false }
        let words = norm(t.replacingOccurrences(of: "'", with: "").replacingOccurrences(of: "’", with: "")).split(separator: " ")
        return words.contains { firstPerson.contains(String($0)) }
    }

    /// The user's message is quoted in the ask (the model confused "my previous message" with its own answer and
    /// invented facts); two examples show that nothing is to be made up.
    static func extractAsk(ru: Bool, message: String) -> String {
        let m = clip(message, 600)
        return ru ? """
        Служебная задача, мне не отвечай. Вот моё сообщение: «\(m)»
        Выпиши факты обо мне, которые прямо сказаны в этом сообщении и полезны в будущих разговорах: имя, возраст, город, \
        работа, учёба, семья, питомцы, увлечения, предпочтения. Ничего не придумывай и не угадывай; имя пользователя пиши, только если он назвал своё имя. Факты о моих питомцах и \
        близких записывай как факты обо мне. Каждый факт — отдельной строкой, начиная с «- », в третьем лице.
        Пример: сообщение «Меня зовут Олег, я учитель из Перми, у моей дочки Оли есть кот Барсик» →
        - Пользователя зовут Олег
        - Пользователь работает учителем
        - Пользователь живёт в Перми
        - У пользователя есть дочь Оля
        - У пользователя есть кот Барсик
        Пример: сообщение «Как работает двигатель?» → НЕТ
        Пример: сообщение «Мне кажется, сегодня холодно» → НЕТ
        Если фактов обо мне в сообщении нет, ответь одним словом: НЕТ
        """ : """
        Internal task, do not reply to me. Here is my message: "\(m)"
        List facts about me that are stated directly in this message and are useful in future conversations: name, age, \
        city, job, studies, family, pets, hobbies, preferences. Do not invent or guess anything; give the user's name only if they said their own name. Write facts about my pets \
        and relatives as facts about me. One fact per line, starting with "- ", in the third person.
        Example: message "I'm Oliver, a teacher from Leeds, my daughter Ann has a cat named Tom" →
        - The user's name is Oliver
        - The user works as a teacher
        - The user lives in Leeds
        - The user has a daughter, Ann
        - The user has a cat named Tom
        Example: message "How does an engine work?" → NONE
        Example: message "I think it's cold today" → NONE
        If the message states no facts about me, answer with one word: NONE
        """
    }

    static func parseFacts(_ s: String, message: String? = nil) -> [String] {
        var out: [String] = []
        for raw in s.split(separator: "\n") {
            var l = raw.trimmingCharacters(in: .whitespaces)
            guard l.hasPrefix("-") || l.hasPrefix("•") || l.hasPrefix("*") || l.first?.isNumber == true else { continue }
            l = String(l.drop { "-•*0123456789.) ".contains($0) })
            l = l.trimmingCharacters(in: CharacterSet(charactersIn: " \"«»“”*"))
            if l.hasSuffix(".") { l.removeLast() }
            let n = norm(l)
            guard l.count >= 5, l.count <= 160, n != "нет", n != "none", !l.contains("["), !l.contains("<"), !l.contains("("),
                  !notAFact.contains(where: { n.contains($0) }) else { continue }
            if let message, !grounded(l, in: message) { continue }
            if !out.contains(where: { norm($0) == n }) { out.append(l) }
        }
        return Array(out.prefix(5))
    }

    /// What the model writes when it restates the question or a passing mood instead of a fact.
    private static let notAFact = ["asking", "asks", "wants to know", "wants an", "wants a ", "would like to know", "thinks", "is interested in how",
                                   "не указан", "неизвестно", "not specified", "not mentioned", "unknown", "спрашивает", "хочет узнать", "интересуется", "просит", "считает", "кажется", "задал вопрос", "задаёт вопрос", "задает вопрос"]

    private static func cyrillic(_ s: String) -> Bool { s.unicodeScalars.contains { (0x400 ... 0x4FF).contains($0.value) } }

    /// Guard against invented facts: every capitalised word (a name, a city) must occur in the user's message.
    /// Checked only when the fact and the message use the same alphabet (a translated name cannot be matched).
    static func grounded(_ fact: String, in message: String) -> Bool {
        let msgLetters = message.unicodeScalars.filter { CharacterSet.letters.contains($0) }
        let msgCyr = msgLetters.filter { (0x400 ... 0x4FF).contains($0.value) }.count * 2 > msgLetters.count
        guard cyrillic(fact) == msgCyr else { return true }
        let msg = norm(message).split(separator: " ").map(String.init)
        let words = fact.split { !$0.isLetter }.dropFirst()   // the first word is capitalised anyway
        for w in words where w.first?.isUppercase == true && w.count >= 3 {
            let key = norm(String(w.prefix(4)))               // Пермь / Перми, Андрей / Андрея
            if !msg.contains(where: { $0.hasPrefix(key) }) { return false }
        }
        return true
    }

    // MARK: deciding when to consult memory / documents

    /// The question explicitly reaches into the past or into a saved file. Only then do we look beyond the
    /// current chat — a fresh question is answered on its own, without dragging in earlier conversations.
    /// Two separate lists on purpose: asking to recall a past CONVERSATION must not drag in document fragments,
    /// and asking about a FILE must not drag in old chats.
    private static let chatRecallWords = [
        "помн", "вспомн", "напомн", "раньше", "ранее", "в прошл", "мы обсужда", "обсуждали",
        "ты говорил", "ты сказал", "ты писал", "я тебе говорил", "я говорил", "я рассказыва", "как в прошл",
        "недавно", "на днях", "в тот раз", "тогда ты", "уже спрашивал", "уже обсужда",
        "remember", "recall", "earlier", "previously", "last time", "we discussed", "you said", "you told",
        "i told you", "i mentioned", "before you", "as we",
    ]
    private static let docRecallWords = [
        "документ", "в файле", "по файлу", "тот файл", "этот файл", "из файла", "в pdf", "в пдф", "в докум",
        "по докум", "из докум", "что я отправля", "что я скидыва", "что я прикрепля", "в тексте, который",
        "document", "the file", "in the pdf", "the pdf", "from the doc", "in the doc", "attached", "i sent you",
    ]
    /// True if the user asks us to look back at past chats.
    static func wantsPastChats(_ text: String) -> Bool {
        let t = text.lowercased()
        return chatRecallWords.contains { t.contains($0) }
    }
    /// True if the user refers to a saved/attached document or file.
    static func wantsDocs(_ text: String) -> Bool {
        let t = text.lowercased()
        return docRecallWords.contains { t.contains($0) }
    }

    // MARK: stage 3 — using memory in answers

    /// Confirmed facts for the system message, newest first, about 300–500 tokens at most.
    static func factsBlock(_ facts: [Fact], ru: Bool, maxChars: Int = 1500) -> String? {
        var lines: [String] = [], n = 0
        for f in facts where f.status == "confirmed" {
            let l = "- " + f.text
            if n + l.count > maxChars { break }
            lines.append(l); n += l.count + 1
        }
        guard !lines.isEmpty else { return nil }
        let head = ru ? "Что ты знаешь о собеседнике (он сам рассказал раньше; используй, когда это к месту, не перечисляй без просьбы):"
                      : "What you know about the user (they told you earlier; use it when relevant, do not list it unprompted):"
        return head + "\n" + lines.joined(separator: "\n")
    }

    private static let stop: Set<String> = [
        "это", "как", "что", "чтобы", "когда", "где", "почему", "зачем", "какой", "какая", "какие", "какое", "такое", "есть",
        "было", "будет", "можно", "нужно", "пожалуйста", "расскажи", "напиши", "скажи", "объясни", "сделай", "придумай",
        "меня", "мне", "тебя", "тебе", "него", "неё", "нее", "очень", "просто", "только", "ещё", "еще", "тоже", "также",
        "если", "или", "для", "про", "после", "перед", "между", "всё", "все", "весь", "этот", "эта", "эти", "того", "этого",
        "свой", "своя", "твой", "давай", "хочу", "могу", "может", "привет", "спасибо", "сколько", "будь", "добрый",
        "what", "when", "where", "which", "about", "there", "their", "would", "could", "should", "please", "tell", "write",
        "explain", "make", "with", "from", "that", "this", "have", "your", "know", "like", "just", "some", "into", "them",
        "then", "than", "also", "does", "want", "thanks", "hello", "much", "many", "give",
    ]

    static func stems(_ text: String) -> Set<String> {
        var s = Set<String>()
        for w in norm(text).split(separator: " ") where w.count >= 4 && !stop.contains(String(w)) && !w.allSatisfy(\.isNumber) {
            s.insert(w.count > 5 ? String(w.prefix(5)) : String(w))
        }
        return s
    }

    /// Up to `limit` past chats that share words with the question: a title match weighs 3, a dialog match 1;
    /// a chat needs a title match or at least two different words in its text.
    static func related(query: String, chats: [ChatMeta], exclude: String?, messages: (ChatMeta) -> [Msg],
                        limit: Int = 3) -> [(meta: ChatMeta, msgs: [Msg])] {
        let q = stems(query)
        guard !q.isEmpty else { return [] }
        // semantic ranking on-device (NLEmbedding): catches chats related by meaning, not just exact words.
        // Falls back to the keyword score alone when no embedding is available for the language.
        let emb = DocStore.embedding(for: query)
        let qv = DocStore.embed(String(query.prefix(300)), emb)
        var scored: [(Double, ChatMeta, [Msg])] = []
        for m in chats where m.id != exclude && m.count >= 2 {
            let ms = messages(m)
            let inTitle = q.intersection(stems(m.title)).count
            let inText = q.intersection(stems(ms.map(\.text).joined(separator: " "))).count
            var sem = 0.0
            if !qv.isEmpty {
                let rep = m.title + " " + (ms.first { $0.role == "user" }?.text ?? "")
                let rv = DocStore.embed(String(rep.prefix(300)), emb)
                if !rv.isEmpty { sem = Double(DocStore.cosine(qv, rv)) }
            }
            guard inTitle > 0 || inText >= 2 || sem > 0.4 else { continue }   // keyword OR strong meaning match
            scored.append((Double(inTitle * 3 + inText) + sem * 10, m, ms))
        }
        return scored.sorted { $0.0 != $1.0 ? $0.0 > $1.0 : $0.1.updated > $1.1.updated }.prefix(limit).map { ($0.1, $0.2) }
    }

    static func clip(_ s: String, _ n: Int) -> String {
        let one = s.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "**", with: "")
        return one.count > n ? String(one.prefix(n)) + "…" : one
    }

    /// Hidden note appended to the latest question (not saved in the chat, not shown to the user).
    static func relatedNote(_ rel: [(meta: ChatMeta, msgs: [Msg])], ru: Bool) -> String? {
        guard !rel.isEmpty else { return nil }
        let df = DateFormatter(); df.locale = Locale(identifier: ru ? "ru_RU" : "en_US"); df.dateFormat = "d MMM"
        var lines: [String] = []
        for r in rel {
            let q = r.msgs.first { $0.role == "user" }?.text ?? ""
            let a = r.msgs.first { $0.role == "assistant" }?.text ?? ""
            lines.append(ru ? "— «\(r.meta.title)» (\(df.string(from: r.meta.updated))): вопрос «\(clip(q, 120))», ответ «\(clip(a, 200))»"
                            : "— \"\(r.meta.title)\" (\(df.string(from: r.meta.updated))): question \"\(clip(q, 120))\", answer \"\(clip(a, 200))\"")
        }
        return ru ? "\n\n[Справка из памяти, пользователь её не видит. Раньше вы обсуждали:\n" + lines.joined(separator: "\n")
                    + "\nИспользуй это, только если относится к вопросу.]"
                  : "\n\n[Memory note, hidden from the user. Earlier you discussed:\n" + lines.joined(separator: "\n")
                    + "\nUse this only if it is relevant to the question.]"
    }
}
