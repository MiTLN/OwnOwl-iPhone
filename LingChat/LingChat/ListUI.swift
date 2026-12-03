// Home screen (list of chats, messenger style), settings, persona and the "What I know about you" memory screen.
import SwiftUI
import UniformTypeIdentifiers

struct RootView: View {
    @EnvironmentObject var vm: ChatVM
    @Environment(\.scenePhase) private var phase
    var body: some View {
        NavigationStack(path: $vm.path) {
            ChatListView()
                .navigationDestination(for: String.self) { _ in
                    ChatView().toolbar(.hidden, for: .navigationBar)
                }
        }
        .environment(\.locale, Locale(identifier: vm.lang == "ru" ? "ru_RU" : "en_US"))
        .sheet(isPresented: $vm.showModels) {
            NavigationStack {
                ModelsView(firstLaunch: true).environmentObject(vm)
                    .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(tr("Done", "Готово")) { vm.showModels = false } } }
            }
        }
        // iOS gives a background app no GPU: on leaving, stop the answer (text so far is kept) and unload
        // the model from RAM; on returning, reload it.
        .onChange(of: phase) { _, p in
            switch p {
            case .background: vm.enterBackground()
            case .active:     vm.enterForeground()
            default: break
            }
        }
        .overlay { if vm.expired { ExpiredView() } }
    }
}

/// Shown only in a public test build once it is past its date. No data is touched.
struct ExpiredView: View {
    var body: some View {
        ZStack {
            LinearGradient(colors: [Palette.bgTop, Palette.bgBottom], startPoint: .top, endPoint: .bottom).ignoresSafeArea()
            VStack(spacing: 16) {
                Image(systemName: "clock.badge.exclamationmark").font(.system(size: 54)).foregroundStyle(Palette.meta)
                Text(tr("Test version expired", "Тестовая версия истекла")).font(.title2.weight(.semibold))
                Text(tr("Thanks for testing OwnOwl. This trial build has reached its time limit. Please get a newer build to keep using the app. Your chats on the phone are untouched.",
                        "Спасибо, что протестировали OwnOwl. Срок этой пробной сборки истёк. Чтобы продолжить, установите более новую сборку. Ваши чаты на телефоне сохранены."))
                    .font(.subheadline).foregroundStyle(Palette.meta).multilineTextAlignment(.center).padding(.horizontal, 36)
                if !TestGuard.fingerprint.isEmpty {
                    Text(TestGuard.fingerprint).font(.caption2.monospaced()).foregroundStyle(Palette.meta.opacity(0.6)).padding(.top, 8)
                }
            }
        }
    }
}

struct Avatar: View {
    let model: String
    let letter: String
    var size: CGFloat = 54
    var body: some View {
        ZStack {
            Circle().fill(LinearGradient(colors: model == "giga" ? [Color(light: 0x21A038, dark: 0x21A038), Color(light: 0x0FA8E0, dark: 0x0FA8E0)]
                                         : model == "gemma" ? [Color(light: 0x4285F4, dark: 0x4285F4), Color(light: 0x9B72CB, dark: 0x9B72CB)]
                                                                 : [Color(light: 0xF2A35E, dark: 0xF2A35E), Color(light: 0xE0565B, dark: 0xE0565B)],
                                         startPoint: .topLeading, endPoint: .bottomTrailing))
            Text(letter.uppercased()).font(.system(size: size * 0.42, weight: .semibold)).foregroundStyle(.white)
        }.frame(width: size, height: size)
    }
}

func shortDate(_ d: Date) -> String {
    let c = Calendar.current, loc = Lang.locale
    if c.isDateInToday(d) { return d.formatted(.dateTime.hour().minute().locale(loc)) }
    if let w = c.dateComponents([.day], from: d, to: Date()).day, w < 7 {
        return d.formatted(.dateTime.weekday(.abbreviated).locale(loc))
    }
    return d.formatted(.dateTime.day(.twoDigits).month(.twoDigits).year(.twoDigits).locale(loc))
}

struct ChatListRow: View {
    let m: ChatMeta
    let lang: String          // re-render when the language changes
    var body: some View {
        HStack(spacing: 12) {
            Avatar(model: m.model, letter: String(m.title.first.map(String.init) ?? "?"))
            VStack(alignment: .leading, spacing: 3) {
                HStack(alignment: .firstTextBaseline) {
                    Text(m.title).font(.system(size: 16, weight: .semibold)).lineLimit(1)
                    Spacer(minLength: 6)
                    Text(shortDate(m.updated)).font(.system(size: 14)).foregroundStyle(Palette.meta)
                }
                (Text(m.previewFromUser ? tr("You: ", "Вы: ") : "").foregroundColor(.primary) +
                 Text(m.preview.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "**", with: "")))
                    .font(.system(size: 15)).foregroundStyle(Palette.meta).lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(.vertical, 4)
        .contentShape(Rectangle())
    }
}

struct ChatListView: View {
    @EnvironmentObject var vm: ChatVM
    @State private var query = ""
    @State private var toDelete: ChatMeta?

    private var shown: [ChatMeta] { query.isEmpty ? vm.chats : vm.store.search(query, in: vm.chats) }

    var body: some View {
        List {
            if vm.models.isEmpty {
                Button { vm.showModels = true } label: {
                    Label(tr("Download a model to start", "Скачайте модель, чтобы начать"), systemImage: "arrow.down.circle")
                }
                .listRowSeparator(.hidden)
            } else if vm.rt == nil || vm.testing {
                HStack(spacing: 10) {
                    ProgressView()
                    Text(vm.status).font(.system(size: 14)).foregroundStyle(Palette.meta)
                    Spacer()
                    if vm.testing { Button(tr("Stop", "Стоп")) { vm.stop.set(true) }.font(.system(size: 14)) }
                }
                .listRowSeparator(.hidden)
            }
            if shown.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "bubble.left.and.bubble.right").font(.system(size: 40)).foregroundStyle(Palette.meta)
                    Text(query.isEmpty ? tr("No chats yet", "Чатов пока нет") : tr("Nothing found", "Ничего не найдено"))
                        .font(.system(size: 17, weight: .semibold))
                    if query.isEmpty {
                        Text(tr("Tap ✎ at the top right to start. The model runs right on your phone, no internet needed.",
                                "Нажмите ✎ справа сверху, чтобы начать. Модель работает прямо на телефоне, без интернета."))
                            .font(.system(size: 14)).foregroundStyle(Palette.meta).multilineTextAlignment(.center)
                    }
                }
                .frame(maxWidth: .infinity).padding(.top, 60).listRowSeparator(.hidden)
            }
            ForEach(shown) { m in
                Button { vm.open(m) } label: { ChatListRow(m: m, lang: vm.lang) }
                    .buttonStyle(.plain)
                    .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                        Button(role: .destructive) { toDelete = m } label: { Label(tr("Delete", "Удалить"), systemImage: "trash") }
                    }
                    .contextMenu {   // long press
                        Button { vm.open(m) } label: { Label(tr("Open", "Открыть"), systemImage: "bubble.left") }
                        Button(role: .destructive) { toDelete = m } label: { Label(tr("Delete chat", "Удалить чат"), systemImage: "trash") }
                    }
                    .listRowInsets(EdgeInsets(top: 4, leading: 12, bottom: 4, trailing: 14))
            }
        }
        .listStyle(.plain)
        .searchable(text: $query, prompt: tr("Search chats", "Поиск по чатам"))
        .navigationTitle(tr("Chats", "Чаты"))
        .toolbar {
            ToolbarItem(placement: .topBarLeading) {
                Button { vm.showSettings = true } label: {
                    Image(systemName: "gearshape")
                        .overlay(alignment: .topTrailing) {
                            if !vm.proposedFacts.isEmpty { Circle().fill(.red).frame(width: 9, height: 9).offset(x: 4, y: -3) }
                        }
                }
            }
            ToolbarItem(placement: .topBarTrailing) {
                Button { vm.newChat() } label: { Image(systemName: "square.and.pencil") }
            }
        }
        .sheet(isPresented: $vm.showSettings) { SettingsView().environmentObject(vm) }
        .confirmationDialog(tr("Delete the chat “\(toDelete?.title ?? "")” for good?", "Удалить чат «\(toDelete?.title ?? "")» навсегда?"),
                            isPresented: Binding(get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }),
                            titleVisibility: .visible) {
            Button(tr("Delete", "Удалить"), role: .destructive) { if let m = toDelete { vm.delete(m) }; toDelete = nil }
            Button(tr("Cancel", "Отмена"), role: .cancel) { toDelete = nil }
        } message: {
            Text(tr("The chat and all its saved versions will be erased from the phone.", "Чат и все его сохранённые версии будут стёрты с телефона."))
        }
    }
}

struct ExportFile: Identifiable { let url: URL; var id: String { url.path } }

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}

struct SettingsView: View {
    @EnvironmentObject var vm: ChatVM
    @Environment(\.dismiss) private var dismiss
    @State private var export: ExportFile?
    @State private var exportFailed = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker(tr("Language", "Язык"), selection: $vm.lang) {
                        Text("English").tag("en"); Text("Русский").tag("ru")
                    }
                } header: { Text(tr("Language", "Язык")) } footer: {
                    Text(tr("The app's language, and the language the assistant answers in by default.",
                            "Язык приложения и язык, на котором собеседник отвечает по умолчанию."))
                }

                Section {
                    ForEach(vm.models, id: \.self) { m in
                        Button { vm.switchTo(m) } label: {
                            HStack(spacing: 12) {
                                Avatar(model: m, letter: String(ChatVM.name(m).prefix(1)), size: 34)
                                VStack(alignment: .leading) {
                                    Text(ChatVM.name(m)).foregroundStyle(.primary)
                                    Text(ChatVM.langs(m)).font(.caption).foregroundStyle(Palette.meta)
                                }
                                Spacer()
                                if m == vm.current {
                                    if vm.rt == nil { ProgressView() } else { Image(systemName: "checkmark").foregroundStyle(Palette.accent) }
                                }
                            }
                        }
                    }
                    Picker(tr("Show answers", "Показывать ответ"), selection: $vm.paceMode) {
                        Text(tr("Auto", "Авто")).tag("auto")
                        Text(tr("Word by word", "По словам")).tag("words")
                        Text(tr("By sentence", "По предложениям")).tag("sentences")
                    }
                    NavigationLink { ModelsView().environmentObject(vm) } label: {
                        Label(tr("Download or delete models", "Скачать или удалить модели"), systemImage: "arrow.down.circle")
                    }
                } header: { Text(tr("Model", "Модель")) } footer: {
                    Text(tr("The model runs on the phone without internet. Switching models reloads it, which takes a few seconds. Auto: a slow model (under 5 words/s) shows whole sentences; you can write any time, and the answer stops.",
                            "Модель работает на телефоне без интернета. При смене модели она загружается заново, это несколько секунд. Авто: медленная модель (меньше 5 слов/с) показывает ответ целыми предложениями; писать можно в любой момент — ответ остановится."))
                }

                Section {
                    NavigationLink { PersonaView().environmentObject(vm) } label: {
                        HStack(spacing: 12) {
                            Avatar(model: vm.current, letter: String(vm.displayName.prefix(1)), size: 34)
                            VStack(alignment: .leading) {
                                Text(vm.displayName)
                                Text(vm.aiName.isEmpty ? tr("name and personality not set", "имя и характер не заданы")
                                     : (vm.aiGender == "f" ? tr("female", "женский род") : vm.aiGender == "m" ? tr("male", "мужской род") : tr("gender not set", "род не указан")))
                                    .font(.caption).foregroundStyle(Palette.meta)
                            }
                        }
                    }
                } header: { Text(tr("Assistant", "Собеседник")) }

                Section(tr("Memory", "Память")) {
                    NavigationLink {
                        FactsView(onOpenChat: { vm.openFromSettings($0) }).environmentObject(vm)
                    } label: {
                        HStack {
                            Label(tr("What I know about you", "Что я о вас знаю"), systemImage: "person.text.rectangle")
                            Spacer()
                            if !vm.proposedFacts.isEmpty {
                                Text("\(vm.proposedFacts.count)").font(.caption.weight(.semibold)).foregroundStyle(.white)
                                    .padding(.horizontal, 7).padding(.vertical, 2).background(Capsule().fill(.red))
                            } else if !vm.confirmedFacts.isEmpty {
                                Text("\(vm.confirmedFacts.count)").foregroundStyle(Palette.meta)
                            }
                        }
                    }
                    NavigationLink { DocsView().environmentObject(vm) } label: {
                        HStack {
                            Label(tr("Documents", "Документы"), systemImage: "doc.text.magnifyingglass")
                            Spacer()
                            if !vm.indexedDocs.isEmpty { Text("\(vm.indexedDocs.count)").foregroundStyle(Palette.meta) }
                        }
                    }
                    LabeledContent(tr("Chats saved", "Чатов сохранено"), value: "\(vm.chats.count)")
                    LabeledContent(tr("Size", "Занимает"), value: ByteCountFormatter.string(fromByteCount: vm.store.sizeBytes, countStyle: .file))
                }

                Section {
                    Button {
                        if let u = vm.store.exportArchive() { export = ExportFile(url: u) } else { exportFailed = true }
                    } label: { Label(tr("Export data", "Экспорт данных"), systemImage: "square.and.arrow.up") }
                } header: { Text(tr("Data", "Данные")) } footer: {
                    Text(tr("One archive with all chats, facts and the history of changes. Send it to a Mac with AirDrop or keep it in iCloud Drive (“Save to Files”).",
                            "Один архив со всеми чатами, фактами и историей изменений. Его можно отправить на Mac через AirDrop или сохранить в iCloud Drive («Сохранить в Файлы»)."))
                }

                Section(tr("For developers", "Для разработчика")) {
                    Button { dismiss(); Task.detached { await vm.runTests() } } label: { Label(tr("Speed test", "Тест скорости"), systemImage: "speedometer") }
                        .disabled(vm.busy || vm.rt == nil)
                    NavigationLink {
                        ScrollView { Text(vm.log).font(.system(size: 11, design: .monospaced)).frame(maxWidth: .infinity, alignment: .leading).padding() }
                            .navigationTitle(tr("Log", "Журнал")).navigationBarTitleDisplayMode(.inline)
                    } label: { Label(tr("Log", "Журнал"), systemImage: "doc.text") }
                }
            }
            .navigationTitle(tr("Settings", "Настройки"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(tr("Done", "Готово")) { dismiss() } } }
            .sheet(item: $export) { f in ShareSheet(items: [f.url]).presentationDetents([.medium, .large]) }
            .alert(tr("Could not build the archive", "Не удалось собрать архив"), isPresented: $exportFailed) { Button("OK", role: .cancel) {} }
        }
        .environment(\.locale, Locale(identifier: vm.lang == "ru" ? "ru_RU" : "en_US"))
    }
}

struct PersonaView: View {
    @EnvironmentObject var vm: ChatVM
    var body: some View {
        Form {
            Section {
                LabeledContent(tr("Name", "Имя")) {
                    TextField(ChatVM.name(vm.current), text: $vm.aiName).multilineTextAlignment(.trailing)
                }
                Picker(tr("Gender", "Род"), selection: $vm.aiGender) {
                    Text(tr("Female", "Женский")).tag("f"); Text(tr("Male", "Мужской")).tag("m"); Text(tr("Not set", "Не указан")).tag("")
                }
                TextField(tr("Personality and style (optional)", "Характер и стиль (необязательно)"), text: $vm.aiStyle, axis: .vertical).lineLimit(2 ... 5)
            } header: { Text(tr("Assistant", "Собеседник")) } footer: {
                Text(tr("For example: “cheerful, informal, keeps answers short”. The model stays the same; only how it calls itself and behaves changes.",
                        "Например: «весёлая, общается на ты, отвечает коротко». Модель та же, меняется только то, как она себя называет и ведёт."))
            }
            Section {
                LabeledContent(tr("Your name", "Ваше имя")) {
                    TextField(tr("optional", "необязательно"), text: $vm.userName).multilineTextAlignment(.trailing)
                }
                Picker(tr("Your gender", "Ваш род"), selection: $vm.userGender) {
                    Text(tr("Female", "Женский")).tag("f"); Text(tr("Male", "Мужской")).tag("m"); Text(tr("Not set", "Не указан")).tag("")
                }
            } header: { Text(tr("About you", "О вас")) } footer: {
                Text(tr("So the assistant addresses you correctly.", "Чтобы собеседник правильно к вам обращался."))
            }
            Section {
                Button(tr("Reset", "Сбросить"), role: .destructive) {
                    vm.aiName = ""; vm.aiGender = ""; vm.aiStyle = ""; vm.userName = ""; vm.userGender = ""
                }
            } footer: { Text(tr("Applies to every chat from the next message.", "Применяется ко всем чатам со следующего сообщения.")) }
        }
        .navigationTitle(tr("Assistant", "Собеседник")).navigationBarTitleDisplayMode(.inline)
    }
}

/// Memory stage 2: facts the model proposed (confirm / reject), remembered facts (edit / forget), manual facts,
/// a link to the source chat, and each fact's history of changes.
struct FactsView: View {
    @EnvironmentObject var vm: ChatVM
    var onOpenChat: (String) -> Void
    @State private var newFact = ""
    @State private var editing: Fact?
    @State private var editText = ""
    @State private var toForget: Fact?

    private func source(_ f: Fact) -> some View {
        let title = vm.chatTitle(f.sourceChat) ?? f.sourceTitle
        let exists = vm.chatTitle(f.sourceChat) != nil
        return HStack(spacing: 4) {
            if let title {
                Image(systemName: "bubble.left").font(.system(size: 10))
                Text(exists ? title : title + tr(" (deleted)", " (удалён)")).lineLimit(1)
            } else {
                Text(tr("added by you", "добавлено вами"))
            }
            Text("· " + f.updated.formatted(.dateTime.day().month(.abbreviated).locale(Lang.locale)))
        }
        .font(.caption).foregroundStyle(exists ? Palette.accent : Palette.meta)
        .onTapGesture { if exists, let id = f.sourceChat { onOpenChat(id) } }
    }

    var body: some View {
        Form {
            Section {
                Toggle(tr("Suggest facts from chats", "Предлагать факты из чатов"), isOn: $vm.learnFacts)
                Toggle(tr("Use memory in answers", "Учитывать память в ответах"), isOn: $vm.useMemory)
            } footer: {
                Text(tr("After an answer the model may suggest a fact about you. Nothing is remembered until you confirm it. Remembered facts and related past chats are added to new questions; everything stays on the phone.",
                        "После ответа модель может предложить факт о вас. Ничего не запоминается, пока вы не подтвердите. Подтверждённые факты и похожие прошлые чаты добавляются к новым вопросам; всё остаётся на телефоне."))
            }

            if !vm.proposedFacts.isEmpty {
                Section(tr("Suggested", "Предложено")) {
                    ForEach(vm.proposedFacts) { f in
                        HStack(alignment: .top, spacing: 10) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(f.text)
                                source(f)
                            }
                            Spacer()
                            Button { vm.rejectFact(f) } label: { Image(systemName: "xmark.circle.fill").font(.title2).foregroundStyle(Palette.meta) }
                                .buttonStyle(.borderless).accessibilityLabel(tr("Reject", "Отклонить"))
                            Button { vm.confirmFact(f) } label: { Image(systemName: "checkmark.circle.fill").font(.title2).foregroundStyle(.green) }
                                .buttonStyle(.borderless).accessibilityLabel(tr("Remember", "Запомнить"))
                        }
                    }
                }
            }

            Section {
                if vm.confirmedFacts.isEmpty {
                    Text(tr("Nothing yet", "Пока ничего")).foregroundStyle(Palette.meta)
                }
                ForEach(vm.confirmedFacts) { f in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(f.text)
                        source(f)
                    }
                    .contentShape(Rectangle())
                    .onTapGesture { editText = f.text; editing = f }
                    .swipeActions {
                        Button(role: .destructive) { toForget = f } label: { Label(tr("Forget", "Забыть"), systemImage: "trash") }
                        Button { editText = f.text; editing = f } label: { Label(tr("Edit", "Изменить"), systemImage: "pencil") }.tint(.orange)
                    }
                    .contextMenu {
                        Button { editText = f.text; editing = f } label: { Label(tr("Edit", "Изменить"), systemImage: "pencil") }
                        Button(role: .destructive) { toForget = f } label: { Label(tr("Forget", "Забыть"), systemImage: "trash") }
                    }
                }
                HStack {
                    TextField(tr("Add a fact yourself", "Добавить факт самому"), text: $newFact)
                    Button(tr("Add", "Добавить")) { vm.addFact(newFact); newFact = "" }
                        .disabled(newFact.trimmingCharacters(in: .whitespaces).isEmpty)
                }
            } header: { Text(tr("Remembered", "Запомнено")) } footer: {
                Text(tr("Tap a fact to edit it. “Forget” erases the fact and its history completely.",
                        "Нажмите на факт, чтобы изменить. «Забыть» стирает факт и его историю полностью."))
            }

            if !vm.facts.isEmpty {
                Section {
                    NavigationLink(tr("History of changes", "История изменений")) { FactHistoryView().environmentObject(vm) }
                }
            }
        }
        .navigationTitle(tr("What I know about you", "Что я о вас знаю")).navigationBarTitleDisplayMode(.inline)
        .onAppear { vm.reloadFacts() }
        .alert(tr("Edit fact", "Изменить факт"), isPresented: Binding(get: { editing != nil }, set: { if !$0 { editing = nil } })) {
            TextField("", text: $editText)
            Button(tr("Save", "Сохранить")) { if let f = editing { vm.editFact(f, editText) }; editing = nil }
            Button(tr("Cancel", "Отмена"), role: .cancel) { editing = nil }
        }
        .confirmationDialog(tr("Forget this fact?", "Забыть этот факт?"), isPresented: Binding(get: { toForget != nil }, set: { if !$0 { toForget = nil } }),
                            titleVisibility: .visible) {
            Button(tr("Forget", "Забыть"), role: .destructive) { if let f = toForget { vm.forgetFact(f) }; toForget = nil }
            Button(tr("Cancel", "Отмена"), role: .cancel) { toForget = nil }
        } message: { Text(toForget?.text ?? "") }
    }
}

struct FactHistoryView: View {
    @EnvironmentObject var vm: ChatVM
    private var events: [(fact: Fact, e: FactEvent)] {
        vm.facts.flatMap { f in f.history.map { (fact: f, e: $0) } }.sorted { $0.e.date > $1.e.date }
    }
    private func opName(_ op: String) -> String {
        switch op {
        case "proposed": return tr("Suggested by the model", "Предложено моделью")
        case "confirmed": return tr("Confirmed", "Подтверждено")
        case "edited": return tr("Edited", "Изменено")
        case "added": return tr("Added by you", "Добавлено вами")
        default: return op
        }
    }
    var body: some View {
        List(Array(events.enumerated()), id: \.offset) { _, x in
            VStack(alignment: .leading, spacing: 3) {
                HStack {
                    Text(opName(x.e.op)).font(.subheadline.weight(.semibold))
                    Spacer()
                    Text(x.e.date.formatted(.dateTime.day().month(.abbreviated).hour().minute().locale(Lang.locale)))
                        .font(.caption).foregroundStyle(Palette.meta)
                }
                Text(x.e.text ?? x.fact.text).font(.subheadline).foregroundStyle(x.e.text == nil ? Palette.meta : .primary)
            }
        }
        .navigationTitle(tr("History of changes", "История изменений")).navigationBarTitleDisplayMode(.inline)
    }
}

/// Local documents screen: import PDF/txt, list, delete; toggle using them in answers. On-device RAG.
struct DocsView: View {
    @EnvironmentObject var vm: ChatVM
    @State private var importing = false
    var body: some View {
        List {
            Section {
                Toggle(tr("Use documents in answers", "Учитывать документы в ответах"), isOn: $vm.useDocs)
            } footer: {
                Text(tr("On-device search over your imported files — nothing leaves the phone.",
                        "Поиск по вашим файлам прямо на устройстве — ничего не уходит с телефона."))
            }
            Section(tr("Imported", "Импортировано")) {
                if vm.docBusy { HStack { ProgressView(); Text(tr("indexing…", "индексирую…")).foregroundStyle(Palette.meta) } }
                ForEach(vm.indexedDocs) { d in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(d.name).font(.system(size: 15)).lineLimit(1)
                        Text("\(d.chunks.count) " + tr("fragments", "фрагментов")).font(.caption).foregroundStyle(Palette.meta)
                    }
                }
                .onDelete { idx in idx.map { vm.indexedDocs[$0].id }.forEach(vm.deleteDoc) }
                if vm.indexedDocs.isEmpty && !vm.docBusy {
                    Text(tr("No documents yet", "Пока нет документов")).foregroundStyle(Palette.meta)
                }
            }
            Section {
                Button { importing = true } label: {
                    Label(tr("Import a document (PDF, txt)", "Импортировать документ (PDF, txt)"), systemImage: "doc.badge.plus")
                }
            }
        }
        .navigationTitle(tr("Documents", "Документы")).navigationBarTitleDisplayMode(.inline)
        .fileImporter(isPresented: $importing, allowedContentTypes: [.pdf, .plainText, .text, .rtf], allowsMultipleSelection: false) { res in
            if case .success(let urls) = res, let u = urls.first { vm.importDoc(u) }
        }
    }
}
