// Chat screen: messenger-style bubbles, typing indicator, model picker in the header.
import SwiftUI
import PhotosUI
import Translation
import UniformTypeIdentifiers

/// Apply the system (on-device) translate sheet when available (iOS 17.4+); no-op below that.
struct TranslateModifier: ViewModifier {
    @Binding var isPresented: Bool
    let text: String
    func body(content: Content) -> some View {
        if #available(iOS 17.4, *) { content.translationPresentation(isPresented: $isPresented, text: text) }
        else { content }
    }
}

extension Color {
    init(light: UInt32, dark: UInt32) {
        self = Color(UIColor { $0.userInterfaceStyle == .dark ? UIColor(hex: dark) : UIColor(hex: light) })
    }
}
extension UIColor {
    convenience init(hex: UInt32) {
        self.init(red: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                  blue: CGFloat(hex & 0xFF) / 255, alpha: 1)
    }
}

enum Palette {
    static let bgTop = Color(light: 0xCFE3F2, dark: 0x0E1621)
    static let bgBottom = Color(light: 0xE6EFD8, dark: 0x17212B)
    static let outgoing = Color(light: 0xD9F1FF, dark: 0x2B5278)
    static let incoming = Color(light: 0xFFFFFF, dark: 0x182533)
    static let bar = Color(light: 0xF7F7F7, dark: 0x17212B)
    static let accent = Color(light: 0x3390EC, dark: 0x5EA2EE)
    static let meta = Color(light: 0x8A9AA9, dark: 0x6D7F8F)
    static let metaOut = Color(light: 0x4FA3D9, dark: 0x8FB6DA)
}

/// Rounded bubble with a small tail at the bottom corner.
struct BubbleShape: Shape {
    let outgoing: Bool
    let tail: Bool
    func path(in r: CGRect) -> Path {
        let rad: CGFloat = 17, t: CGFloat = 6
        var p = Path()
        let body = outgoing ? CGRect(x: r.minX, y: r.minY, width: r.width - t, height: r.height)
                            : CGRect(x: r.minX + t, y: r.minY, width: r.width - t, height: r.height)
        p.addRoundedRect(in: body, cornerSize: CGSize(width: rad, height: rad), style: .continuous)
        if tail {
            if outgoing {
                p.move(to: CGPoint(x: body.maxX - 10, y: body.maxY))
                p.addQuadCurve(to: CGPoint(x: r.maxX, y: r.maxY), control: CGPoint(x: body.maxX - 1, y: body.maxY))
                p.addQuadCurve(to: CGPoint(x: body.maxX, y: body.maxY - 14), control: CGPoint(x: body.maxX, y: body.maxY - 3))
            } else {
                p.move(to: CGPoint(x: body.minX + 10, y: body.maxY))
                p.addQuadCurve(to: CGPoint(x: r.minX, y: r.maxY), control: CGPoint(x: body.minX + 1, y: body.maxY))
                p.addQuadCurve(to: CGPoint(x: body.minX, y: body.maxY - 14), control: CGPoint(x: body.minX, y: body.maxY - 3))
            }
        }
        return p
    }
}

/// Three dots bouncing one after another, like "the other side is typing".
struct TypingDots: View {
    @State private var phase = false
    var body: some View {
        HStack(spacing: 5) {
            ForEach(0 ..< 3) { i in
                Circle().fill(Palette.meta).frame(width: 8, height: 8)
                    .offset(y: phase ? -5 : 2)
                    .opacity(phase ? 1 : 0.45)
                    .animation(.easeInOut(duration: 0.45).repeatForever(autoreverses: true).delay(Double(i) * 0.15), value: phase)
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .background(BubbleShape(outgoing: false, tail: true).fill(Palette.incoming))
        .onAppear { phase = true }
    }
}

/// While the model is thinking (no visible text yet): three dots rotating as a "comet", like a loading spinner.
struct ThinkingDots: View {
    @State private var spin = false
    var body: some View {
        ZStack {
            ForEach(0 ..< 3) { i in
                Circle().fill(Palette.meta)
                    .frame(width: 6, height: 6)
                    .opacity(1 - Double(i) * 0.3)          // 1.0 / 0.7 / 0.4 trail -> rotation is visible
                    .offset(y: -8)
                    .rotationEffect(.degrees(Double(i) * 120))
            }
        }
        .frame(width: 22, height: 22)
        .rotationEffect(.degrees(spin ? 360 : 0))
        .animation(.linear(duration: 0.8).repeatForever(autoreverses: false), value: spin)
        .padding(.horizontal, 18).padding(.vertical, 14)
        .background(BubbleShape(outgoing: false, tail: true).fill(Palette.incoming))
        .onAppear { spin = true }
    }
}

struct MessageRow: View {
    let m: Msg
    let tail: Bool
    var live = false                    // this answer is being written now
    @State private var fadeFrom = -1    // characters already visible before the newest sentence
    @State private var translating = false
    @State private var fadeStart = Date.distantPast
    private static let fade = 0.45
    private var out: Bool { m.role == "user" }
    private var shown: String { m.perLine == true ? Pacer.oneSentencePerLine(m.text) : m.text }
    private func styled(_ t: String) -> AttributedString {
        (try? AttributedString(markdown: t, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(t)
    }

    /// The newest sentence fades in; the text above it stays as it is.
    private func text(at now: Date) -> Text {
        let full = styled(shown)
        guard fadeFrom >= 0 else { return Text(full) }
        let old = styled(String(shown.prefix(fadeFrom)))
        let k = old.characters.count
        guard k <= full.characters.count else { return Text(full) }
        let cut = full.index(full.startIndex, offsetByCharacters: k)
        let o = min(1, max(0, now.timeIntervalSince(fadeStart) / Self.fade))
        return Text(AttributedString(full[..<cut])) + Text(AttributedString(full[cut...])).foregroundColor(Color.primary.opacity(o))
    }

    private func startFade(from n: Int) {
        fadeFrom = n; fadeStart = Date()
        DispatchQueue.main.asyncAfter(deadline: .now() + Self.fade + 0.05) { if Date().timeIntervalSince(fadeStart) >= Self.fade { fadeFrom = -1 } }
    }

    var body: some View {
        HStack {
            if out { Spacer(minLength: 48) }
            ZStack(alignment: .bottomTrailing) {
                TimelineView(.animation(minimumInterval: 1 / 30, paused: fadeFrom < 0)) { ctx in
                    (text(at: ctx.date) + Text("        \u{2007}\u{2007}\u{2007}"))  // room for the time
                        .font(.system(size: 16))
                        .foregroundStyle(.primary)
                        .textSelection(.enabled)
                }
                Text(m.date, format: .dateTime.hour().minute().locale(Lang.locale))
                    .font(.system(size: 11))
                    .foregroundStyle(out ? Palette.metaOut : Palette.meta)
                    .offset(y: 3)
            }
            .padding(.leading, out ? 12 : 18).padding(.trailing, out ? 18 : 12).padding(.vertical, 8)
            .background(BubbleShape(outgoing: out, tail: tail).fill(out ? Palette.outgoing : Palette.incoming))
            .shadow(color: .black.opacity(0.06), radius: 0.5, y: 1)
            .contextMenu {
                Button { UIPasteboard.general.string = m.text } label: { Label(tr("Copy", "Копировать"), systemImage: "doc.on.doc") }
                if #available(iOS 17.4, *) {
                    Button { translating = true } label: { Label(tr("Translate", "Перевести"), systemImage: "character.book.closed") }
                }
            }
            .modifier(TranslateModifier(isPresented: $translating, text: m.text))
            if !out { Spacer(minLength: 48) }
        }
        .padding(.horizontal, 8)
        .animation(m.perLine == true ? .easeOut(duration: 0.3) : nil, value: m.text)   // the bubble grows smoothly
        .onAppear { if live && m.perLine == true { startFade(from: 0) } }               // first sentence
        .onChange(of: m.text) { old, new in
            if live && m.perLine == true && new.count > old.count && new.hasPrefix(old) { startFade(from: old.count) }
        }
    }
}

/// One list row: typing dots while the answer is empty, the bubble otherwise (one view type per row).
struct ChatRow: View {
    let m: Msg
    let tail: Bool
    var live = false
    var body: some View {
        Group {
            if m.role == "assistant" && m.text.isEmpty {
                HStack { ThinkingDots(); Spacer() }.padding(.horizontal, 8)   // thinking: spinning dots
            } else {
                MessageRow(m: m, tail: tail, live: live).padding(.bottom, tail ? 6 : 0)
            }
        }
    }
}

struct ChatView: View {
    @EnvironmentObject var vm: ChatVM
    @State var input = ""
    @State var showPersona = false
    @State var showFacts = false
    @State var fieldKey = 0
    @State var photoItem: PhotosPickerItem?
    @State var showSource = false      // choose camera vs library
    @State var showCamera = false
    @State var showLibrary = false
    @State var importingDoc = false
    @StateObject var speech = SpeechInput()
    @State var follow = true          // keep the newest text in view; off while the user reads above
    @FocusState var focused: Bool

    private var subtitle: String {
        if vm.busy && vm.rt == nil { return tr("loading, will answer soon…", "загружается, сейчас ответит…") }
        if vm.rt == nil { return tr("loading the model…", "загрузка модели…") }
        switch vm.genPhase {
        case "thinking": return tr("thinking…", "думает…")
        case "typing":   return tr("typing…", "печатает…")
        default: break
        }
        if vm.busy { return tr("typing…", "печатает…") }
        var s = tr("online", "в сети")
        if !vm.speed.isEmpty { s += " · " + vm.speed }
        if !vm.lastMemoryUse.isEmpty { s += " · " + tr("memory: ", "память: ") + vm.lastMemoryUse }
        return s
    }
    private var title: String { vm.displayName }

    var body: some View {
        VStack(spacing: 0) {
            header
            messages
            inputBar
        }
        .background(LinearGradient(colors: [Palette.bgTop, Palette.bgBottom], startPoint: .top, endPoint: .bottom).ignoresSafeArea())
        .onDisappear { vm.onLeaveChat() }      // back to the list (button or swipe): persist this chat's KV
        .sheet(isPresented: $showFacts, onDismiss: { vm.factNotice = nil }) {
            NavigationStack {
                FactsView(onOpenChat: { id in showFacts = false; vm.factNotice = nil
                    if id != vm.chatId, let m = vm.chats.first(where: { $0.id == id }) { vm.open(m) } })
                    .environmentObject(vm)
                    .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(tr("Done", "Готово")) { showFacts = false } } }
            }
        }
    }

    private var header: some View {
        HStack(spacing: 10) {
            Button { vm.path = [] } label: {
                HStack(spacing: 2) {
                    Image(systemName: "chevron.left").font(.system(size: 20, weight: .semibold))
                    Text(tr("Chats", "Чаты")).font(.system(size: 17))
                }.foregroundStyle(Palette.accent)
            }
            Spacer()
            Button { showPersona = true } label: {
                VStack(spacing: 1) {
                    Text(title).font(.system(size: 16, weight: .semibold)).foregroundStyle(.primary)
                    Text(subtitle).font(.system(size: 13))
                        .foregroundStyle(vm.typing || vm.busy ? Palette.accent : Palette.meta)
                        .animation(.default, value: subtitle)
                }
            }.buttonStyle(.plain)
            Spacer()
            Button { showPersona = true } label: { Avatar(model: vm.current, letter: String(title.prefix(1)), size: 38) }
                .buttonStyle(.plain)
        }
        .sheet(isPresented: $showPersona) {
            NavigationStack {
                PersonaView().environmentObject(vm)
                    .toolbar { ToolbarItem(placement: .topBarTrailing) { Button(tr("Done", "Готово")) { showPersona = false } } }
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 6)
        .background(Palette.bar.opacity(0.96))
        .overlay(alignment: .bottom) { Divider() }
    }

    private var messages: some View {
        ScrollViewReader { sp in
            ScrollView {
                LazyVStack(spacing: 4) {
                    if vm.msgs.isEmpty {
                        Text(tr("Write a message — the model runs right on your phone, no internet needed.", "Напишите сообщение — модель работает прямо на телефоне, без интернета."))
                            .font(.system(size: 14)).foregroundStyle(.secondary).multilineTextAlignment(.center)
                            .padding(12).background(Capsule().fill(Palette.incoming.opacity(0.7)))
                            .padding(.top, 40).padding(.horizontal, 30)
                    }
                    ForEach(vm.msgs) { m in
                        ChatRow(m: m, tail: isLastOfGroup(m), live: vm.busy && m.id == vm.msgs.last?.id)
                    }
                    if vm.buffering {   // the next sentence is being written
                        HStack { TypingDots(); Spacer() }.padding(.horizontal, 8).padding(.top, 2)
                    }
                    if vm.canContinue && !vm.busy {   // answer stopped at the length cap: let the user extend it
                        Button { vm.continueAnswer() } label: {
                            Label(tr("Continue the answer", "Продолжить ответ"), systemImage: "arrow.down.circle")
                                .font(.system(size: 14, weight: .medium)).foregroundStyle(Palette.accent)
                                .padding(.horizontal, 14).padding(.vertical, 8)
                                .background(Capsule().fill(Palette.incoming.opacity(0.85)))
                        }
                        .buttonStyle(.plain).padding(.top, 6)
                    }
                    if vm.factNotice != nil && vm.factNotice == vm.chatId {
                        Button { showFacts = true } label: {
                            Label(tr("New facts about you to remember — review", "Новые факты о вас для памяти — проверьте"), systemImage: "person.text.rectangle")
                                .font(.system(size: 13)).foregroundStyle(Palette.accent)
                                .padding(.horizontal, 12).padding(.vertical, 7)
                                .background(Capsule().fill(Palette.incoming.opacity(0.85)))
                        }
                        .buttonStyle(.plain).padding(.top, 6)
                    }
                    Color.clear.frame(height: 4).id("bottom")
                        .onAppear { follow = true }      // the user is back at the end: follow new text again
                }
                .padding(.top, 8)
            }
            .scrollDismissesKeyboard(.interactively)
            // pulling the chat down to read earlier text stops the automatic scrolling
            .simultaneousGesture(DragGesture(minimumDistance: 12).onChanged { v in if v.translation.height > 12 { follow = false } })
            .onAppear { sp.scrollTo("bottom", anchor: .bottom) }
            .onChange(of: vm.msgs.last?.text) { _, _ in
                if follow { withAnimation(.easeOut(duration: 0.25)) { sp.scrollTo("bottom", anchor: .bottom) } }
            }
            .onChange(of: vm.buffering) { _, _ in
                if follow { withAnimation(.easeOut(duration: 0.25)) { sp.scrollTo("bottom", anchor: .bottom) } }
            }
            .onChange(of: vm.msgs.count) { _, _ in
                let mine = vm.msgs.last?.role == "user" || vm.msgs.dropLast().last?.role == "user"
                if mine { follow = true }                                     // own message: go to the end
                if follow {
                    withAnimation { sp.scrollTo("bottom", anchor: .bottom) }
                    if mine {   // the field is recreated + refocused on send (keyboard reshows): re-pin once it settles
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
                            if follow { withAnimation(.easeOut(duration: 0.2)) { sp.scrollTo("bottom", anchor: .bottom) } }
                        }
                    }
                }
            }
            .overlay(alignment: .bottomTrailing) {
                if !follow {
                    Button {
                        follow = true
                        withAnimation { sp.scrollTo("bottom", anchor: .bottom) }
                    } label: {
                        Image(systemName: "chevron.down").font(.system(size: 17, weight: .semibold)).foregroundStyle(Palette.meta)
                            .frame(width: 40, height: 40)
                            .background(Circle().fill(Palette.incoming)).shadow(color: .black.opacity(0.15), radius: 2, y: 1)
                    }
                    .padding(.trailing, 12).padding(.bottom, 10)
                    .transition(.scale.combined(with: .opacity))
                }
            }
            .animation(.easeOut(duration: 0.2), value: follow)
        }
    }

    private func isLastOfGroup(_ m: Msg) -> Bool {
        guard let i = vm.msgs.firstIndex(where: { $0.id == m.id }) else { return true }
        return i == vm.msgs.count - 1 || vm.msgs[i + 1].role != m.role
    }

    private var inputBar: some View {
        VStack(spacing: 6) {
            // chip: image text recognized on-device, waiting to be sent
            if vm.ocrBusy || vm.pendingAttach != nil {
                HStack(spacing: 8) {
                    Image(systemName: "doc.text.viewfinder").font(.system(size: 14)).foregroundStyle(Palette.accent)
                    Text(vm.ocrBusy ? tr("recognizing text…", "распознаю текст…")
                                    : tr("text from image attached (\(vm.pendingAttach?.count ?? 0) chars)",
                                         "текст с изображения (\(vm.pendingAttach?.count ?? 0) симв.)"))
                        .font(.system(size: 13)).foregroundStyle(Palette.meta).lineLimit(1)
                    Spacer()
                    if vm.pendingAttach != nil {
                        Button { vm.clearAttachment() } label: { Image(systemName: "xmark.circle.fill").foregroundStyle(Palette.meta) }
                    }
                }
                .padding(.horizontal, 12).padding(.vertical, 7)
                .background(Capsule().fill(Palette.incoming.opacity(0.85)))
                .padding(.horizontal, 6)
            }
            // chip: document being added to memory (indexed on-device)
            if vm.docBusy || vm.docNotice != nil {
                HStack(spacing: 8) {
                    if vm.docBusy { ProgressView().scaleEffect(0.7) } else { Image(systemName: "doc.text").font(.system(size: 14)).foregroundStyle(Palette.accent) }
                    Text(vm.docBusy ? tr("adding document to memory…", "добавляю документ в память…") : (vm.docNotice ?? ""))
                        .font(.system(size: 13)).foregroundStyle(Palette.meta).lineLimit(1)
                    Spacer()
                }
                .padding(.horizontal, 12).padding(.vertical, 7)
                .background(Capsule().fill(Palette.incoming.opacity(0.85)))
                .padding(.horizontal, 6)
            }
            HStack(alignment: .bottom, spacing: 8) {
                Button { showSource = true } label: {
                    Image(systemName: "camera").font(.system(size: 20)).foregroundStyle(Palette.accent)
                        .frame(width: 34, height: 38)
                }
                Button { importingDoc = true } label: {
                    Image(systemName: "paperclip").font(.system(size: 19)).foregroundStyle(Palette.accent)
                        .frame(width: 28, height: 38)
                }
                Button { speech.toggle() } label: {
                    Image(systemName: speech.recording ? "mic.fill" : "mic").font(.system(size: 20))
                        .foregroundStyle(speech.recording ? .red : Palette.accent)
                        .frame(width: 30, height: 38)
                }
                TextField(tr("Message", "Сообщение"), text: $input, axis: .vertical)
                    .id(fieldKey)
                    .lineLimit(1 ... 6)
                    .focused($focused)
                    .padding(.horizontal, 14).padding(.vertical, 9)
                    .background(Capsule().fill(Palette.incoming))
                    .overlay(Capsule().stroke(Palette.meta.opacity(0.25), lineWidth: 0.5))
                let canSend = !input.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || vm.pendingAttach != nil
                Button {
                    if speech.recording { speech.stop() }
                    // The keyboard can put back a word it was still autocorrecting after the field was emptied,
                    // while the binding already says "": a fresh field (new id) is the reliable way to clear it.
                    let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
                    input = ""
                    fieldKey += 1
                    vm.send(text)
                    DispatchQueue.main.async { input = ""; focused = true }
                } label: {
                    Image(systemName: "arrow.up").font(.system(size: 17, weight: .bold)).foregroundStyle(.white)
                        .frame(width: 38, height: 38)
                        .background(Circle().fill(canSend ? Palette.accent : Palette.meta.opacity(0.5)))
                }
                .disabled(!canSend)
                .animation(.easeInOut(duration: 0.15), value: canSend)
            }
        }
        .padding(.horizontal, 10).padding(.vertical, 8)
        .background(Palette.bar.opacity(0.96))
        .overlay(alignment: .top) { Divider() }
        .onChange(of: photoItem) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self) { vm.addAttachment(data) }
                photoItem = nil
            }
        }
        .onChange(of: speech.transcript) { _, t in if speech.recording && !t.isEmpty { input = t } }
        .confirmationDialog(tr("Attach an image", "Прикрепить изображение"), isPresented: $showSource, titleVisibility: .visible) {
            if UIImagePickerController.isSourceTypeAvailable(.camera) {
                Button(tr("Take a photo", "Сделать фото")) { showCamera = true }
            }
            Button(tr("Photo library", "Из галереи")) { showLibrary = true }
            Button(tr("Cancel", "Отмена"), role: .cancel) {}
        }
        .photosPicker(isPresented: $showLibrary, selection: $photoItem, matching: .images)
        .fullScreenCover(isPresented: $showCamera) {
            CameraPicker { data in vm.addAttachment(data) }.ignoresSafeArea()
        }
        .fileImporter(isPresented: $importingDoc, allowedContentTypes: [.pdf, .plainText, .text, .rtf], allowsMultipleSelection: false) { res in
            if case .success(let urls) = res, let u = urls.first { vm.importDoc(u, chat: vm.chatId) }
        }
    }
}
