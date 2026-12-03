// "Models" screen: every model of the catalog with its state — in use, on the phone, downloading, paused,
// not downloaded — and the actions for it: use, download, continue, cancel, delete.
import SwiftUI

struct ModelsView: View {
    @EnvironmentObject var vm: ChatVM
    @ObservedObject var dl = ModelDownloader.shared
    @State private var toDelete: CatalogModel?
    var firstLaunch = false

    private func gb(_ b: Int64) -> String { String(format: "%.1f", Double(b) / 1e9) }

    var body: some View {
        List {
            if firstLaunch && vm.models.isEmpty {
                Section {
                    Text(tr("Pick a model to download. It runs right on your phone, without internet, and your chats never leave it. You can add or remove models later in Settings.",
                            "Выберите модель для загрузки. Она работает прямо на телефоне, без интернета, и ваши чаты никуда не уходят. Позже модели можно добавить или удалить в настройках."))
                        .font(.subheadline).foregroundStyle(Palette.meta)
                }
            }
            Section {
                ForEach(Catalog.models) { c in row(c) }
            } footer: {
                Text(String(format: tr("Free on the phone: %@ GB. Downloads go on in the background; use Wi-Fi for the big models.",
                                       "Свободно на телефоне: %@ ГБ. Загрузка продолжается в фоне; для больших моделей лучше Wi-Fi."), gb(dl.freeBytes)))
            }
        }
        .navigationTitle(tr("Models", "Модели")).navigationBarTitleDisplayMode(.inline)
        .confirmationDialog(tr("Delete \(toDelete?.name ?? "") from the phone?", "Удалить \(toDelete?.name ?? "") с телефона?"),
                            isPresented: Binding(get: { toDelete != nil }, set: { if !$0 { toDelete = nil } }), titleVisibility: .visible) {
            Button(tr("Delete", "Удалить"), role: .destructive) { if let c = toDelete { vm.deleteModel(c.id) }; toDelete = nil }
            Button(tr("Cancel", "Отмена"), role: .cancel) { toDelete = nil }
        } message: {
            Text(String(format: tr("Frees %.1f GB. Chats and memory stay; you can download the model again later.",
                                   "Освободит %.1f ГБ. Чаты и память останутся; модель можно скачать снова."), toDelete?.sizeGB ?? 0))
        }
    }

    @ViewBuilder private func row(_ c: CatalogModel) -> some View {
        let installed = vm.models.contains(c.id)
        let current = installed && vm.current == c.id
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                Avatar(model: c.id, letter: String(c.name.prefix(1)), size: 40)
                VStack(alignment: .leading, spacing: 2) {
                    Text(c.name).font(.body.weight(.semibold))
                    Text(c.note).font(.caption).foregroundStyle(Palette.meta)
                    Text(String(format: tr("%.1f GB", "%.1f ГБ"), c.sizeGB)).font(.caption).foregroundStyle(Palette.meta)
                }
                Spacer()
                if current {
                    if vm.rt == nil { ProgressView() } else {
                        Label(tr("In use", "Используется"), systemImage: "checkmark.circle.fill").labelStyle(.iconOnly)
                            .font(.title2).foregroundStyle(Palette.accent)
                    }
                } else if installed {
                    Button(tr("Use", "Выбрать")) { vm.switchTo(c.id) }.buttonStyle(.bordered)
                } else if dl.active.contains(c.id) {
                    Button { dl.cancel(c.id) } label: { Image(systemName: "xmark.circle.fill").font(.title2).foregroundStyle(Palette.meta) }
                        .buttonStyle(.borderless).accessibilityLabel(tr("Cancel download", "Отменить загрузку"))
                } else if dl.failed[c.id] != nil {
                    Button(tr("Continue", "Продолжить")) { Task { try? await dl.start(c) } }.buttonStyle(.borderedProminent)
                } else {
                    Button(tr("Download", "Скачать")) { Task { try? await dl.start(c) } }.buttonStyle(.borderedProminent)
                }
            }
            if !installed, let p = dl.progress[c.id] {
                ProgressView(value: p)
                HStack {
                    if let b = dl.bytes[c.id] { Text("\(gb(b.done)) / \(gb(b.total)) " + tr("GB", "ГБ")) }
                    Spacer()
                    Text("\(Int(p * 100))%")
                }
                .font(.caption.monospacedDigit()).foregroundStyle(Palette.meta)
            }
            if let err = dl.failed[c.id], !installed {
                HStack {
                    Text(err).font(.caption).foregroundStyle(.orange)
                    Spacer()
                    Button(tr("Delete part", "Удалить часть")) { dl.cancel(c.id) }.font(.caption).buttonStyle(.borderless)
                }
            }
        }
        .padding(.vertical, 4)
        .swipeActions {
            if installed { Button(role: .destructive) { toDelete = c } label: { Label(tr("Delete", "Удалить"), systemImage: "trash") } }
        }
        .contextMenu {
            if installed { Button(role: .destructive) { toDelete = c } label: { Label(tr("Delete from phone", "Удалить с телефона"), systemImage: "trash") } }
        }
    }
}
