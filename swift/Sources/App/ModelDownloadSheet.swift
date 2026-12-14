import SwiftUI

struct ModelDownloadSheet: View {
    @EnvironmentObject private var app: AppModel
    @Environment(\.dismiss) private var dismiss
    @State private var pendingDelete: WhisperModelOption?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Whisper Models")
                        .font(.title2.weight(.semibold))
                    Text("Models download once and run locally. No API key required.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.defaultAction)
            }

            if let error = app.error, error.isDownloadError {
                ErrorBanner(error: error) { app.recover(from: $0) } dismiss: { app.dismissError() }
            }

            ForEach(WhisperModelOption.allCases) { model in
                modelRow(model)
            }

            Divider()

            VStack(alignment: .leading, spacing: 4) {
                Text("Storage")
                    .font(.subheadline.weight(.medium))
                Text(ModelStore.shared.modelsDir.path)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        .padding(20)
        .frame(width: 560)
        .alert(
            pendingDelete.map { "Delete \($0.label)?" } ?? "Delete model?",
            isPresented: Binding(
                get: { pendingDelete != nil },
                set: { if !$0 { pendingDelete = nil } }
            ),
            presenting: pendingDelete
        ) { model in
            Button("Delete", role: .destructive) {
                app.deleteModel(model)
                pendingDelete = nil
            }
            Button("Cancel", role: .cancel) { pendingDelete = nil }
        } message: { model in
            Text(deleteMessage(for: model))
        }
    }

    private func deleteMessage(for model: WhisperModelOption) -> String {
        let size = ModelStore.shared.installedSize(model: model)
            .map { " (\(Self.formatBytes($0)))" } ?? ""
        if app.selectedModel == model, app.isTranscribing {
            return "This stops the current transcription and removes the model file\(size) from disk. You can download it again later."
        }
        return "This removes the model file\(size) from disk. You can download it again later."
    }

    @ViewBuilder
    private func modelRow(_ model: WhisperModelOption) -> some View {
        let installed = ModelStore.shared.isInstalled(model: model)
        let isDownloading = app.downloadingModel == model
        let selected = app.selectedModel == model

        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text(model.label)
                            .font(.headline)
                        if selected {
                            Text("Selected")
                                .font(.caption2.weight(.medium))
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(Color.accentColor.opacity(0.15))
                                .clipShape(Capsule())
                        }
                    }
                    Text(model.fileName)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if !model.supportsTranslate {
                        Text("Transcribe only — no English translation")
                            .font(.caption)
                            .foregroundStyle(.orange)
                    }
                    if installed, let size = ModelStore.shared.installedSize(model: model) {
                        Text("Installed • \(Self.formatBytes(size))")
                            .font(.caption)
                            .foregroundStyle(.green)
                    } else if !isDownloading {
                        Text("Not downloaded")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer()
                if isDownloading {
                    ProgressView(value: app.downloadProgress)
                        .frame(width: 140)
                    Text("\(Int(app.downloadProgress * 100))%")
                        .font(.caption.monospacedDigit())
                        .frame(width: 42, alignment: .trailing)
                } else if installed {
                    HStack(spacing: 8) {
                        Label("Ready", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                            .font(.callout)
                        Button {
                            pendingDelete = model
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                        .disabled(app.downloadingModel == model)
                        .help("Delete \(model.label)")
                        .accessibilityLabel("Delete \(model.label)")
                    }
                } else {
                    Button("Download") {
                        app.downloadModel(model)
                    }
                    .disabled(app.downloadingModel != nil)
                }
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.35))
        .clipShape(RoundedRectangle(cornerRadius: 10))
    }

    private static func formatBytes(_ bytes: Int64) -> String {
        let mb = Double(bytes) / (1024 * 1024)
        if mb >= 1024 { return String(format: "%.2f GB", mb / 1024) }
        return String(format: "%.0f MB", mb)
    }
}
