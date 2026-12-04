import SwiftUI

struct ModelDownloadSheet: View {
    @EnvironmentObject private var app: AppModel
    @Environment(\.dismiss) private var dismiss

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

            ForEach(WhisperModelOption.allCases) { model in
                modelRow(model)
            }

            if let err = app.downloadError {
                Text(err)
                    .font(.caption)
                    .foregroundStyle(.red)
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
                    Label("Ready", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(.green)
                        .font(.callout)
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
