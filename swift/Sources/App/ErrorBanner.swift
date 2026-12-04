import SwiftUI

struct ErrorBanner: View {
    let error: AppError
    let recover: (AppError.Recovery) -> Void
    let dismiss: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: error.systemImage)
                .font(.title3)
                .foregroundStyle(.red)
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 3) {
                Text(error.title)
                    .font(.callout.weight(.semibold))
                Text(error.message)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer(minLength: 8)

            if let recovery = error.recovery {
                Button(Self.label(for: recovery)) { recover(recovery) }
            }

            Button(action: dismiss) {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
            .help("Dismiss")
            .accessibilityLabel("Dismiss")
        }
        .padding(10)
        .background(Color.red.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: 8))
    }

    private static func label(for recovery: AppError.Recovery) -> String {
        switch recovery {
        case .retryTranscription: return "Try Again"
        case .retryDownload: return "Retry Download"
        case .openModels: return "Open Models"
        }
    }
}
