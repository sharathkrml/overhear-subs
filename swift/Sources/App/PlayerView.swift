import AVFoundation
import AVKit
import SwiftUI

struct PlayerView: NSViewRepresentable {
    let player: AVPlayer
    let subtitle: String?

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .floating
        view.player = player
        view.showsFullScreenToggleButton = true

        // Inside AVPlayerView so subtitles survive its full-screen presentation.
        let host = PassthroughHostingView(rootView: SubtitleOverlay(text: subtitle))
        host.translatesAutoresizingMaskIntoConstraints = false
        if let overlay = view.contentOverlayView {
            overlay.addSubview(host)
            NSLayoutConstraint.activate([
                host.leadingAnchor.constraint(equalTo: overlay.leadingAnchor),
                host.trailingAnchor.constraint(equalTo: overlay.trailingAnchor),
                host.topAnchor.constraint(equalTo: overlay.topAnchor),
                host.bottomAnchor.constraint(equalTo: overlay.bottomAnchor),
            ])
        }
        context.coordinator.host = host
        return view
    }

    func updateNSView(_ nsView: AVPlayerView, context: Context) {
        if nsView.player !== player {
            nsView.player = player
        }
        context.coordinator.host?.rootView = SubtitleOverlay(text: subtitle)
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    final class Coordinator {
        var host: PassthroughHostingView<SubtitleOverlay>?
    }
}

final class PassthroughHostingView<Content: View>: NSHostingView<Content> {
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

struct SubtitleOverlay: View {
    let text: String?

    var body: some View {
        VStack {
            Spacer()
            if let text {
                Text(text)
                    .font(.system(size: 28, weight: .semibold))
                    .foregroundStyle(.white)
                    .multilineTextAlignment(.center)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(.black.opacity(0.65))
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .padding(.bottom, 48)
                    .padding(.horizontal, 40)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .allowsHitTesting(false)
    }
}
