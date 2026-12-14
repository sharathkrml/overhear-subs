import SwiftUI

struct CaptionPanel: View {
    @EnvironmentObject private var app: AppModel
    // scrollPosition can report the first visible row on initial layout; ignore
    // that so it does not read as a user scroll.
    @State private var readyToDetectScroll = false

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            if app.segments.isEmpty {
                emptyState
            } else {
                captionList
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var header: some View {
        HStack {
            Text("Captions")
                .font(.headline)
            Spacer()
            Text("\(app.segments.count)")
                .font(.caption.monospacedDigit())
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(.quaternary)
                .clipShape(Capsule())
        }
        .padding(12)
    }

    private var emptyState: some View {
        VStack(spacing: 10) {
            Spacer()
            Image(systemName: "captions.bubble")
                .font(.system(size: 28))
                .foregroundStyle(.secondary)
            Text(emptyTitle)
                .foregroundStyle(.secondary)
            if !app.isTranscribing, app.videoURL != nil {
                if app.modelStatus != .ready {
                    Text("Download \(app.selectedModel.label) to generate subtitles.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                    Button("Open Models") { app.showModelSheet = true }
                } else {
                    Text("Generate subtitles for this video.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Button("Start Transcription") { app.retranscribe() }
                }
            }
            Spacer()
        }
        .padding()
    }

    private var emptyTitle: String {
        if app.isTranscribing { return "Transcribing…" }
        if app.videoURL == nil { return "No video open" }
        return "No captions yet"
    }

    private var captionList: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 2) {
                ForEach(app.segments) { seg in
                    row(seg)
                }
            }
            .scrollTargetLayout()
            .padding(.vertical, 6)
        }
        .scrollPosition(id: $app.captionScrollID, anchor: .center)
        .onChange(of: app.captionScrollID) { _, id in
            // The binding only moves on a real scroll; if it left the playhead,
            // stop following until the user asks for it again.
            guard readyToDetectScroll, let id, let current = app.currentSegmentID else { return }
            app.isFollowing = (id == current)
        }
        .task {
            if app.isFollowing, let id = app.currentSegmentID {
                app.captionScrollID = id
            }
            try? await Task.sleep(for: .milliseconds(100))
            readyToDetectScroll = true
        }
        .overlay(alignment: .bottom) {
            if !app.isFollowing {
                Button {
                    app.followCurrentSegment()
                } label: {
                    Label("Jump to current line", systemImage: "arrow.down.to.line")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .padding(.bottom, 10)
                .help("Re-pin captions to playback (F)")
            }
        }
    }

    private func row(_ seg: SubtitleSegment) -> some View {
        Button {
            app.seek(to: seg)
        } label: {
            HStack(alignment: .top, spacing: 8) {
                Text(Self.timeLabel(seg.start))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .frame(width: 52, alignment: .leading)
                Text(seg.text)
                    .font(.callout)
                    .foregroundStyle(seg.id == app.currentSegmentID ? .primary : .secondary)
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(seg.id == app.currentSegmentID ? Color.accentColor.opacity(0.15) : Color.clear)
        .id(seg.id)
    }

    private static func timeLabel(_ seconds: Double) -> String {
        let total = max(0, Int(seconds))
        let m = total / 60
        let s = total % 60
        return String(format: "%02d:%02d", m, s)
    }
}
