import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject private var app: AppModel

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            HSplitView {
                playerArea
                    .frame(minWidth: 520, minHeight: 360)
                if app.showSidebar {
                    captionSidebar
                        .frame(minWidth: 280, idealWidth: 340, maxWidth: 420)
                }
            }
            Divider()
            statusBar
        }
        .frame(minWidth: 1000, minHeight: 680)
        .sheet(isPresented: $app.showModelSheet) {
            ModelDownloadSheet()
                .environmentObject(app)
        }
        .onChange(of: app.selectedModel) { _, _ in
            app.modelOrModeChanged()
        }
        .onChange(of: app.mode) { _, _ in
            app.modelOrModeChanged()
        }
    }

    private var header: some View {
        HStack(spacing: 12) {
            Button("Open Video") { app.openVideo() }

            Button {
                app.showModelSheet = true
            } label: {
                Label("Models", systemImage: "arrow.down.circle")
            }

            Button("Export SRT") { app.exportSRT() }
                .disabled(app.segments.isEmpty)

            Divider().frame(height: 20)

            Picker("Model", selection: $app.selectedModel) {
                ForEach(WhisperModelOption.allCases) { option in
                    Text(option.label).tag(option)
                }
            }
            .frame(width: 150)

            Picker("Mode", selection: $app.mode) {
                ForEach(TranscriptionMode.allCases) { mode in
                    Text(mode.label).tag(mode)
                }
            }
            .frame(width: 190)

            Toggle("Subtitles", isOn: $app.subtitlesEnabled)
                .toggleStyle(.switch)

            Toggle("Captions Panel", isOn: $app.showSidebar)
                .toggleStyle(.switch)

            Spacer()
        }
        .padding(12)
    }

    private var playerArea: some View {
        ZStack(alignment: .bottom) {
            Color.black
            if let player = app.player {
                PlayerView(player: player)
                    .overlay(alignment: .bottom) {
                        if app.subtitlesEnabled, let text = app.currentSubtitleText {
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
                                .transition(.opacity)
                        }
                    }
            } else {
                VStack(spacing: 12) {
                    Image(systemName: "film")
                        .font(.system(size: 44))
                        .foregroundStyle(.secondary)
                    Text("Open a local video to start")
                        .foregroundStyle(.secondary)
                    Text("Subtitles will appear progressively after processing starts.")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }

            if app.videoURL != nil {
                GeometryReader { geo in
                    let total: Double = {
                        if app.videoDurationSeconds > 0 { return app.videoDurationSeconds }
                        let maxEnd = app.transcribedRanges.map(\.end).max() ?? 0
                        if maxEnd > 0 && maxEnd < 1_000_000 { return maxEnd } // scale to known range until duration loads
                        return 1
                    }()
                    ZStack(alignment: .leading) {
                        Rectangle().fill(Color.white.opacity(0.08))
                        ForEach(Array(app.transcribedRanges.enumerated()), id: \.offset) { _, r in
                            let start = min(max(0, r.start), total)
                            let end = min(max(start, r.end), total)
                            let x = geo.size.width * CGFloat(start / total)
                            let w = geo.size.width * CGFloat((end - start) / total)
                            Rectangle()
                                .fill(Color.green.opacity(0.9))
                                .frame(width: max(0, w))
                                .offset(x: x)
                        }
                    }
                }
                .frame(height: 3)
                .allowsHitTesting(false)
                .accessibilityLabel("Transcription progress")
                .accessibilityValue("\(Int(app.progress * 100)) percent")
            }
        }
    }

    private var captionSidebar: some View {
        VStack(spacing: 0) {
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
            Divider()

            if app.segments.isEmpty {
                VStack(spacing: 8) {
                    Spacer()
                    Image(systemName: "captions.bubble")
                        .font(.system(size: 28))
                        .foregroundStyle(.secondary)
                    Text(app.isTranscribing ? "Transcribing..." : "No captions loaded")
                        .foregroundStyle(.secondary)
                    if !app.isTranscribing, app.videoURL != nil {
                        Text("Download a model or wait for transcription.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                    }
                    Spacer()
                }
                .padding()
            } else {
                ScrollViewReader { proxy in
                    List(app.segments) { seg in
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
                            }
                            .padding(.vertical, 2)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .listRowBackground(seg.id == app.currentSegmentID ? Color.accentColor.opacity(0.15) : Color.clear)
                        .id(seg.id)
                    }
                    .listStyle(.plain)
                    .onChange(of: app.currentSegmentID) { _, id in
                        if let id {
                            withAnimation(.easeInOut(duration: 0.15)) {
                                proxy.scrollTo(id, anchor: .center)
                            }
                        }
                    }
                }
            }
        }
        .background(Color(nsColor: .windowBackgroundColor))
    }

    private var statusBar: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(app.modelStatus.color)
                .frame(width: 8, height: 8)
            Text(app.statusLine)
                .font(.callout)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Spacer()
            if app.isTranscribing {
                ProgressView(value: app.progress)
                    .frame(width: 180)
                Text("\(Int(app.progress * 100))%")
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
            } else if app.downloadingModel != nil {
                ProgressView(value: app.downloadProgress)
                    .frame(width: 180)
                Text("\(Int(app.downloadProgress * 100))%")
                    .font(.callout.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
    }

    private static func timeLabel(_ seconds: Double) -> String {
        let total = max(0, Int(seconds))
        let m = total / 60
        let s = total % 60
        return String(format: "%02d:%02d", m, s)
    }
}
