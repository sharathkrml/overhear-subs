import AVFoundation
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @EnvironmentObject private var app: AppModel

    var body: some View {
        VStack(spacing: 0) {
            header
            if let error = app.error {
                ErrorBanner(error: error) { app.recover(from: $0) } dismiss: { app.dismissError() }
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)
            }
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
        HStack(spacing: 10) {
            Button {
                app.openVideo()
            } label: {
                Label("Open Video…", systemImage: "folder")
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut("o", modifiers: .command)
            .help("Open a local video (⌘O)")

            Button {
                app.retranscribe()
            } label: {
                Image(systemName: "arrow.clockwise")
            }
            .disabled(app.videoURL == nil || app.isTranscribing || app.downloadingModel != nil)
            .help(retranscribeHelp)
            .accessibilityLabel("Re-transcribe")

            Button {
                app.exportSRT()
            } label: {
                Label("Export SRT", systemImage: "square.and.arrow.up")
            }
            .disabled(app.segments.isEmpty)
            .keyboardShortcut("e", modifiers: .command)
            .help("Export subtitles as an SRT file (⌘E)")

            Divider().frame(height: 18)

            Picker("Model", selection: $app.selectedModel) {
                ForEach(WhisperModelOption.allCases) { option in
                    Text(option.label).tag(option)
                }
            }
            .frame(width: 175)

            Picker("Mode", selection: $app.mode) {
                ForEach(TranscriptionMode.allCases) { mode in
                    Text(mode.label).tag(mode)
                }
            }
            .frame(width: 215)

            Button {
                app.showModelSheet = true
            } label: {
                Label("Models", systemImage: "shippingbox")
            }
            .help("Download or remove Whisper models")

            Spacer()

            Toggle("Subtitles", isOn: $app.subtitlesEnabled)
                .toggleStyle(.switch)

            Button {
                app.showSidebar.toggle()
            } label: {
                Image(systemName: "sidebar.left")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(app.showSidebar ? .primary : .secondary)
            .help(app.showSidebar ? "Hide Captions panel" : "Show Captions panel")
            .accessibilityLabel("Captions panel")
            .accessibilityValue(app.showSidebar ? "Shown" : "Hidden")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
    }

    private var retranscribeHelp: String {
        if app.videoURL == nil { return "Open a video first." }
        if app.isTranscribing { return "Wait for the current transcription to finish." }
        if app.downloadingModel != nil { return "Wait for the model download to finish." }
        if app.modelStatus != .ready { return "Download \(app.selectedModel.label) first." }
        return "Replace the current subtitles with a fresh transcription"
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
                VStack {
                    Spacer()
                    VStack(spacing: 12) {
                        Image(systemName: "film")
                            .font(.system(size: 44))
                            .foregroundStyle(.secondary)
                        Text("Open a local video to start")
                            .foregroundStyle(.secondary)
                        Text("Subtitles are generated on this Mac and appear while it plays.")
                            .font(.callout)
                            .foregroundStyle(.secondary)
                        Button("Open Video…") { app.openVideo() }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.large)
                    }
                    Spacer()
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
                VStack(spacing: 10) {
                    Spacer()
                    Image(systemName: "captions.bubble")
                        .font(.system(size: 28))
                        .foregroundStyle(.secondary)
                    Text(sidebarEmptyTitle)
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

    private var sidebarEmptyTitle: String {
        if app.isTranscribing { return "Transcribing…" }
        if app.videoURL == nil { return "No video open" }
        return "No captions yet"
    }

    private var statusBar: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(app.modelStatus.color)
                .frame(width: 8, height: 8)
                .accessibilityHidden(true)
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
                Button("Cancel") { app.cancelTranscription() }
                    .controlSize(.small)
                    .help("Stop generating subtitles")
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
