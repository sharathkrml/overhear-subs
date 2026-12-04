import Foundation

enum SRTExporter {
    static func export(segments: [SubtitleSegment], to url: URL) throws {
        let srt = segments.enumerated().map { idx, seg in
            "\(idx + 1)\n\(format(seg.start)) --> \(format(seg.end))\n\(seg.text)\n"
        }.joined(separator: "\n")
        try srt.write(to: url, atomically: true, encoding: .utf8)
    }

    private static func format(_ seconds: Double) -> String {
        let totalMs = max(0, Int((seconds * 1000).rounded()))
        let h = totalMs / 3_600_000
        let m = (totalMs % 3_600_000) / 60_000
        let s = (totalMs % 60_000) / 1000
        let ms = totalMs % 1000
        return String(format: "%02d:%02d:%02d,%03d", h, m, s, ms)
    }
}
