import AVFoundation
import Foundation

struct AudioChunk {
    let samples: [Float]
    let startTime: Double
    let duration: Double
}

enum AudioChunker {
    /// Reads audio from a video URL and yields 16kHz mono Float32 chunks.
    /// shortcut: buffers decoded samples in memory (ok for milestone 1 on M1 Pro 16GB); stream-window chunking needed for very long videos.
    static func chunks(from url: URL, chunkSeconds: Double = 10, overlapSeconds: Double = 1) throws -> [AudioChunk] {
        let asset = AVURLAsset(url: url)
        guard let track = asset.tracks(withMediaType: .audio).first else {
            throw NSError(domain: "LiveTranslate", code: 10, userInfo: [NSLocalizedDescriptionKey: "No audio track found"])
        }

        let reader = try AVAssetReader(asset: asset)
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000.0,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw NSError(domain: "LiveTranslate", code: 11, userInfo: [NSLocalizedDescriptionKey: "Cannot read audio track"])
        }
        reader.add(output)
        guard reader.startReading() else {
            throw NSError(domain: "LiveTranslate", code: 12, userInfo: [NSLocalizedDescriptionKey: reader.error?.localizedDescription ?? "Failed to start audio reader"])
        }

        var allSamples: [Float] = []
        while reader.status == .reading {
            guard let sampleBuffer = output.copyNextSampleBuffer() else { break }
            guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }
            let length = CMBlockBufferGetDataLength(blockBuffer)
            var data = Data(count: length)
            data.withUnsafeMutableBytes { ptr in
                guard let base = ptr.baseAddress else { return }
                CMBlockBufferCopyDataBytes(blockBuffer, atOffset: 0, dataLength: length, destination: base)
            }
            let count = length / MemoryLayout<Float>.size
            data.withUnsafeBytes { ptr in
                let floatPtr = ptr.bindMemory(to: Float.self)
                allSamples.append(contentsOf: floatPtr.prefix(count))
            }
            CMSampleBufferInvalidate(sampleBuffer)
        }
        if reader.status == .failed {
            throw reader.error ?? NSError(domain: "LiveTranslate", code: 13, userInfo: [NSLocalizedDescriptionKey: "Audio read failed"])
        }

        let sampleRate = 16000.0
        let chunkSamples = Int(chunkSeconds * sampleRate)
        let overlapSamples = Int(overlapSeconds * sampleRate)
        let step = max(1, chunkSamples - overlapSamples)
        if allSamples.isEmpty { return [] }

        var result: [AudioChunk] = []
        var start = 0
        while start < allSamples.count {
            let end = min(start + chunkSamples, allSamples.count)
            let slice = Array(allSamples[start..<end])
            let startTime = Double(start) / sampleRate
            let duration = Double(slice.count) / sampleRate
            result.append(AudioChunk(samples: slice, startTime: startTime, duration: duration))
            if end == allSamples.count { break }
            start += step
        }
        return result
    }
}
