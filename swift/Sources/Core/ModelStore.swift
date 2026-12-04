import CryptoKit
import Foundation

final class ModelStore {
    static let shared = ModelStore()

    private let fm = FileManager.default
    private let customBaseDir: URL?

    init(baseDir: URL? = nil) {
        customBaseDir = baseDir
    }

    var baseDir: URL {
        if let customBaseDir { return customBaseDir }
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSupport.appendingPathComponent("LiveTranslate", isDirectory: true)
    }

    var modelsDir: URL { baseDir.appendingPathComponent("Models", isDirectory: true) }

    func modelURL(for model: WhisperModelOption) -> URL {
        modelsDir.appendingPathComponent(model.fileName)
    }

    func isInstalled(model: WhisperModelOption) -> Bool {
        fm.fileExists(atPath: modelURL(for: model).path)
    }

    func installedSize(model: WhisperModelOption) -> Int64? {
        let path = modelURL(for: model).path
        guard let attrs = try? fm.attributesOfItem(atPath: path) else { return nil }
        return (attrs[.size] as? NSNumber)?.int64Value
    }

    func ensureDirs() throws {
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
    }

    func delete(model: WhisperModelOption) throws {
        let urls = [
            modelURL(for: model),
            modelsDir.appendingPathComponent(model.fileName + ".download"),
        ]
        for url in urls where fm.fileExists(atPath: url.path) {
            try fm.removeItem(at: url)
        }
    }

    private func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1024 * 1024) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    func download(model: WhisperModelOption, progress: @escaping (Double) -> Void) async throws {
        try ensureDirs()
        let dest = modelURL(for: model)
        if fm.fileExists(atPath: dest.path) {
            progress(1.0)
            return
        }

        let (bytes, response) = try await URLSession.shared.bytes(from: model.downloadURL)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw NSError(domain: "LiveTranslate", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "Download failed with HTTP \(http.statusCode)"])
        }
        let expectedBytes = response.expectedContentLength
        let tmp = modelsDir.appendingPathComponent(model.fileName + ".download")
        if fm.fileExists(atPath: tmp.path) { try fm.removeItem(at: tmp) }
        fm.createFile(atPath: tmp.path, contents: nil)
        let handle = try FileHandle(forWritingTo: tmp)
        defer { try? handle.close() }

        var received: Int64 = 0
        var buffer = Data()
        buffer.reserveCapacity(1024 * 1024)
        var lastReport = Date()
        for try await byte in bytes {
            buffer.append(byte)
            received += 1
            if buffer.count >= 1024 * 1024 {
                try handle.write(contentsOf: buffer)
                buffer.removeAll(keepingCapacity: true)
                let now = Date()
                if now.timeIntervalSince(lastReport) >= 0.2 {
                    lastReport = now
                    if expectedBytes > 0 {
                        progress(Double(received) / Double(expectedBytes))
                    }
                }
            }
        }
        if !buffer.isEmpty {
            try handle.write(contentsOf: buffer)
        }
        try handle.close()

        let attrs = try fm.attributesOfItem(atPath: tmp.path)
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        guard size > 1_000_000 else {
            try? fm.removeItem(at: tmp)
            throw NSError(domain: "LiveTranslate", code: 2, userInfo: [NSLocalizedDescriptionKey: "Downloaded file looks too small"])
        }

        if let expected = model.sha256, !expected.isEmpty {
            let hash = try sha256(of: tmp)
            guard hash == expected.lowercased() else {
                try? fm.removeItem(at: tmp)
                throw NSError(domain: "LiveTranslate", code: 1, userInfo: [NSLocalizedDescriptionKey: "Checksum mismatch for \(model.fileName)"])
            }
        }

        if fm.fileExists(atPath: dest.path) { try fm.removeItem(at: dest) }
        try fm.moveItem(at: tmp, to: dest)
        progress(1.0)
    }
}
