import Foundation
import SQLite3

final class SubtitleStore {
    static let shared = SubtitleStore()

    private let db: OpaquePointer?
    private let queue = DispatchQueue(label: "LiveTranslate.SubtitleStore")

    convenience init() {
        let base = ModelStore.shared.baseDir
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        self.init(dbURL: base.appendingPathComponent("library.sqlite"))
    }

    init(dbURL: URL) {
        var handle: OpaquePointer?
        if sqlite3_open(dbURL.path, &handle) != SQLITE_OK {
            // shortcut: cache disabled if DB can't open; transcription still works.
            print("SubtitleStore: failed to open \(dbURL.path)")
            self.db = nil
            return
        }
        self.db = handle
        Self.exec(handle, """
        CREATE TABLE IF NOT EXISTS transcripts (
          video_path TEXT NOT NULL,
          video_size INTEGER NOT NULL,
          video_mtime REAL NOT NULL,
          model TEXT NOT NULL,
          mode TEXT NOT NULL,
          segments_json TEXT NOT NULL,
          updated_at REAL NOT NULL,
          PRIMARY KEY(video_path, video_size, video_mtime, model, mode)
        );
        """)
    }

    deinit {
        if let db { sqlite3_close(db) }
    }

    func load(videoURL: URL, model: WhisperModelOption, mode: TranscriptionMode) -> [SubtitleSegment]? {
        guard let db else { return nil }
        guard let meta = Self.meta(for: videoURL) else { return nil }
        return queue.sync {
            let sql = """
            SELECT segments_json FROM transcripts
            WHERE video_path=? AND video_size=? AND video_mtime=? AND model=? AND mode=?
            LIMIT 1;
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, meta.path)
            sqlite3_bind_int64(stmt, 2, meta.size)
            sqlite3_bind_double(stmt, 3, meta.mtime)
            bindText(stmt, 4, model.rawValue)
            bindText(stmt, 5, mode.rawValue)
            guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
            guard let cstr = sqlite3_column_text(stmt, 0) else { return nil }
            let json = String(cString: cstr)
            return try? JSONDecoder().decode([SubtitleSegment].self, from: Data(json.utf8))
        }
    }

    func save(videoURL: URL, model: WhisperModelOption, mode: TranscriptionMode, segments: [SubtitleSegment]) {
        guard let db else { return }
        guard let meta = Self.meta(for: videoURL) else { return }
        guard let data = try? JSONEncoder().encode(segments),
              let json = String(data: data, encoding: .utf8) else { return }
        queue.sync {
            let sql = """
            INSERT INTO transcripts(video_path,video_size,video_mtime,model,mode,segments_json,updated_at)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(video_path,video_size,video_mtime,model,mode)
            DO UPDATE SET segments_json=excluded.segments_json, updated_at=excluded.updated_at;
            """
            var stmt: OpaquePointer?
            guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return }
            defer { sqlite3_finalize(stmt) }
            bindText(stmt, 1, meta.path)
            sqlite3_bind_int64(stmt, 2, meta.size)
            sqlite3_bind_double(stmt, 3, meta.mtime)
            bindText(stmt, 4, model.rawValue)
            bindText(stmt, 5, mode.rawValue)
            bindText(stmt, 6, json)
            sqlite3_bind_double(stmt, 7, Date().timeIntervalSince1970)
            sqlite3_step(stmt)
        }
    }

    private static func meta(for url: URL) -> (path: String, size: Int64, mtime: Double)? {
        let path = url.standardizedFileURL.path
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path) else { return nil }
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        return (path, size, mtime)
    }

    private static func exec(_ db: OpaquePointer?, _ sql: String) {
        guard let db else { return }
        sqlite3_exec(db, sql, nil, nil, nil)
    }
}

private func bindText(_ stmt: OpaquePointer?, _ index: Int32, _ value: String) {
    // SQLITE_TRANSIENT tells SQLite to copy the string immediately.
    let transient = unsafeBitCast(OpaquePointer(bitPattern: -1), to: sqlite3_destructor_type.self)
    value.withCString { cstr in
        sqlite3_bind_text(stmt, index, cstr, -1, transient)
    }
}
