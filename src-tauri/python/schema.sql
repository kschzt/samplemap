CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    duration REAL,
    mtime INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS embeddings (
    file_id INTEGER PRIMARY KEY,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS coords (
    file_id INTEGER PRIMARY KEY,
    x REAL NOT NULL,
    y REAL NOT NULL,
    FOREIGN KEY(file_id) REFERENCES files(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_files_path ON files(path);
CREATE INDEX IF NOT EXISTS idx_embeddings_file ON embeddings(file_id);
CREATE INDEX IF NOT EXISTS idx_coords_file ON coords(file_id);

CREATE TRIGGER IF NOT EXISTS invalidate_file_cache
AFTER UPDATE OF mtime, size_bytes ON files
WHEN OLD.mtime <> NEW.mtime OR OLD.size_bytes <> NEW.size_bytes
BEGIN
    DELETE FROM embeddings WHERE file_id = NEW.id;
    DELETE FROM coords WHERE file_id = NEW.id;
END;

INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', '2');
