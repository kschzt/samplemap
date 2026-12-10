use anyhow::{Context, Result};
use rusqlite::{params, Connection};
use std::path::{Path, PathBuf};
use tauri::Manager;

pub fn db_path(app: &tauri::AppHandle) -> Result<PathBuf> {
    // Unified location to match Python worker venv/cache on Windows
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            let local_pb = PathBuf::from(local);
            let base = local_pb.join("SampleMap");
            let unified = base.join("samplemap.sqlite");
            let _ = std::fs::create_dir_all(&base);
            // One-time migrate from previous app_data_dir if needed
            if !unified.exists() {
                // prior Tauri app_data_dir location
                if let Ok(old_base) = app.path().app_data_dir() {
                    let old = old_base.join("synthmap.sqlite");
                    if old.exists() {
                        let _ = std::fs::copy(&old, &unified);
                    }
                }
                // migrate from old SynthMap folder/name
                let old_named = local_pb.join("SynthMap").join("synthmap.sqlite");
                if !unified.exists() && old_named.exists() {
                    let _ = std::fs::copy(&old_named, &unified);
                }
            }
            return Ok(unified);
        }
    }

    // Non-Windows: use ~/.local/share/samplemap/samplemap.sqlite
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let home_pb = PathBuf::from(home);
            let base = home_pb.join(".local").join("share").join("samplemap");
            let unified = base.join("samplemap.sqlite");
            let _ = std::fs::create_dir_all(&base);
            if !unified.exists() {
                if let Ok(old_base) = app.path().app_data_dir() {
                    let old = old_base.join("synthmap.sqlite");
                    if old.exists() {
                        let _ = std::fs::copy(&old, &unified);
                    }
                }
                // migrate from old synthmap path
                let old_named = home_pb
                    .join(".local")
                    .join("share")
                    .join("synthmap")
                    .join("synthmap.sqlite");
                if !unified.exists() && old_named.exists() {
                    let _ = std::fs::copy(&old_named, &unified);
                }
            }
            return Ok(unified);
        }
    }

    // Fallback to Tauri app_data_dir
    let base = app
        .path()
        .app_data_dir()
        .context("no app_data_dir path available")?;
    std::fs::create_dir_all(&base).ok();
    Ok(base.join("samplemap.sqlite"))
}

pub fn open_or_create(path: &Path) -> Result<Connection> {
    let conn = Connection::open(path).with_context(|| format!("open db at {}", path.display()))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    migrate(&conn)?;
    Ok(conn)
}

fn migrate(conn: &Connection) -> Result<()> {
    conn.execute_batch(include_str!("../python/schema.sql"))?;
    Ok(())
}

pub struct FileRow<'a> {
    pub path: &'a str,
    pub name: &'a str,
    pub size_bytes: i64,
    pub duration: Option<f64>,
    // Nanoseconds since the Unix epoch.
    pub mtime: i64,
}

pub fn upsert_file(conn: &Connection, f: &FileRow) -> Result<()> {
    conn.execute(
        r#"
        INSERT INTO files(path, name, size_bytes, duration, mtime)
        VALUES(?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
            name=excluded.name,
            size_bytes=excluded.size_bytes,
            duration=excluded.duration,
            mtime=excluded.mtime
        WHERE files.mtime <> excluded.mtime OR files.size_bytes <> excluded.size_bytes;
        "#,
        params![f.path, f.name, f.size_bytes, f.duration, f.mtime],
    )?;
    Ok(())
}

pub fn file_count(conn: &Connection) -> Result<i64> {
    let mut stmt = conn.prepare("SELECT COUNT(*) FROM files")?;
    let cnt: i64 = stmt.query_row([], |r| r.get(0))?;
    Ok(cnt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_changes_invalidate_cache_but_unchanged_files_keep_it() -> Result<()> {
        let conn = Connection::open_in_memory()?;
        migrate(&conn)?;
        let mut file = FileRow {
            path: "/samples/kick.wav",
            name: "kick.wav",
            size_bytes: 100,
            duration: None,
            mtime: 1_700_000_000_000_000_000,
        };
        upsert_file(&conn, &file)?;
        let cache = "INSERT INTO embeddings VALUES(1, 1, x'00000000');
                     INSERT INTO coords VALUES(1, 0.25, 0.5);";
        conn.execute_batch(cache)?;
        upsert_file(&conn, &file)?;
        let counts = || -> rusqlite::Result<(i64, i64)> {
            conn.query_row(
                "SELECT (SELECT COUNT(*) FROM embeddings), (SELECT COUNT(*) FROM coords)",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
        };
        assert_eq!(counts()?, (1, 1));

        for (mtime, size_bytes) in [
            (file.mtime + 100, file.size_bytes),
            (file.mtime + 100, file.size_bytes + 1),
        ] {
            file.mtime = mtime;
            file.size_bytes = size_bytes;
            upsert_file(&conn, &file)?;
            assert_eq!(counts()?, (0, 0));
            assert_eq!(file_count(&conn)?, 1);
            conn.execute_batch(cache)?;
        }
        Ok(())
    }
}
