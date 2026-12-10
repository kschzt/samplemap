use crate::db;
use anyhow::{Context, Result};
use std::{
    path::PathBuf,
    process::{Command, Stdio},
};
use tauri::{AppHandle, Manager};

fn find_worker(app: &AppHandle) -> Result<PathBuf> {
    // Prefer bundled resource dir
    if let Ok(dir) = app.path().resource_dir() {
        let p = dir.join("python").join("worker.py");
        if p.exists() {
            return Ok(p);
        }
    }
    // Fallback: search upwards from current exe for /python/worker.py (dev mode)
    let mut exe_dir = std::env::current_exe()?
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    for _ in 0..6 {
        let p = exe_dir.join("python").join("worker.py");
        if p.exists() {
            return Ok(p);
        }
        if let Some(parent) = exe_dir.parent() {
            exe_dir = parent.to_path_buf();
        } else {
            break;
        }
    }
    // Fallbacks relative to current working directory in dev
    let here = std::env::current_dir()?;
    let candidates = [
        here.join("python").join("worker.py"),
        here.join("src-tauri").join("python").join("worker.py"),
        here.join("app")
            .join("src-tauri")
            .join("python")
            .join("worker.py"),
        here.join("..")
            .join("src-tauri")
            .join("python")
            .join("worker.py"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    anyhow::bail!("worker.py not found in resources or nearby filesystem")
}

fn find_python() -> String {
    // Prefer the Windows py launcher
    if cfg!(target_os = "windows") {
        return "py".to_string();
    }
    "python3".to_string()
}

pub fn run_pipeline(app: &AppHandle, stage: &str) -> Result<()> {
    let dbp = db::db_path(app)?;
    let worker = find_worker(app)?;
    let python = find_python();
    let args = if cfg!(target_os = "windows") && python == "py" {
        vec![
            "-3".into(),
            worker.to_string_lossy().to_string(),
            dbp.to_string_lossy().to_string(),
            stage.into(),
        ]
    } else {
        vec![
            worker.to_string_lossy().to_string(),
            dbp.to_string_lossy().to_string(),
            stage.into(),
        ]
    };
    let output = Command::new(python)
        .args(args)
        .stdout(Stdio::inherit())
        .output()
        .context("failed to start Python 3 (required for embeddings)")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let error = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .unwrap_or("no error output");
        anyhow::bail!("python worker exited with {}: {}", output.status, error);
    }
    Ok(())
}
