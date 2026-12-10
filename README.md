# Sample Map

![Sample Map screenshot](./app.png)

Zoomable point‑cloud browser for WAV samples: scans a folder, embeds with CLAP (HTS‑AT), maps with UMAP, and renders a WebGL scatter; click any dot to instantly audition, copy its path, and reveal in Explorer.

Development: install Rust, Node.js, Python 3 (with `venv` and `pip`), and the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/), then `npm ci` and `npx tauri dev`. On Windows, Python must provide the `py -3` launcher. The first scan downloads the Python dependencies and pretrained model, so it needs an internet connection and sufficient disk space.

Build an installer with `npm run tauri -- build`. Installers include the frontend and Python worker, but Python 3 remains a prerequisite on the target machine. An optional CUDA build of PyTorch can accelerate embeddings.

Rescans compare file size and nanosecond modification time. Changed files lose their cached embedding and map point before re-embedding. Changes that preserve both metadata values are not detected. The first rescan after upgrading from second-resolution timestamps re-embeds existing samples once.

Regression checks: `python3 -m unittest discover -s src-tauri/tests -v`, `cargo test --manifest-path src-tauri/Cargo.toml --lib`, and `npm run build`.

Keyboard shortcuts:
- Left/Right (or Up/Down): navigate selection history and auto‑play
- Space: replay current selection
- Shift+Space: stop playback
- Left‑click: select + play
- Right‑drag: pan
- Wheel: zoom

Status: 0.1 — the basics are in and working. 

License: GPL-3.0.
