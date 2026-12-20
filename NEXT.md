# NEXT.md: quick handoff (read this first, then only what you need)

Project: **LearnKana**, an offline native Japanese learning app (Rust + Slint, GPL-3.0). Built and verified on **Windows 10 IoT Enterprise LTSC 2021** (AMD RX 5700 XT 8 GB Vulkan0, 32 GB RAM, XP-Pen drawing tablet). See [PC_SETUP.md](PC_SETUP.md) for setup details and model links.

## State (what is coded, built & verified on Windows)
- **Toolchain & release binary:** Rust `1.100.1` (`stable-x86_64-pc-windows-msvc`), VS 2022 Build Tools, `target\release\learnkana.exe` built with `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` (no console window) and Slint WGPU GPU renderer (`renderer-femtovg-wgpu`). 61/61 workspace tests pass, `clippy --all-targets -- -D warnings` clean.
- **Core (`crates/core`):**
  - `kana`, `srs`, `progress` (`progress.db` + JSON backup + unlock gating), `quiz`, `session` (Practice + SRS Review due), `lessons`, `kanji`, `settings`.
  - `dictionary` (SQLite FTS5 `dictionary.db` or starter TOML fallback + `wana_kana`) and `grammar` (offline rules + romaji normalization).
  - `canvas` & `stroke`: separated `committed` + `active_layer` with cropped dirty-rect GPU overlay (~40 KB per move instead of 4 MB full sheet), mode-scaled stabilizer rope (`90 px` Single / `42 px` Word / `16 px` Sheet), and Catmull-Rom smoothing.
  - `checker` & `onnx_ocr`: lenient readability checker (`fontdue` + Chamfer fallback) + native `ort` integration for `LT8/japanese-handwriting-onnx` (3,082 Kana + Kanji classes, CPU ~3 ms) feeding top-3 OCR candidates into Qwen.
  - `ai`: GGUF validation, Vulkan `llama-cli.exe` / `llama-mtmd-cli.exe` runner (`--single-turn --simple-io --reasoning off`), output cleaning, and recursive folder scanner (`scan_local_models`) for `C:\Models` and `C:\Tools\llama-cpp`.
  - `libra_tts` & `tts`: native Rust `Ekam/Libra-TTS` (Apache-2.0, 16 languages, 8 voices, default `ja` · `maya`) with chunked streaming decode (starts speaking after first 4 frames), physical-core thread scaling, persistent disk PCM cache (`%APPDATA%\LearnKana\tts_cache`), plus `Kokoro-82M` fast CPU fallback and `rodio` playback.
- **UI (`crates/app/ui`):** 12-page sidebar app — **Home**, **Lessons**, **Kana**, **Words**, **Sentences**, **Dictionary**, **Grammar**, **Local AI** (folder scanner + 1-click selectors for LLM, runner, OCR, TTS, Vision mmproj + 16-language / 8-voice picker), **Practice**, **Write** (3 modes: `Single Char`, `Word / Sentence`, `All-Kana Sheet` with pen-safe `PenSafeScroll` / `PenScrollBar`, active-stroke overlay, pen cursor ring, brush/stabilizer controls), **Kanji**, **Settings**.
- **Local external models (outside git repo — never commit):**
  - `C:\Models\Qwen3.5-4B-Q8_0.gguf`, `C:\Models\Qwen3VL-8B-Instruct-Q4_K_M.gguf`
  - `C:\Models\japanese-handwriting-onnx\` (`model.fp16.onnx`, `labels.json`, `confusable.json`)
  - `C:\Models\libra-tts\` (`Ekam/Libra-TTS`) & `C:\Models\kokoro-82m-onnx\`
  - `C:\Tools\llama-cpp\` (`llama-cli.exe`, `llama-mtmd-cli.exe`, `llama-completion.exe` — Vulkan GPU verified)

## Performance & Optimization Plan (Next Session)
1. **Local AI Speed (Biggest win — currently slow because `llama-cli.exe` cold-starts per click):**
   - **Persistent `llama-server.exe` worker (`127.0.0.1` loopback only):** Instead of spawning `llama-cli.exe` and reloading 4.2–4.7 GB into VRAM on every request (3–8 s cold-start overhead), launch `C:\Tools\llama-cpp\llama-server.exe` once (lazily on first AI request or via an optional "Keep AI Warm" toggle), reuse the loaded model across all prompts, auto-restart when switching models, and shut it down cleanly on app exit.
   - **Live token streaming (SSE):** Stream `/v1/chat/completions` (`stream: true`) directly into the **Local AI** and **Write → AI Check** reply boxes so text appears in ~100–250 ms instead of waiting for the full response.
   - **Vulkan & prompt tuning:** Pass `-ngl 99`, `--cache-reuse 256` (reuses system-prompt KV cache across queries), test `--flash-attn on` on RX 5700 XT, and set tight per-task `max_tokens` (e.g. 180–256 for writing/word checks). Note: switching `Qwen3.5-4B` from `Q8_0` (4.2 GB) to `Q4_K_M` (~2.6 GB) can also boost token/s ~1.6× due to VRAM bandwidth.
   - **Local reply cache:** Cache identical `(model, task, prompt)` tutor lookups so repeated word/sentence explanations return immediately.
2. **Libra-TTS Speed (further polish):**
   - Optional background pre-warmer for the 92 basic Hiragana/Katakana clips into `%APPDATA%\LearnKana\tts_cache` so the whole Kana chart speaks instantly on first click.
   - Benchmark quantized `talker.onnx` (if available) or static-shape optimization for faster first-chunk latency.
3. **XP-Pen Drawing Latency (if any remains after testing):**
   - Profile live WGPU frame pacing on Windows (`4 ms` timer vs direct frame-driven flush) and verify active-crop overlay feel on All-Kana Sheet.

## Do next
1. Verify current build on XP-Pen live:
   - **Write → All-Kana Sheet**: stylus drag draws cleanly (no unintended scrolling); scroll via wheel or right scrollbar.
   - **Write (all modes)**: check live ink responsiveness with cropped overlay + scaled stabilizer rope.
   - **Local AI**: test 1-click switching across `C:\Models` & `C:\Tools\llama-cpp`, and test `Libra-TTS` streaming + instant cached replay (and 1-click switch to `Kokoro-82M` when fast uncached speech is desired).
2. Optional datasets: download JMdict, KANJIDIC2, Tatoeba into `C:\LearnKanaData` and run `learnkana-data-builder` to build `%APPDATA%\LearnKana\dictionary.db`.
3. Next coding milestones:
   - KanjiVG stroke-by-stroke animation on Kanji page + full KANJIDIC2 loading from `dictionary.db`.
   - GitHub Actions CI (`windows-latest` + `ubuntu-latest`) and Windows MSI/NSIS installer.

## Rules (short)
- Offline only. Must run on a clean Windows 10 LTSC (no WebView2, no language packs).
- Never commit raw datasets, `.db`, `.gguf`, `.onnx`, or audio caches.
- Handwriting checker must stay lenient (readable or not, ignore stroke order).
- Slint gotchas: do not name callbacks like enum keywords (`start`); give root layouts explicit x/y/width/height; use `PenSafeScroll` (or `Flickable { interactive: false; }`) around pen-interactive content so Windows Ink/XP-Pen does not hijack drags as pan-scroll; avoid binding `Flickable.width` to scrollbar visibility.
- Before every commit run: `cargo clippy --workspace --all-targets -q -- -D warnings` and `cargo test --workspace -q`.
- Save tokens: do not poll/watch background builds or tests; wait for completion notification, and use `-q`.
- Update this file and `PLAN.md` progress when a milestone lands.
