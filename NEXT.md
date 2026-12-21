# NEXT.md: quick handoff (read this first, then only what you need)

Project: **LearnKana**, an offline native Japanese learning app (Rust + Slint, GPL-3.0). Built and verified on **Windows 10 IoT Enterprise LTSC 2021** (AMD RX 5700 XT 8 GB Vulkan0, 32 GB RAM, XP-Pen drawing tablet). See [PC_SETUP.md](PC_SETUP.md) for setup details and model links.

## State (what is coded, built & verified on Windows)
- **Toolchain & release binary:** Rust `1.100.1` (`stable-x86_64-pc-windows-msvc`), VS 2022 Build Tools, `target\release\learnkana.exe` built with `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` (no console window) and Slint WGPU GPU renderer (`renderer-femtovg-wgpu`). 61/61 workspace tests pass, `clippy --all-targets -- -D warnings` clean.
- **Core (`crates/core`):**
  - `kana`, `srs`, `progress` (`progress.db` + JSON backup + unlock gating), `quiz`, `session` (Practice + SRS Review due), `lessons`, `kanji`, `settings`.
  - `dictionary` (SQLite FTS5 `dictionary.db` or starter TOML fallback + `wana_kana`) and `grammar` (offline rules + romaji normalization).
  - `canvas` & `stroke`: separated `committed` + `active_layer` with cropped dirty-rect GPU overlay (~40 KB per move instead of 4 MB full sheet), mode-scaled stabilizer rope (`90 px` Single / `42 px` Word / `16 px` Sheet), and Catmull-Rom smoothing.
  - `checker` & `onnx_ocr`: lenient readability checker (`fontdue` + Chamfer fallback) + native `ort` integration for `LT8/japanese-handwriting-onnx` (3,082 Kana + Kanji classes, CPU ~3 ms) feeding top-3 OCR candidates into Qwen.
  - `ai`: GGUF validation, persistent loopback `llama-server` worker (`127.0.0.1`, `-ngl 99`, `--cache-reuse 256`, optional Fast Vulkan `-fa on -ctk q8_0 -ctv q8_0` with safe fallback, optional startup auto-warm, clean exit & model-switch shutdown), live SSE token streaming with instant Stop/Cancel & overlap guard, multi-turn follow-up chat (up to 6 turns), persistent disk+memory reply cache (`%APPDATA%\LearnKana\ai_cache.json`) with Regenerate bypass, `llama-cli` fallback, and recursive folder scanner.
  - `libra_tts` & `tts`: native Rust `Ekam/Libra-TTS` (16 languages, 8 voices) + `Kokoro-82M` fallback with anti-cutoff buffering (short words <= 14 chars decode fully before playback; longer sentences stream with 8-frame first chunk), generous frame budget, mid-synthesis cancellation, silence trimming + 8/12 ms fade-in/out + 120 ms WASAPI tail pad, Normal (1.0×) / Slow (0.75×) learner speed toggle, 92-kana background pre-warmer, engine-aware voice picker, and disk PCM cache count/clear.
- **UI (`crates/app/ui`):** 12-page sidebar app — **Home**, **Lessons**, **Kana**, **Words**, **Sentences**, **Dictionary**, **Grammar**, **Local AI** (folder scanner + 1-click selectors for LLM, runner, OCR, TTS, Vision mmproj + 16-language / 8-voice picker), **Practice**, **Write** (3 modes: `Single Char`, `Word / Sentence`, `All-Kana Sheet` with pen-safe `PenSafeScroll` / `PenScrollBar`, active-stroke overlay, pen cursor ring, brush/stabilizer controls), **Kanji**, **Settings**.
- **Local external models (outside git repo — never commit):**
  - `C:\Models\Qwen3.5-4B-Q8_0.gguf`, `C:\Models\Qwen3VL-8B-Instruct-Q4_K_M.gguf`
  - `C:\Models\japanese-handwriting-onnx\` (`model.fp16.onnx`, `labels.json`, `confusable.json`)
  - `C:\Models\libra-tts\` (`Ekam/Libra-TTS`) & `C:\Models\kokoro-82m-onnx\`
  - `C:\Tools\llama-cpp\` (`llama-cli.exe`, `llama-mtmd-cli.exe`, `llama-completion.exe` — Vulkan GPU verified)

## Performance & Optimization Plan (Next Session)
1. **Local AI & TTS Polish — DONE (verify live on Windows RX 5700 XT + XP-Pen):**
   - Local AI: persistent loopback `llama-server.exe` (`127.0.0.1`), SSE streaming, instant **Stop** button + request overlap guard, multi-turn follow-up chat, **Regenerate** (bypass cache), **Auto-warm on startup**, **Fast Vulkan** (`-fa on -ctk q8_0 -ctv q8_0` with safe fallback), `Warm/Unload VRAM`, and `Clear cache`.
   - TTS: fixed mid-word cutoff (short words <= 14 chars finish decoding before playback, 8-frame initial stream chunk, generous frame budget, 120 ms WASAPI tail pad), mid-synthesis cancellation, silence trim + soft fade, Normal/Slow (`1.0×`/`0.75×`) speed, **Pre-cache 92 Kana**, engine-aware Kokoro/Libra voice picker, and **Clear audio cache**.
2. **XP-Pen Drawing Latency (if any remains after testing):**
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
