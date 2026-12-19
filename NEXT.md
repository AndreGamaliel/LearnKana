# NEXT.md: quick handoff (read this first, then only what you need)

Project: **LearnKana**, an offline native Japanese learning app (Rust + Slint). Owner is moving to their
**Windows 10 LTSC 2021 PC** (RX 5700 XT 8 GB, 32 GB RAM, XP-Pen tablet) to build, download optional datasets/AI,
and verify. See `PC_SETUP.md` for all Windows requirements, download URLs, and commands.

## State (what is coded & tested)
- `crates/core` (UI independent): `kana`, `srs`, `progress` (`progress.db` + JSON backup + unlock gating),
  `quiz`, `session` (Practice + SRS Review due), `checker` (lenient readability via `fontdue` + Chamfer),
  `dictionary` (SQLite FTS5 `dictionary.db` or starter TOML fallback + `wana_kana`), `grammar` (offline rules
  + romaji normalization), `ai` (GGUF header validation + `llama-cli` Vulkan runner), `lessons`, `kanji`,
  `settings`, `canvas`, `stroke`.
- `tools/data-builder`: CLI crate parsing JMdict XML, KANJIDIC2 XML, and Tatoeba TSVs into `dictionary.db`
  (tested offline with fixtures; no raw datasets committed).
- `content/`: editable `lessons.toml`, `starter_words.toml`, `starter_sentences.toml`, `starter_kanji.toml`.
- `crates/app/ui`: 11-page sidebar app — **Home**, **Lessons**, **Kana**, **Words**, **Sentences**,
  **Dictionary**, **Grammar** (rules + Local AI GGUF menu), **Practice**, **Write**, **Kanji**, **Settings**
  (themes, accent, text size, high contrast, reading/romaji, backups, Credits). Bundled font: Rounded M+ 1c (OFL).
- Docs: `PC_SETUP.md` (full Windows PC setup & download links), `THIRD_PARTY_LICENSES.md`, `PLAN.md`, `README.md`.
- Verified on Arch Linux only. **Not yet built or tested on Windows / with XP-Pen.**

## Do next on Windows PC (see `PC_SETUP.md`)
1. Clone & run `cargo run --release -p learnkana`; test XP-Pen drawing smoothness/offset/lag.
2. Optional: download JMdict, KANJIDIC2, Tatoeba into `C:\LearnKanaData` and run `learnkana-data-builder`
   to generate `%APPDATA%\LearnKana\dictionary.db`.
3. Optional: download Windows Vulkan `llama.cpp` + `Qwen2.5-7B-Instruct-Q4_K_M.gguf` and wire paths in Grammar tab.
4. Next coding polish (after Windows verification):
   - KanjiVG stroke-by-stroke animation on Kanji page + full KANJIDIC2 loading from `dictionary.db`.
   - Female offline audio clips (Kokoro-82M vs VOICEVOX listening test + `rodio` playback).
   - Multi-character word/sentence writing segmentation in `checker.rs`.
   - GitHub Actions CI (`windows-latest` + `ubuntu-latest`) and Windows MSI/NSIS installer.

## Rules (short)
- Offline only. Must run on a clean Windows 10 LTSC (no WebView2, no language packs).
- Never commit raw datasets, `.db`, `.gguf`, or large audio.
- Handwriting checker must stay lenient (readable or not, ignore stroke order).
- Slint gotchas: do not name callbacks like enum keywords (`start`); give root layouts explicit x/y/width/height;
  `ColorScheme` is built in, `Palette` is imported from `std-widgets.slint`.
- Before every commit run: `cargo clippy --workspace --all-targets -q && cargo test --workspace -q`
- Save tokens: do not poll/watch background builds or tests; wait for completion notification, and use `-q`.
- Update this file and `PLAN.md` progress when a milestone lands.
