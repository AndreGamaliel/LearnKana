# NEXT.md: quick handoff (read this first, then only what you need)

Project: **LearnKana**, an offline native Japanese learning app (Rust + Slint). Owner builds on Windows 10 LTSC,
dev laptop is Arch Linux. Full detail is in `PLAN.md`, so open it only for the section you need.

## State (what exists)
- `crates/core` (39 tests, UI independent): `kana` (all 104 kana, grouped, `from_id`, typed-answer aliases),
  `srs` (own SM-2 style scheduler), `progress` (SQLite `progress.db`, summary stats, row-unlock gating,
  JSON file export/import), `quiz` + `session` (Practice + Review-due sessions, choice/typed),
  `checker` (lenient readability checker via `fontdue` + normalized Chamfer distance, ignores stroke order),
  `dictionary` (shared SQLite + FTS5 schema for `dictionary.db`, auto-falls back to `content/starter_*.toml`,
  romaji/kana/kanji/English search via `wana_kana`), `settings` (incl. `show_reading`, `show_romaji`),
  `canvas`, `stroke`.
- `content/`: `starter_words.toml` (45 N5/work words) and `starter_sentences.toml` (21 polite sentences).
- `crates/app/ui`: sidebar app with **Home** (daily summary + quick actions), **Kana** (chart),
  **Words** (topic filter + reading/romaji toggles), **Sentences** (topic filter + reading/romaji toggles),
  **Dictionary** (live FTS5 search), **Practice** (SRS Review due + Kana quiz with row unlock),
  **Write** (pen canvas, target kana selector, ghost trace guide, lenient Check feedback),
  **Settings** (theme, accent, text size, high contrast, reading/romaji, progress JSON backup).
  Bundled font: Rounded M+ 1c (OFL).
- Verified on Linux only. **Never tested on Windows / with the XP-Pen yet.**

## Do next (in order)
1. Phase 6: Grammar rules (`crates/core/src/grammar.rs` — tokenizer + beginner rules for particles,
   conjugation, です/ます consistency) + Grammar page + Local AI GGUF import menu (file path / model config
   + prompt runner hook; actual `llama.cpp` Vulkan build can be feature-gated or tested on Windows PC).
2. Phase 1: `tools/data-builder` to download and populate full `dictionary.db` (JMdict, KANJIDIC2, KanjiVG,
   Tatoeba) using `Dictionary::create_schema` (check licenses, never commit raw data).
3. Phase 3 remaining: editable `content/*.toml` kana/survival lessons + audio (Kokoro or similar, female voice).
4. Later: Phase 7 Kanji (stroke animations via KanjiVG), Phase 8 work/study scenarios, Windows CI + installer,
   `THIRD_PARTY_LICENSES.md` and in-app Credits page (font license is in `crates/app/ui/fonts/OFL.txt`).
- Also pending whenever owner tests on Windows: verify XP-Pen drawing feel and canvas performance.

## Rules (short)
- Offline only. Must run on a clean Windows 10 LTSC (no WebView2, no language packs).
- Handwriting checker must be lenient (readable or not, ignore stroke order).
- Logic goes in `crates/core` with tests, UI in `crates/app/ui/*.slint`.
- Slint gotchas: do not name callbacks like enum keywords (`start`); give layouts explicit x/y/width/height
  to avoid binding loops; `ColorScheme` is built in, `Palette` is imported from `std-widgets.slint`.
- Before every commit run: `cargo clippy --workspace --all-targets -q && cargo test --workspace -q`
- Save tokens: do not poll/watch background builds or tests; wait for completion notification, and use `-q` so passing logs stay short.
- Update this file and the `PLAN.md` progress table when a phase moves. Keep commits small.

## Commands
```
cargo run -p learnkana          # run the app
cargo test --workspace -q       # tests
```
First Slint build takes about 5 minutes, later builds are fast.
