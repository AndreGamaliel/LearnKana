# NEXT.md: quick handoff (read this first, then only what you need)

Project: **LearnKana**, an offline native Japanese learning app (Rust + Slint). Owner builds on Windows 10 LTSC,
dev laptop is Arch Linux. Full detail is in `PLAN.md`, so open it only for the section you need.

## State (what exists)
- `crates/core` (tested, UI independent): `kana` (all 104 kana, grouped, typed-answer aliases), `srs` (own
  SM-2 style scheduler, no `fsrs` crate because it pulls in heavy ML deps), `progress` (SQLite `progress.db`,
  JSON export/import), `quiz` + `session` (multiple choice and typed kana quizzes), `settings`, `canvas`, `stroke`.
- `crates/app/ui`: sidebar app with pages Home, **Kana** (chart), **Practice** (quiz, saves SRS + stats),
  **Write** (pen canvas), **Settings** (theme, accent, text size, high contrast). Bundled font: Rounded M+ 1c (OFL).
- Verified on Linux only. **Never tested on Windows / with the XP-Pen yet.** Owner will build on Windows next.

## Do next (in order)
1. Owner: pull on Windows, `cargo run --release -p learnkana`, test pen feel, report problems.
2. Practice: use the SRS. Add a "Review due" mode (`Progress::due_items`) and a daily summary on Home.
   Add lesson gating (unlock the next kana row after a quiz is passed; store in `progress.meta`).
3. Backup UI: Settings buttons for export/import using `Progress::export_json` / `import_json`
   (needs a file dialog crate such as `rfd`, or a fixed path in the data dir).
4. Phase 4: lenient handwriting checker in `crates/core` (render reference glyph from the bundled font, compare
   shapes, ignore stroke order). Needs a font rasterizer crate (e.g. `fontdue` or `ab_glyph`).
5. Phase 1: `tools/data-builder` for JMdict, KANJIDIC2, KanjiVG, Tatoeba (check licenses, never commit raw data).
6. Later: audio (Kokoro or similar, female voice), grammar rules (`lindera`), local AI import menu, CI + installer,
   `THIRD_PARTY_LICENSES.md` and in-app credits page (font license is in `crates/app/ui/fonts/OFL.txt`).

## Rules (short)
- Offline only. Must run on a clean Windows 10 LTSC (no WebView2, no language packs).
- Handwriting checker must be lenient (readable or not, ignore stroke order).
- Logic goes in `crates/core` with tests, UI in `crates/app/ui/*.slint`.
- Slint gotchas: do not name callbacks like enum keywords (`start`); give layouts explicit x/y/width/height
  to avoid binding loops; `ColorScheme` is built in, `Palette` is imported from `std-widgets.slint`.
- Before every commit run: `cargo clippy --workspace --all-targets && cargo test --workspace`
- Update this file and the `PLAN.md` progress table when a phase moves. Keep commits small.

## Commands
```
cargo run -p learnkana          # run the app
cargo test --workspace          # tests
```
First Slint build takes about 5 minutes, later builds are fast.
