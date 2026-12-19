# NEXT.md: quick handoff (read this first, then only what you need)

Project: **LearnKana**, an offline native Japanese learning app (Rust + Slint). Owner builds on Windows 10 LTSC,
dev laptop is Arch Linux. Full detail is in `PLAN.md`, so open it only for the section you need.

## State
- Phase 0 (canvas) and Phase 2 (app shell: sidebar, themes, accent, settings) are coded.
  Phase 0 is still **unverified on Windows / XP-Pen**.
- Settings persist to `settings.json` in the OS config dir. `progress.db` (SQLite) does **not** exist yet.

## Do next (in order)
1. Phase 1: `tools/data-builder` crate. Build `dictionary.db` from JMdict, KANJIDIC2, KanjiVG and a Tatoeba
   subset. Never commit raw data. Check each license first. Credit it in `README.md`.
2. Phase 3: kana lessons, SRS (`fsrs`), quizzes. Content goes in `content/*.toml`, not in UI code.
3. Phase 4 and later: see the `PLAN.md` roadmap.

## Rules (short)
- Offline only. Must run on a clean Windows 10 LTSC (no WebView2, no language packs).
- Handwriting checker must be lenient (readable or not, ignore stroke order).
- Keep logic in `crates/core` (testable), UI in `crates/app/ui/*.slint`.
- Before every commit run: `cargo clippy --workspace --all-targets && cargo test --workspace`
- Update `PLAN.md` progress and the "State" section above when a phase is done.
- Keep answers and commits small. Do one phase at a time.

## Commands
```
cargo run -p learnkana          # run the app
cargo test --workspace          # tests
```
First Slint build takes about 5 minutes, later builds are fast.
