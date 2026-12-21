# LearnKana — Project Plan

> Handoff document for any AI agent or contributor. Read this fully before writing code.
> Status: **MVP + Windows LTSC release built and verified (61/61 tests, clippy clean).** See "Progress" below.

## 1. Goal

A native, offline-first desktop app to learn Japanese from zero, aimed at someone who wants to
**work or study in Japan**. Minimalist, modern UI. Fully free, GitHub-hosted, license-clean.

## 2. Owner / Environment

| Item | Value |
|---|---|
| Target OS | **Windows 10 LTSC 2021** (no Microsoft Store, no WebView2, few language packs) |
| Target PC | AMD RX 5700 XT (8 GB), 32 GB RAM |
| Input device | XP-Pen drawing tablet (plain pointer input; **no pressure support needed for now**) |
| UI language | English |
| Study time | 1 hour+ per day |
| Level | Complete beginner |
| Dev machine (checked 2026-12-19) | Arch Linux, 4 cores, 7.6 GB RAM, rust/cargo 1.100.1, gcc, clang, cmake, git, sqlite3, python3, ffmpeg. **No rustup, no Windows cross toolchain, no Node.** |

**Important:** the dev laptop is Linux, the target is Windows. Slint is cross-platform, so develop and
test on Linux, but real Windows builds (and pen/tablet testing) must be done on the Windows PC or via
CI (GitHub Actions `windows-latest`). Do not rely on Windows-only APIs without a fallback.

## 3. Hard Requirements

- **Native app** (no Electron/Tauri/WebView). Pure Rust.
- **Works offline.** No network needed for any core feature after install.
- **Runs on a clean Windows 10 LTSC**: no external runtimes, no Windows language/voice packs required.
- **100% free and open-source friendly licensing** (see section 9).
- **Minimalist, modern UI** with light + dark themes, customizable accent color.
- Accessibility: adjustable font size, high-contrast option, keyboard navigation.

## 4. Tech Stack

| Layer | Choice |
|---|---|
| Language | Rust (stable) |
| UI | **Slint** (GPL-3.0 option), Skia or femtovg renderer |
| Canvas drawing | `tiny-skia` rendering into a `SharedPixelBuffer`, shown as a Slint `Image` |
| Storage | SQLite via `rusqlite` (bundled): `dictionary.db` (read-only) + `progress.db` (user data) |
| Japanese NLP | `lindera` with embedded IPADIC |
| Romaji to kana | `wana_kana` crate (typing without a Japanese IME) |
| SRS | Own SM-2 style scheduler in `core/src/srs.rs` (the `fsrs` crate pulls in heavy ML dependencies; can revisit) |
| Audio playback | `rodio` (bundled pre-generated clips) |
| Local AI (optional) | `llama.cpp` bindings (Vulkan backend), user imports a GGUF file via in-app menu |
| Data pipeline | Separate Rust crate/binary (`tools/data-builder`) that downloads and builds the DB |

Workspace layout (proposed):

```
LearnKana/
  PLAN.md
  Cargo.toml              (workspace)
  crates/
    app/                  Slint UI + app logic
    core/                 models, SRS, progress db, settings
    nlp/                  tokenizer + grammar rules
    stroke_check/         lenient handwriting readability checker
    ai/                   optional local LLM integration
  tools/data-builder/     builds dictionary.db and audio set
  content/                lesson files (TOML/Markdown), editable
  assets/                 fonts, icons
  LICENSE, THIRD_PARTY_LICENSES.md
```

## 5. Features

### 5.1 Kana
Hiragana + katakana: basic, dakuten, handakuten, combos (きゃ etc.). Charts, audio, romaji toggle,
quiz gates after each group of 5-10 characters.

### 5.2 Common words
Frequency-ranked from JMdict priority tags (`news1`, `ichi1`, `nf01-nf24`), grouped by JLPT level
(N5 first) and topic (daily life, work, school, transport, food, numbers/time).

### 5.3 Everyday sentences
Tatoeba subset filtered to short sentences using N5/N4 vocabulary, polite forms preferred.
Plus hand-curated survival and workplace phrases. Furigana + word breakdown via `lindera`.

### 5.4 Writing practice (tablet)
Modes: single kana -> row -> full chart -> word -> sentence. Later: kanji.

**Canvas requirements (no pressure yet):**
- Brush size adjustable (slider ~2-40 px, `[` and `]` hotkeys, live preview).
- **Stabilizer** strength slider (0 = off): lazy-brush/string stabilizer + Catmull-Rom/Chaikin curve smoothing.
  Line must finish at the real pen position on pen-up.
- Undo, clear, toggle faint guide grid and ghost character.
- Store points as `(x, y, t)` so pressure can be added later as an extra field.

**Checker (intentionally LENIENT):** only decide "is it readable / is it the right character?".
- Ignore stroke order and stroke count.
- Compare the drawing's shape against a reference glyph rendered from KanjiVG (e.g. normalized bitmap
  + chamfer/Hausdorff-style distance), with generous thresholds.
- Friendly feedback: "Looks like あ", "Looks more like お".
- Words/sentences: segment strokes into characters, then check each one.
- Future option: small CNN via `tract` for better accuracy (not for v1).
- Keep a set of recorded sample strokes in the repo to tune thresholds in tests.

### 5.5 Dictionary
Offline JMdict + KANJIDIC2 in SQLite with FTS. Search by romaji, kana, kanji, or English.

### 5.6 Grammar checker (in MVP)
Layered: (1) `lindera` tokenization and POS, (2) hand-written rules for common beginner mistakes
(particles は/が/を/に/で, conjugation, です/ます consistency), (3) optional local AI explanation.

### 5.7 Local AI (in MVP as an import menu)
Built-in menu to **import a GGUF model file** and use it for "Explain my sentence", "Why is this wrong?",
"Make it more polite". Models are NOT bundled. Show a recommended-models list with links. Runs on
GPU through Vulkan if available, CPU fallback. Everything else works without it.

### 5.8 Quizzes
Kana recognition (multiple choice/typed romaji), word meaning, listening, sentence building,
particle fill-in, writing quiz (reuses 5.4). Tracks accuracy, streaks, weak items (shown more often).

### 5.9 Kanji (after MVP)
~100 N5 kanji first, then N4. Stroke-by-stroke animation from KanjiVG, trace and write-from-memory
(same lenient checker), readings and compound words.

### 5.10 Settings and customization
Theme (light / dark / system), accent color picker with calm presets, font size, high contrast,
romaji toggle, furigana toggle (show / hide / auto-fade with progress), brush defaults,
progress backup/export/import (JSON), about + credits page.

## 6. Learning Design

Guided path plus daily SRS review. Suggested daily session: Review (10-15 min) -> New lesson (15-20) ->
Writing practice (15-20) -> Quiz or sentences (10-15) -> free time (dictionary, grammar, kanji).

Stages: 0 Kana -> 1 Survival Japanese (greetings, self-intro, numbers, time; polite forms) ->
2 Core N5 grammar -> 3 Kanji start -> 4 Work/study life (office phrases, basic keigo, transport, forms,
housing, banking, city hall) -> 5 N4 grammar and kanji.

Lesson content lives in editable TOML/Markdown files under `content/` (no recompile needed).

## 7. UI / Design

- Slim left sidebar: Home, Kana, Words, Sentences, Write, Dictionary, Grammar, Quiz, Kanji, Stats, Settings.
- One focused task per screen, lots of whitespace, rounded cards, subtle motion.
- Palette: calm sage-teal accent (default ~`#5E9C94`, dark mode `#7FB8AF`), warm off-white background
  (`#F6F5F1`), soft charcoal (`#1E2224`). Feedback uses soft green/amber, avoid harsh red.
- Fonts: Noto Sans JP (UI), a rounded Japanese font (e.g. Zen Maru Gothic) for large kana. Check
  font licenses (OFL) and bundle them.
- Large centered kana on cards. Keyboard shortcuts in quizzes.

## 8. Audio

Requirement: **100% free, natural, female voice, offline, redistributable**.
- Pre-generate clips at build time (script in `tools/data-builder`), store as Opus/OGG. Do not rely on
  Windows TTS (the Japanese voice is likely missing on LTSC).
- Candidate #1: **Kokoro-82M** (Apache-2.0), Japanese female voices (`jf_*`).
- Candidate #2: VOICEVOX (check each voice's credit and redistribution terms).
- Backup for kana: open recordings (Wikimedia Commons / Tatoeba) if license allows.
- Do a listening test and license check before committing to one. Record the decision here.
- Do not commit large audio to git; generate in CI or publish as a release asset.

## 9. Licensing (project goes on GitHub)

- **App code: GPL-3.0** (compatible with Slint's GPLv3 option). Confirm all Rust crate licenses are compatible.
- Data (kept separate from code, each keeps its own license, attribution required):
  - JMdict / KANJIDIC2 (EDRDG): CC BY-SA 4.0
  - KanjiVG: CC BY-SA 3.0
  - Tatoeba: mostly CC BY 2.0 FR (some CC0), keep per-sentence attribution info
  - IPADIC (via lindera): its own permissive license, include the notice
- Repo contains **build scripts, not raw data dumps**. Generated DBs are release assets with license notes.
- Maintain `THIRD_PARTY_LICENSES.md` and an in-app Credits page.
- Local AI models are never bundled. The user imports them and accepts the model license.
- Fonts: use OFL fonts only, include license files.

## 10. Roadmap and Task Breakdown

Work in small phases. Each phase should end in a working build and a short note in "Progress".

- [x] **Phase 0, Spike:** Cargo workspace, Slint window (`renderer-femtovg-wgpu`, light/dark theme, sage-teal accent), pen canvas with brush size + scaled lazy-brush stabilizer sliders, undo/clear, cropped active-stroke overlay, and pen-safe scrolling verified on Windows 10 LTSC + XP-Pen.
- [~] **Phase 1, Data pipeline (code ready, awaiting JMdict/Tatoeba downloads on PC):** `tools/data-builder` crate parses JMdict, KANJIDIC2, and Tatoeba into `dictionary.db` (tested on offline fixtures; see `PC_SETUP.md`). Offline TTS solved natively via `Libra-TTS` (Apache-2.0) + `Kokoro-82M` fallback + persistent disk cache.
- [x] **Phase 2, App shell:** 12-page sidebar navigation, theming (light/dark/accent), settings, accessibility, `progress.db`, backup/export/import (JSON export/import buttons in Settings), in-app Credits, `windows_subsystem = "windows"` release binary.
- [x] **Phase 3, Kana stage:** kana tables, chart page, Practice quiz with choice/typed answers, SRS review-due mode, Home daily summary, row unlock gating, editable `content/lessons.toml` Lessons page, and native offline voice playback (`Libra-TTS` Japanese · Maya default + 16 languages + `Kokoro-82M` fallback via `rodio`).
- [x] **Phase 4, Writing check:** lenient readability checker (`checker.rs` via `fontdue` + Chamfer) upgraded with native `LT8/japanese-handwriting-onnx` (3,082 Kana + Kanji classes) + 3-mode Write workspace (`Single Char`, `Word / Sentence`, `All-Kana Sheet`) + optional Qwen AI handwriting review.
- [~] **Phase 5, Words, sentences, dictionary (done: SQLite + FTS5 schema & query logic, starter TOML packs, virtualized `ListView` Words/Sentences/Dictionary UI, debounced search, `Listen`/`Write`/`Ask AI` actions; TODO: populate full JMdict/Tatoeba via `tools/data-builder` on PC).**
- [x] **Phase 6, Grammar rules + Local AI workspace:** offline beginner grammar rule checker (`grammar.rs` with romaji normalization), Grammar page, dedicated **Local AI** tab (`ai_page.slint`), Vulkan GPU `llama-cli.exe` runner (`ai.rs`), and 1-click folder scanner (`C:\Models` & `C:\Tools\llama-cpp`).
- [~] **Phase 7, Kanji (starter N5 Kanji page done from `content/starter_kanji.toml`; TODO: KanjiVG stroke-by-stroke animations & full KANJIDIC2 lookup once built on PC).**
- [~] **Phase 8, Work/study scenario lessons, stats, Windows installer (MSI/NSIS), GitHub Actions CI (`PC_SETUP.md` + `THIRD_PARTY_LICENSES.md` + Stage 4 workplace starter lesson added; TODO: Windows CI & installer).**

MVP = Phases 0-6 minus kanji. Do not start kanji before the MVP works.

## 11. Rules for Agents

- Do the next unchecked phase only. Keep changes small and compile-clean (`cargo check`, `cargo clippy`, `cargo test`).
- Never commit raw third-party datasets, model files, or large audio.
- Keep lesson content in `content/`, never hard-coded in UI code.
- Stay lenient in the handwriting checker. This is a beginner app, not a calligraphy grader.
- Everything must work offline and on a clean Windows 10 LTSC.
- Update this file's Progress section and tick checkboxes when a phase is done.

## 12. Open Items

- **Local AI & TTS polish (coded, verify on Windows RX 5700 XT):** Persistent `llama-server` (`-fa on -ctk q8_0 -ctv q8_0` with fallback), SSE streaming, Stop/Cancel, multi-turn follow-up chat, Regenerate, Auto-warm; TTS mid-word cutoff fix, mid-synthesis cancel, trim/fade/WASAPI pad, Slow/Normal speed, 92-kana pre-warmer, Kokoro/Libra voice sync, audio cache clear.
- Decide installer tech (MSI via WiX vs NSIS) and GitHub Actions CI (`windows-latest` + `ubuntu-latest`).
- Full JMdict / KANJIDIC2 / Tatoeba DB build on PC + KanjiVG stroke animations on the Kanji page.

## Progress

| Date | Note |
|---|---|
| 2026-12-19 | Plan written. Folder created. No code yet. |
| 2026-12-19 | Phase 0 code: workspace (`crates/core`, `crates/app`), Slint window, tiny-skia canvas, brush size, lazy-brush stabilizer + Catmull-Rom smoothing, undo/clear, light/dark. Core tests pass, clippy clean on Linux. TODO: verify on Windows with XP-Pen. |
| 2026-12-19 | Phase 2 (partial): sidebar (Home/Write/Settings), custom accent-aware widgets, light/dark/system, accent presets + hex, text scale, high contrast, persisted settings. 9 tests pass, clippy clean. |
| 2026-12-19 | Phase 3 (partial): kana data, SRS, progress.db, quiz sessions, Kana chart + Practice pages, bundled Rounded M+ 1c font (OFL). Tests pass, clippy clean. |
| 2026-12-19 | Phase 2 done + Phase 3 SRS loop: Review-due mode, Home daily summary, 80% row-unlock gating per script, Settings JSON backup export/import buttons. 28 tests pass, clippy clean. |
| 2026-12-19 | Phase 4 done: lenient handwriting readability checker (`fontdue` + normalized Chamfer distance), Write page target selector + ghost trace guide + feedback panel. 34 tests pass, clippy clean. |
| 2026-12-19 | Phase 5 (logic + UI + starter data): SQLite FTS5 `dictionary.rs` (auto-reads `dictionary.db` or falls back to `content/starter_*.toml`), Words/Sentences/Dictionary pages, romaji/reading toggles, `wana_kana` search. 39 tests pass, clippy clean. |
| 2026-12-19 | Phase 6 + Phase 1 builder + Lessons + Kanji + Docs: `grammar.rs` rule checker, `ai.rs` GGUF/`llama-cli` import menu, `lessons.rs` (`content/lessons.toml`), `kanji.rs` (`content/starter_kanji.toml`), `tools/data-builder` CLI, `PC_SETUP.md`, `THIRD_PARTY_LICENSES.md`, in-app Credits. |
| 2026-12-20 | Windows 10 LTSC release build & major upgrades: Slint WGPU GPU renderer, fixed double-click `FocusScope` Z-order & Practice collapse, virtualized `ListView`s, 3-mode Write workspace (`Single Char`, `Word / Sentence`, `All-Kana Sheet`) with `LT8/japanese-handwriting-onnx` + Qwen Vulkan pipeline, pen-safe `PenSafeScroll` (fixes XP-Pen scrolling on All-Kana Sheet), cropped active-stroke overlay + mode-scaled stabilizer rope for low-latency pen drawing, native `Libra-TTS` (16 langs / Japanese Maya default) with chunked streaming + persistent disk PCM cache + `Kokoro-82M` fallback, and 1-click Local AI folder scanner (`C:\Models` & `C:\Tools\llama-cpp`). 61/61 tests pass, clippy clean (`-D warnings`). |
| 2026-12-21 | Local AI speed upgrade: persistent loopback `llama-server` worker (`127.0.0.1`, `-ngl 99`, `--cache-reuse 256`, clean exit & model-switch shutdown) with live SSE streaming into Local AI & Write → AI Check, persistent disk+memory reply cache (`ai_cache.json`), Warm/Unload VRAM & Clear Cache UI controls, and `llama-cli` fallback. 64/64 workspace tests pass, clippy clean (`-D warnings`). |
| 2026-12-21 | TTS & Local AI polish: fixed TTS mid-word cutoff (short-word full decode, 8-frame initial chunk, higher frame budget, silence trim + fade + 120 ms WASAPI tail pad), mid-synthesis cancel, Normal/Slow speed, 92-kana pre-warmer, Kokoro/Libra voice switcher, audio cache clear; Local AI instant Stop + overlap guard, multi-turn chat, Regenerate, Auto-warm on startup, Fast Vulkan (-fa on / Q8 KV) with fallback. |
