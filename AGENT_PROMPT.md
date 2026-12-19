# Agent Startup Prompt (Windows PC Handoff)

> **User instruction:** Read this file (`AGENT_PROMPT.md`), then check `NEXT.md` and `PC_SETUP.md` as needed, and walk me through setting up and continuing **LearnKana** on my Windows 10 LTSC PC.

## Context
- **Repo:** LearnKana — native, offline-first Japanese learning desktop app in Rust + Slint (GPL-3.0).
- **PC:** Windows 10 LTSC 2021, AMD RX 5700 XT (8 GB VRAM), 32 GB RAM, **XP-Pen** drawing tablet (no pressure required; uses brush size + lazy-brush stabilizer).
- **Goal:** Learn Japanese from zero to work or study in Japan.
- **Current status:** MVP code is complete and tested on Arch Linux (49 passing tests, clippy clean), including Home summary, Lessons, Kana, Words, Sentences, Dictionary (SQLite FTS5), Grammar rules + Local AI GGUF menu, Practice (SRS + row unlock), Write (lenient readability checker + ghost guide), Kanji starter, Settings + backups + Credits, and `tools/data-builder`.

## Step-by-Step Plan (Do One Step at a Time)

### Step 1 — Verify tools & build on Windows
1. Check if `git`, `rustc`/`cargo` (`stable-x86_64-pc-windows-msvc`), and Visual Studio C++ Build Tools are installed. If anything is missing, give exact install instructions (see `PC_SETUP.md` §1).
2. Run:
   ```powershell
   cargo test --workspace -q
   cargo run --release -p learnkana
   ```
3. Pause and let me test the app and XP-Pen drawing feel (offset, stabilizer, lag, font rendering, themes). Fix any Windows-specific bugs before moving on.

### Step 2 — Optional offline downloads (ask me which ones I want first)
Keep all downloaded data and models **outside the git repo** (e.g. `C:\LearnKanaData` and `C:\Models`):
- **Full Dictionary (`dictionary.db`):** Download JMdict (`JMdict_e.gz`), KANJIDIC2 (`kanjidic2.xml.gz`), and Tatoeba (`jpn_sentences.tsv`, `eng_sentences.tsv`, `links.csv`), extract them, and run `learnkana-data-builder` to output `%APPDATA%\LearnKana\dictionary.db` (see `PC_SETUP.md` §3).
- **Local AI Tutor (RX 5700 XT Vulkan):** Download the `llama.cpp` Windows Vulkan zip (`llama-cli.exe`) and `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (~4.7 GB, or 3B ~2.0 GB), then guide me to paste both paths into the **Grammar** tab and test it (see `PC_SETUP.md` §4).

### Step 3 — Continue coding (one feature at a time; ask me which to build next)
1. **Multi-character Write mode:** word & sentence writing with stroke segmentation in `crates/core/src/checker.rs` (stay lenient, ignore stroke order).
2. **More quiz types:** word-meaning quizzes, particle fill-in quizzes, and writing quizzes.
3. **Full Kanji & stroke animations:** read full KANJIDIC2 from `dictionary.db` + parse KanjiVG SVGs for stroke-by-stroke animation on the Kanji page.
4. **Offline female voice audio:** verify license & do a quick listening test (Kokoro-82M vs VOICEVOX) before generating clips and adding `rodio` playback.
5. **Packaging & CI:** `.github/workflows/ci.yml` (`windows-latest` + `ubuntu-latest`) and Windows MSI/NSIS installer.

## Strict Rules (Save Tokens & Keep Repo Clean)
- **Save tokens:** Do NOT poll or watch running builds/tests; wait for completion notifications, and always use `-q` (`cargo clippy --workspace --all-targets -q && cargo test --workspace -q`).
- **One task at a time:** Keep changes small, compile-clean, and verified before committing.
- **Offline & LTSC-safe:** Never depend on WebView2, Microsoft Store, or Windows Japanese language/voice packs.
- **GitHub hygiene:** Never commit raw datasets, `.db`, `.gguf`, or large audio files. Update `THIRD_PARTY_LICENSES.md` for any new crates/assets.
- **Keep handoff fresh:** Update `NEXT.md` and `PLAN.md` whenever a milestone lands.
