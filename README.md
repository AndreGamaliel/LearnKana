# LearnKana

A native, offline-first desktop app for learning Japanese from zero, built in Rust.

LearnKana is aimed at beginners who want to **work or study in Japan**. It starts with hiragana and
katakana and grows into everyday words, sentences, grammar and kanji. A minimalist, modern interface
keeps the focus on learning.

> **Status: MVP code complete (Linux-verified, ready for Windows build & optional data/AI setup).**
> See [PC_SETUP.md](PC_SETUP.md) for Windows build steps, dataset downloads, and Local AI setup,
> and [PLAN.md](PLAN.md) for the roadmap.

## Goals

- **Native and offline.** No Electron or web view, and no internet needed for core features.
- **Runs on a clean Windows 10 LTSC.** No extra runtimes or language packs required.
- **Free and open source.** Code under GPL-3.0, with clearly attributed open data.
- **Minimalist and customizable.** Light and dark themes, accent color, font size, accessibility options.

## Planned features

| Area | Description |
|---|---|
| Kana | Hiragana and katakana charts, audio, quizzes |
| Common words | Frequency-ranked vocabulary grouped by JLPT level and topic |
| Sentences | Short everyday and workplace sentences with furigana and word breakdown |
| Writing practice | Write kana, words and sentences with a drawing tablet. A lenient checker tells you whether your writing is readable (stroke order is not enforced). |
| Dictionary | Built-in offline Japanese-English dictionary and kanji lookup |
| Grammar checker | Rule-based checks for common beginner mistakes, plus an optional local AI helper |
| Local AI (optional) | Import your own GGUF model from a menu to explain and correct your sentences, fully offline |
| Quizzes and SRS | Spaced-repetition reviews and several quiz types |
| Kanji | Stroke animations, tracing and compound words (after the MVP) |

## Current state

- Sidebar app shell (`Home`, `Lessons`, `Kana`, `Words`, `Sentences`, `Dictionary`, `Grammar`, `Practice`, `Write`, `Kanji`, `Settings`)
- Home daily summary (due cards, studied count, accuracy, unlocked rows)
- Editable guided **Lessons** (`content/lessons.toml`) covering Kana, Survival Japanese, N5 Grammar, and Workplace Japanese
- **Kana** charts (hiragana and katakana), quizzes (multiple choice or typed romaji), SRS review-due mode, and row-by-row unlock progression
- Offline **Common words**, **Everyday sentences**, and **Dictionary** (SQLite + FTS5 search by English, romaji, kana, or kanji), seeded with editable starter packs in `content/` and ready for a full `dictionary.db` built via `tools/data-builder`
- **Grammar & Local AI**: offline beginner rule checker (particles, conjugation, polite/casual consistency, romaji input) + built-in menu to import a user-supplied `.gguf` model via `llama-cli` (Vulkan/CPU)
- **Write**: drawing canvas with adjustable **brush size**, **stabilizer**, optional **ghost trace guide**, target kana selector, and a **lenient readability checker** (ignores stroke order)
- **Kanji**: starter JLPT N5 kanji reference (`content/starter_kanji.toml`)
- **Settings**: light/dark/system theme, accent color (presets or hex), text size, high contrast, reading/romaji toggles, JSON progress backup export/import, and in-app Credits
- Keyboard navigation (Tab, Space/Enter, arrow keys on sliders)

See [PC_SETUP.md](PC_SETUP.md) for Windows 10 LTSC setup, dataset building, and Local AI instructions,
and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full license notices.

Pen pressure is not supported yet (the XP-Pen works as a regular pointer).

## Building

Requirements: a recent stable Rust toolchain.

- **Linux:** a C toolchain plus the usual windowing libraries (fontconfig, freetype, wayland or X11,
  xkbcommon, mesa).
- **Windows 10/11:** Rust with the `stable-x86_64-pc-windows-msvc` toolchain and the Visual Studio
  Build Tools ("Desktop development with C++" workload).

```bash
git clone https://github.com/AndreGamaliel/LearnKana.git
cd LearnKana
cargo run --release -p learnkana
```

Run the tests with `cargo test --workspace`.

## Project layout

```
crates/core         Kana, SRS, progress DB, dictionary FTS5, handwriting checker, grammar, local AI
crates/app          Slint user interface and application entry point
tools/data-builder  Offline CLI to build dictionary.db from JMdict, KANJIDIC2, and Tatoeba
content/            Editable TOML lessons, starter words, sentences, and N5 kanji
PC_SETUP.md         Windows PC build prerequisites, dataset downloads, and Local AI setup
NEXT.md             Short handoff guide for continuing development
PLAN.md             Full plan, architecture, and roadmap
THIRD_PARTY_LICENSES.md  Detailed third-party credits and licenses
```

## License

LearnKana's source code is licensed under the **GNU General Public License v3.0 or later**.
See [LICENSE](LICENSE).

Third-party data and assets keep their own licenses and are **not** relicensed by this project.
Raw datasets, audio and AI models are not stored in this repository.

## Credits

### Used now

| Project | Use | License |
|---|---|---|
| [Slint](https://slint.dev) | Native UI toolkit | GPL-3.0 (used under its GPLv3 option) |
| [tiny-skia](https://github.com/linebender/tiny-skia) | Software rasterizer for the writing canvas | BSD-3-Clause |
| [fontdue](https://github.com/mooman219/fontdue) | Font glyph rasterizer for the handwriting checker | MIT or Apache-2.0 |
| [Rounded M+ 1c](https://fonts.google.com/specimen/M+PLUS+Rounded+1c) by the M+ FONTS Project | UI and kana font (bundled) | SIL Open Font License 1.1 |
| [rusqlite](https://github.com/rusqlite/rusqlite) / SQLite | Local progress database | MIT / public domain |
| [serde](https://serde.rs), serde_json, [toml](https://github.com/toml-rs/toml), [dirs](https://github.com/soc/dirs-rs) | Settings, starter content, and backups | MIT or Apache-2.0 |
| [wana_kana](https://crates.io/crates/wana_kana) | Romaji-to-kana search conversion | MIT |
| [quick-xml](https://github.com/tafia/quick-xml) | Streaming XML parser in `tools/data-builder` | MIT |

The crates these depend on are credited by their respective authors. Run `cargo tree` or see each
crate's metadata for the full list.

### Planned (not yet included)

These will be added, with full attribution in the app's Credits page and in `THIRD_PARTY_LICENSES.md`,
as each feature lands. Please check each project for its exact current terms.

| Resource | Planned use | License |
|---|---|---|
| [JMdict](https://www.edrdg.org/jmdict/j_jmdict.html) and [KANJIDIC2](https://www.edrdg.org/wiki/index.php/KANJIDIC_Project) by the [Electronic Dictionary Research and Development Group](https://www.edrdg.org/) | Dictionary, word frequency, kanji data | CC BY-SA 4.0 (EDRDG licence) |
| [KanjiVG](https://kanjivg.tagaini.net/) by Ulrich Apel and contributors | Character shapes and stroke animations | CC BY-SA 3.0 |
| [Tatoeba](https://tatoeba.org) | Example sentences and translations | Mostly CC BY 2.0 FR (some CC0) |
| [Lindera](https://github.com/lindera/lindera) and IPADIC | Japanese tokenization | MIT, IPADIC license |
| [fsrs-rs](https://github.com/open-spaced-repetition/fsrs-rs) | Spaced repetition scheduling | BSD-3-Clause |
| [rodio](https://github.com/RustAudio/rodio) | Audio playback | MIT or Apache-2.0 |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Candidate for generating female Japanese voice clips (a final choice is still pending a listening test and license review) | Apache-2.0 |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Running the optional local AI model | MIT |
| [Noto Sans JP](https://fonts.google.com/noto/specimen/Noto+Sans+JP) | Optional extra Japanese font | SIL Open Font License 1.1 |

AI models are never bundled. If you import one, its license is between you and the model's authors.

Many thanks to all the open-source and open-data communities that make a project like this possible.

## Contributing

The project is at a very early stage. Read [PLAN.md](PLAN.md) first, which also contains rules for
AI agents and contributors. Issues and suggestions are welcome.
