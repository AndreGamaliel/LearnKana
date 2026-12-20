# Third-Party Licenses & Attribution

LearnKana's own source code is licensed under the **GNU General Public License v3.0 or later**
([LICENSE](LICENSE)). Third-party libraries, fonts, datasets, and optional user-imported AI models
retain their own licenses and are **not** relicensed by LearnKana.

---

## Bundled Fonts

### Rounded M+ 1c
- **Files:** `crates/app/ui/fonts/MPLUSRounded1c-Regular.ttf`, `MPLUSRounded1c-Bold.ttf`
- **Copyright:** Copyright 2016 The M+ Project Authors
- **License:** SIL Open Font License 1.1
- **Full license text:** `crates/app/ui/fonts/OFL.txt`

---

## Rust Crates (Direct Dependencies)

| Crate | Purpose | License |
|---|---|---|
| [Slint](https://slint.dev) | Native GUI toolkit | GPL-3.0 (used under its GPLv3 license option) |
| [tiny-skia](https://github.com/linebender/tiny-skia) | 2D software rasterizer for writing canvas | BSD-3-Clause |
| [fontdue](https://github.com/mooman219/fontdue) | Font rasterizer for handwriting checker | MIT OR Apache-2.0 OR Zlib |
| [rusqlite](https://github.com/rusqlite/rusqlite) & SQLite | Embedded SQLite database | MIT (rusqlite) / Public Domain (SQLite) |
| [wana_kana](https://crates.io/crates/wana_kana) | Romaji ↔ kana conversion | MIT |
| [serde](https://serde.rs) & serde_json | Serialization for settings and backups | MIT OR Apache-2.0 |
| [toml](https://github.com/toml-rs/toml) | Parsing editable `content/*.toml` files | MIT OR Apache-2.0 |
| [dirs](https://github.com/soc/dirs-rs) | Platform config & data directory lookup | MIT OR Apache-2.0 |
| [rfd](https://github.com/PolyMeilex/rfd) | Native OS file picker dialogs (Local AI setup) | MIT |
| [ort](https://ort.pyke.io) | ONNX Runtime bindings for optional local Japanese handwriting OCR & TTS | MIT OR Apache-2.0 |
| [tokenizers](https://github.com/huggingface/tokenizers) | Fast Rust BPE tokenizer for Libra-TTS | Apache-2.0 |
| [rodio](https://github.com/RustAudio/rodio) | Cross-platform offline audio playback | MIT OR Apache-2.0 |
| [quick-xml](https://github.com/tafia/quick-xml) | Streaming XML parser in `tools/data-builder` | MIT |

Transitive crate dependencies are copyrighted by their respective authors. Run `cargo tree` or
`cargo metadata` for the complete dependency list.

---

## Optional External Datasets (Built Locally via `tools/data-builder`)

Raw dataset dumps and generated `dictionary.db` files are **not** committed to this repository.
When you generate `dictionary.db` locally or redistribute it, you must preserve these attributions:

- **JMdict & KANJIDIC2** — Electronic Dictionary Research and Development Group ([EDRDG](https://www.edrdg.org/)).
  Licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**.
  See https://www.edrdg.org/edrdg/licence.html
- **Tatoeba** — [tatoeba.org](https://tatoeba.org) contributors.
  Most sentences are licensed under **Creative Commons Attribution 2.0 France (CC BY 2.0 FR)** (some CC0).
- **KanjiVG** (planned for stroke animations) — Ulrich Apel and contributors ([kanjivg.tagaini.net](https://kanjivg.tagaini.net/)).
  Licensed under **Creative Commons Attribution-ShareAlike 3.0 (CC BY-SA 3.0)**.

---

## Optional Local AI Runtime & Models (User-Supplied)

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — MIT License (downloaded separately by the user).
- **GGUF Models** (e.g., Qwen2.5, Gemma) — Never bundled. Each model is governed by the license
  accepted by the user when downloading it from its authors.
- **[LT8/japanese-handwriting-onnx](https://huggingface.co/LT8/japanese-handwriting-onnx)** (optional user-downloaded handwriting OCR) — Never bundled. Trained on the AIST ETL Character Database; governed by the ETL Character Database Conditions of Use (`https://etlcdb.db.aist.go.jp/?lang=en`).
- **[Ekam/Libra-TTS](https://huggingface.co/Ekam/Libra-TTS)** (optional user-downloaded offline 16-language / 8-voice TTS, Japanese · Maya default) — Apache-2.0 License (never bundled).
- **[Kokoro-82M](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX)** (optional lightweight offline Japanese female TTS fallback) — Apache-2.0 License (never bundled).
