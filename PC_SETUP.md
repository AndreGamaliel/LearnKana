# Windows PC Setup & Downloads Guide (`PC_SETUP.md`)

Everything you (or an AI agent on your Windows 10 LTSC PC) need to build LearnKana, test the
XP-Pen tablet, optionally download the full offline datasets, and optionally enable the local AI
tutor on your AMD RX 5700 XT (8 GB VRAM, 32 GB RAM).

---

## 1. Required Build Tools (Windows 10 LTSC 2021)

### Agent Pre-flight Check (run in PowerShell first)
```powershell
git --version
rustc --version
cargo --version
rustup target list --installed
# Check for MSVC C++ linker (Visual Studio Build Tools)
& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
# Optional: check Vulkan runtime (for RX 5700 XT Local AI via llama.cpp)
if (Get-Command vulkaninfo -ErrorAction SilentlyContinue) { "Vulkan OK" } else { "Vulkan CLI not in PATH (AMD Adrenalin driver still provides vulkan-1.dll)" }
```

### Install Anything Missing (LTSC-safe — no Microsoft Store / `winget` required)

1. **Git for Windows** (if `git` is missing):
   - https://git-scm.com/download/win
2. **Visual Studio Build Tools 2022** (if `vswhere` returns empty):
   - https://visualstudio.microsoft.com/visual-cpp-build-tools/
   - Select the **"Desktop development with C++"** workload (`Microsoft.VisualStudio.Workload.VCTools` — includes MSVC C++ compiler + Windows 10/11 SDK).
   - CLI silent install option (if agent downloads `vs_buildtools.exe`):
     ```powershell
     .\vs_buildtools.exe --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
     ```
3. **Rust (`rustup`, MSVC toolchain)** (if `rustc`/`cargo` is missing):
   - https://rustup.rs/ (download `rustup-init.exe`)
   - Choose the default `stable-x86_64-pc-windows-msvc` toolchain.
   - Restart the terminal after install so `%USERPROFILE%\.cargo\bin` is in `PATH`.
4. **Disk & RAM:** ~3–4 GB free for Rust `target/` build cache (+ ~5 GB if downloading a 7B GGUF model + ~200 MB if building full `dictionary.db`).

> You do **not** need WebView2, Microsoft Store, `winget`, Windows Japanese TTS/Ink language packs,
> Node.js, CMake, or the Vulkan SDK just to build and run LearnKana.

---

## 2. Clone, Build & Run LearnKana

```powershell
git clone https://github.com/AndreGamaliel/LearnKana.git
cd LearnKana
cargo test --workspace -q
cargo run --release -p learnkana
```

First build takes ~5 minutes (compiling Slint). Subsequent builds take a few seconds.

### XP-Pen Verification Checklist
- Open **Write**, draw at Stabilizer `0%` vs `40–70%`, test `[` / `]` brush sizing, `Ctrl+Z` undo,
  **Ghost trace guide**, and **Check** (`Enter`).
- Confirm there is no cursor offset and no lag when drawing many strokes. (If lag appears on dense
  ink, ask the agent to switch `crates/core/src/canvas.rs` to incremental stroke blitting.)

---

## 3. Optional: Build the Full Offline Dictionary (`dictionary.db`)

LearnKana works immediately with its built-in starter pack (`content/starter_*.toml`). To upgrade
to the full offline dictionary (~200k JMdict entries + KANJIDIC2 + Tatoeba sentences):

### 3.1 Download & extract the official datasets (do NOT commit these to git)

Create a temporary folder outside the repo, e.g. `C:\LearnKanaData`:

| Dataset | Official URL | License |
|---|---|---|
| **JMdict (English)** | https://www.edrdg.org/jmdict/j_jmdict.html (download `JMdict_e.gz`, extract to `JMdict_e`) | CC BY-SA 4.0 (EDRDG) |
| **KANJIDIC2** | https://www.edrdg.org/wiki/index.php/KANJIDIC_Project (download `kanjidic2.xml.gz`, extract to `kanjidic2.xml`) | CC BY-SA 4.0 (EDRDG) |
| **Tatoeba sentences & links** | https://tatoeba.org/en/downloads (`jpn_sentences.tsv.bz2`, `eng_sentences.tsv.bz2`, `links.tar.bz2`, extract all) | CC BY 2.0 FR |
| **KanjiVG (for future stroke animations)** | https://github.com/KanjiVG/kanjivg/releases | CC BY-SA 3.0 |

### 3.2 Run `learnkana-data-builder`

```powershell
cargo run --release -p learnkana-data-builder -- `
  --jmdict C:\LearnKanaData\JMdict_e `
  --kanjidic C:\LearnKanaData\kanjidic2.xml `
  --tatoeba-jpn C:\LearnKanaData\jpn_sentences.tsv `
  --tatoeba-eng C:\LearnKanaData\eng_sentences.tsv `
  --tatoeba-links C:\LearnKanaData\links.csv `
  --max-sentences 5000 `
  --out "$env:APPDATA\LearnKana\dictionary.db"
```

Restart LearnKana — it automatically detects `%APPDATA%\LearnKana\dictionary.db` and switches from
the starter pack to the full offline database.

> Note: Check the exact data folder path shown in **Settings → Progress backup** (on Windows,
> `dirs::data_dir()` maps to `%APPDATA%\LearnKana`). Place `dictionary.db` in that same folder.

---

## 4. Optional: Set Up Local AI Tutor (AMD RX 5700 XT · Vulkan)

LearnKana never bundles AI models or binaries. It runs any `.gguf` model via `llama-cli.exe` with
Vulkan GPU offloading (`-ngl 99`).

1. **Download `llama.cpp` Windows Vulkan prebuilt release** (~50 MB, no build required):
   - https://github.com/ggml-org/llama.cpp/releases
   - Pick the `llama-*-bin-win-vulkan-x64.zip` archive and extract to e.g. `C:\Tools\llama-cpp\`.
   - Ensure your AMD Adrenalin drivers are up to date (Vulkan runtime is included).
2. **Download one GGUF model** (pick one and save to e.g. `C:\Models\`):
   - **Recommended (8 GB VRAM — RX 5700 XT):** `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (~4.7 GB)
     https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF
   - **Lighter / faster:** `Qwen2.5-3B-Instruct-Q4_K_M.gguf` (~2.0 GB)
     https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF
3. **Configure inside LearnKana:**
   - Open the **Grammar** tab → scroll to **Local AI Tutor**.
   - Paste the `.gguf` path and `C:\Tools\llama-cpp\llama-cli.exe` → click **Validate & Save model**.
   - Type any sentence and click **Explain sentence**, **Why is this wrong?**, or **Make polite (work)**.

---

## 5. Optional (Future): Female Japanese Audio Clips (Offline)

Windows 10 LTSC usually lacks the built-in `ja-JP` TTS voice, so audio clips are planned as
pre-generated offline OGG/Opus files (not committed to git):

- **Candidate #1 (Apache-2.0):** **Kokoro-82M** (`jf_*` Japanese female voices)
  https://huggingface.co/hexgrad/Kokoro-82M
  - Requires Python 3.10–3.12 in a virtualenv + `kokoro` / `onnxruntime` + `ffmpeg`.
- **Candidate #2:** **VOICEVOX** (free; verify individual voice character credit/redistribution terms before sharing).
- Playback in Rust will use `rodio` (MIT/Apache-2.0) once the voice is chosen.

---

## 6. Optional: Windows Installer & GitHub Actions CI

- **Installer:** WiX Toolset (`.msi`) or NSIS (`.exe`) packaging `target\release\learnkana.exe`,
  `LICENSE`, and `THIRD_PARTY_LICENSES.md`.
- **CI:** A `.github/workflows/ci.yml` running `cargo clippy`, `cargo test`, and `cargo build --release`
  on `windows-latest` and `ubuntu-latest`.

---

## 7. Quick Prompt to Hand Off to an Agent on Your PC

If you open this repo with an AI agent on your Windows PC, you can paste:

> Read `NEXT.md` and `PC_SETUP.md`. Help me:
> 1) Build and run LearnKana on Windows (`cargo run --release -p learnkana`).
> 2) Download JMdict, KANJIDIC2, and Tatoeba into `C:\LearnKanaData` and run `learnkana-data-builder` to create `dictionary.db` in my LearnKana data folder.
> 3) Download the Windows Vulkan `llama.cpp` release and `Qwen2.5-7B-Instruct-Q4_K_M.gguf` for my RX 5700 XT so I can use the Grammar Local AI Tutor.
