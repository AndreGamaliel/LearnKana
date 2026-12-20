//! Optional offline Local AI integration (GGUF models via an external `llama-cli` binary).
//!
//! No model or runtime is bundled with LearnKana. The user points Settings/Grammar at
//! a downloaded `.gguf` model file and a `llama-cli` executable (e.g., official llama.cpp
//! Windows Vulkan release for AMD RX 5700 XT). Everything else works without it.

use crate::{libra_tts, onnx_ocr, tts};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelOption {
    pub label: String,
    pub path: String,
}

#[derive(Clone, Debug, Default)]
pub struct ScannedModels {
    pub llms: Vec<ModelOption>,
    pub mmprojs: Vec<ModelOption>,
    pub ocr_models: Vec<ModelOption>,
    pub tts_models: Vec<ModelOption>,
    pub runners: Vec<ModelOption>,
}

/// Scan `models_dir` (default `C:\Models`) and `llama_dir` (default `C:\Tools\llama-cpp`)
/// for all available LLM GGUFs, Vision mmprojs, ONNX OCR models, TTS models, and llama.cpp runners.
pub fn scan_local_models(models_dir: &Path, llama_dir: &Path) -> ScannedModels {
    let mut out = ScannedModels::default();
    let mut seen_paths: std::collections::HashSet<String> = std::collections::HashSet::new();

    // Helper to scan a directory up to `depth` levels.
    fn collect_dirs_and_files(
        dir: &Path,
        depth: usize,
        dirs: &mut Vec<PathBuf>,
        files: &mut Vec<PathBuf>,
    ) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        dirs.push(dir.to_path_buf());
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                dirs.push(p.clone());
                if depth > 0 {
                    collect_dirs_and_files(&p, depth - 1, dirs, files);
                }
            } else if p.is_file() {
                files.push(p);
            }
        }
    }

    let mut dirs = Vec::new();
    let mut files = Vec::new();
    if models_dir.is_dir() {
        collect_dirs_and_files(models_dir, 2, &mut dirs, &mut files);
    }

    // 1. GGUF models (LLMs + Vision mmprojs)
    for f in &files {
        if !f
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            continue;
        }
        let Ok(bytes) = validate_gguf(f) else {
            continue;
        };
        let path_str = f.display().to_string();
        if !seen_paths.insert(path_str.clone()) {
            continue;
        }
        let stem = f
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let gb = bytes as f64 / 1_073_741_824.0;
        let label = format!("{stem} ({gb:.1} GB)");
        if stem.to_ascii_lowercase().contains("mmproj") {
            out.mmprojs.push(ModelOption {
                label,
                path: path_str,
            });
        } else {
            out.llms.push(ModelOption {
                label,
                path: path_str,
            });
        }
    }
    out.llms.sort_by_key(|m| {
        let l = m.label.to_ascii_lowercase();
        (!l.contains("qwen"), l)
    });
    out.mmprojs.sort_by(|a, b| a.label.cmp(&b.label));

    // 2. ONNX Handwriting OCR models (folders containing *.onnx + labels.json)
    for d in &dirs {
        if let Ok((onnx_file, _, _)) = onnx_ocr::resolve_onnx_files(d) {
            let path_str = onnx_file.display().to_string();
            if seen_paths.insert(path_str.clone()) {
                let folder = d
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("onnx-ocr");
                let fname = onnx_file
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("model.onnx");
                out.ocr_models.push(ModelOption {
                    label: format!("{folder} ({fname})"),
                    path: path_str,
                });
            }
        }
    }
    out.ocr_models.sort_by(|a, b| a.label.cmp(&b.label));

    // 3. TTS voice models (Libra-TTS folders + Kokoro-82M folders)
    for d in &dirs {
        if let Ok(resolved) = libra_tts::resolve_libra_dir(d) {
            let path_str = resolved.display().to_string();
            if seen_paths.insert(path_str.clone()) {
                out.tts_models.push(ModelOption {
                    label: "Libra-TTS (16 langs · Maya)".to_string(),
                    path: path_str,
                });
            }
            continue;
        }
        if let Ok((onnx_file, _, _)) = tts::resolve_tts_files(d) {
            let path_str = onnx_file.display().to_string();
            if seen_paths.insert(path_str.clone()) {
                out.tts_models.push(ModelOption {
                    label: "Kokoro-82M (Fast CPU)".to_string(),
                    path: path_str,
                });
            }
        }
    }
    // Sort Libra-TTS before Kokoro
    out.tts_models.sort_by_key(|m| {
        let l = m.label.to_ascii_lowercase();
        (!l.contains("libra"), l)
    });

    // 4. llama.cpp runners in llama_dir
    if llama_dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(llama_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                let lower = name.to_ascii_lowercase();
                let is_runner = matches!(
                    lower.as_str(),
                    "llama-cli.exe"
                        | "llama-cli"
                        | "llama-mtmd-cli.exe"
                        | "llama-mtmd-cli"
                        | "llama-completion.exe"
                        | "llama-completion"
                );
                if is_runner {
                    let path_str = p.display().to_string();
                    if seen_paths.insert(path_str.clone()) {
                        out.runners.push(ModelOption {
                            label: name,
                            path: path_str,
                        });
                    }
                }
            }
        }
    }
    out.runners.sort_by_key(|r| {
        let l = r.label.to_ascii_lowercase();
        let prio = if l.starts_with("llama-cli") {
            0
        } else if l.starts_with("llama-mtmd") {
            1
        } else {
            2
        };
        (prio, l)
    });

    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiTask {
    Explain,
    FixMistakes,
    MakePolite,
    AskFree,
    ReviewWriting,
    ExplainWord,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRecommendation {
    pub name: &'static str,
    pub size: &'static str,
    pub note: &'static str,
    pub url: &'static str,
}

pub fn recommended_models() -> &'static [ModelRecommendation] {
    &[
        ModelRecommendation {
            name: "Qwen2.5-7B-Instruct (Q4_K_M GGUF)",
            size: "~4.7 GB",
            note: "Strong Japanese grammar explanations; fits comfortably in 8 GB VRAM (RX 5700 XT).",
            url: "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF",
        },
        ModelRecommendation {
            name: "Qwen2.5-3B-Instruct (Q4_K_M GGUF)",
            size: "~2.0 GB",
            note: "Lighter download, very fast on GPU or CPU.",
            url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF",
        },
        ModelRecommendation {
            name: "llama.cpp Windows Vulkan binaries",
            size: "~50 MB",
            note: "Provides llama-cli.exe with AMD Vulkan GPU acceleration (no build required).",
            url: "https://github.com/ggml-org/llama.cpp/releases",
        },
    ]
}

/// Validate that `path` exists and starts with the 4-byte `GGUF` magic header.
pub fn validate_gguf(path: &Path) -> Result<u64, String> {
    if !path.exists() {
        return Err(format!("Model file not found: {}", path.display()));
    }
    let meta = std::fs::metadata(path).map_err(|e| format!("Cannot read file: {e}"))?;
    if !meta.is_file() {
        return Err("Selected path is not a file.".into());
    }
    let mut f = File::open(path).map_err(|e| format!("Cannot open file: {e}"))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)
        .map_err(|_| "File is too small to be a GGUF model.".to_string())?;
    if &magic != b"GGUF" {
        return Err("File does not have a valid GGUF header (expected a .gguf model).".into());
    }
    Ok(meta.len())
}

pub fn build_prompt(task: AiTask, sentence: &str) -> String {
    let instruction = match task {
        AiTask::Explain => {
            "Explain this Japanese sentence clearly for an English-speaking N5 beginner. \
             Break down each word/particle and give a natural English translation."
        }
        AiTask::FixMistakes => {
            "Check this Japanese sentence for grammar or particle mistakes for a beginner learning \
             polite Japanese. If there is a mistake, explain why simply and give a corrected version."
        }
        AiTask::MakePolite => {
            "Rewrite this Japanese sentence into natural polite Japanese suitable for work or study \
             in Japan (です/ます or simple keigo), and briefly explain what changed."
        }
        AiTask::AskFree => {
            "Answer this Japanese language learning question clearly and accurately for a beginner \
             studying to live, study, or work in Japan. Include simple Japanese examples with readings."
        }
        AiTask::ReviewWriting => {
            "Review the learner's Japanese handwriting practice using the OCR top-k probabilities \
             and/or image provided. Explain clearly: (1) what the recognized or target Japanese \
             word/sentence/kana means (with reading, grammar, and polite/workplace note if relevant), \
             (2) how well they drew each character (highlighting which characters are strong vs \
             which leaned toward a similar character in OCR top-3), and (3) 1-3 short, actionable \
             handwriting tips."
        }
        AiTask::ExplainWord => {
            "Explain this Japanese word, kanji, or phrase for a learner preparing to work or study \
             in Japan: core meaning, nuance/register, and 2 short natural example sentences with \
             readings and English translations."
        }
    };
    format!(
        "You are a concise, friendly Japanese tutor.\n\
         Task: {instruction}\n\
         Input: {sentence}\n\
         Answer in plain English (keep it clear, practical, and under 200 words):"
    )
}

/// Best-effort lookup of a `.gguf` model, `llama-cli` executable, and optional `mmproj*.gguf` Vision file.
pub fn auto_detect_paths() -> (Option<String>, Option<String>, Option<String>) {
    let mut model_dirs: Vec<PathBuf> = vec![PathBuf::from(r"C:\Models")];
    if let Some(home) = dirs::home_dir() {
        model_dirs.push(home.join("Models"));
        model_dirs.push(home.join("models"));
    }
    if let Some(dl) = dirs::download_dir() {
        model_dirs.push(dl);
    }

    let mut found_model: Option<String> = None;
    let mut found_mmproj: Option<String> = None;
    for dir in model_dirs {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut ggufs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    && validate_gguf(p).is_ok()
            })
            .collect();
        // Prefer Qwen models over other GGUFs in the same folder.
        ggufs.sort_by_key(|p| {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            (!name.contains("qwen"), name)
        });
        for p in ggufs {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.contains("mmproj") {
                if found_mmproj.is_none() {
                    found_mmproj = Some(p.display().to_string());
                }
            } else if found_model.is_none() {
                found_model = Some(p.display().to_string());
            }
        }
    }

    let runner_candidates = [
        r"C:\Tools\llama-cpp\llama-cli.exe",
        r"C:\Tools\llama.cpp\llama-cli.exe",
        r"C:\llama-cpp\llama-cli.exe",
        r"C:\Program Files\llama-cpp\llama-cli.exe",
    ];
    let found_runner = runner_candidates
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
        .map(|p| p.display().to_string());

    (found_model, found_runner, found_mmproj)
}

/// Resolve the multimodal Vision CLI (`llama-mtmd-cli`) next to `runner_path` if available.
fn resolve_vision_runner(runner_path: &str) -> String {
    let trimmed = runner_path.trim();
    if trimmed.is_empty() {
        return if cfg!(windows) {
            "llama-mtmd-cli.exe".to_string()
        } else {
            "llama-mtmd-cli".to_string()
        };
    }
    let p = Path::new(trimmed);
    let file_lower = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if file_lower.contains("mtmd") || file_lower.contains("llava") || file_lower.contains("qwen2vl")
    {
        return trimmed.to_string();
    }
    if let Some(parent) = p.parent() {
        for cand in ["llama-mtmd-cli.exe", "llama-mtmd-cli"] {
            let full = parent.join(cand);
            if full.is_file() {
                return full.display().to_string();
            }
        }
    }
    trimmed.to_string()
}

/// Run the local GGUF model via `llama-cli` (text-only) or `llama-mtmd-cli` (when `mmproj` + image are provided).
pub fn run_local_ai(
    model_path: &str,
    runner_path: &str,
    task: AiTask,
    sentence: &str,
) -> Result<String, String> {
    run_local_ai_with_image(model_path, runner_path, "", task, sentence, None)
}

pub fn run_local_ai_with_image(
    model_path: &str,
    runner_path: &str,
    mmproj_path: &str,
    task: AiTask,
    sentence: &str,
    image_path: Option<&Path>,
) -> Result<String, String> {
    let sentence = sentence.trim();
    if sentence.is_empty() && image_path.is_none() {
        return Err("Enter a Japanese sentence or draw on the canvas first.".into());
    }
    let model = model_path.trim();
    if model.is_empty() {
        return Err(
            "No GGUF model configured yet. Open the Local AI tab to select a .gguf model (see PC_SETUP.md)."
                .into(),
        );
    }
    validate_gguf(Path::new(model))?;

    let mmproj = mmproj_path.trim();
    let use_vision = !mmproj.is_empty() && image_path.is_some();
    if use_vision {
        validate_gguf(Path::new(mmproj))?;
    }

    let runner = if use_vision {
        resolve_vision_runner(runner_path)
    } else if runner_path.trim().is_empty() {
        "llama-cli".to_string()
    } else {
        runner_path.trim().to_string()
    };
    let prompt = build_prompt(task, sentence);

    let mut cmd = Command::new(&runner);
    cmd.stdin(Stdio::null());
    if use_vision {
        let img = image_path.unwrap().to_string_lossy().to_string();
        cmd.args([
            "-m",
            model,
            "--mmproj",
            mmproj,
            "--image",
            &img,
            "-p",
            &prompt,
            "-n",
            "300",
            "-c",
            "2048",
            "-ngl",
            "99",
            "--temp",
            "0.3",
        ]);
    } else {
        cmd.args([
            "-m",
            model,
            "-p",
            &prompt,
            "-n",
            "280",
            "-c",
            "2048",
            "-ngl",
            "99",
            "--single-turn",
            "--simple-io",
            "--reasoning",
            "off",
            "--no-display-prompt",
            "--log-disable",
            "--temp",
            "0.3",
        ]);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = cmd.output().map_err(|e| {
        format!(
            "Could not launch '{runner}': {e}. Download llama.cpp Vulkan binaries (see PC_SETUP.md) and set the path in the Local AI tab."
        )
    })?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("AI runner exited with error: {}", err.trim()));
    }
    let raw = String::from_utf8_lossy(&output.stdout);
    let text = clean_llama_output(&raw);
    if text.is_empty() {
        Err("Model returned empty output.".into())
    } else {
        Ok(text)
    }
}

/// Strip llama.cpp interactive banners, echoed `> prompt` lines, `[ Prompt: ... ]` stats,
/// `Exiting...`, and any `<think>...</think>` blocks from stdout.
pub fn clean_llama_output(raw: &str) -> String {
    let mut s = raw.replace("\r\n", "\n");

    // If llama-cli printed its interactive header, skip everything up through the echoed `> ...` prompt.
    if let Some(pos) = s.find("\n> ") {
        let after_gt = &s[pos + 1..];
        let mut lines = after_gt.lines().peekable();
        // Skip the `> ...` prompt line and any immediate prompt-echo lines belonging to our template.
        lines.next();
        while let Some(&line) = lines.peek() {
            let trimmed = line.trim();
            if trimmed.starts_with("Task:")
                || trimmed.starts_with("Input:")
                || trimmed.starts_with("Mode:")
                || trimmed.starts_with("Target")
                || trimmed.starts_with("Known meaning")
                || trimmed.starts_with("Recognized")
                || trimmed.starts_with("Summary:")
                || trimmed.starts_with("Readability")
                || trimmed.starts_with("Note:")
                || trimmed.starts_with("ONNX ")
                || trimmed.starts_with("Per-character")
                || trimmed.starts_with("All drawn")
                || trimmed.starts_with("Weak character")
                || trimmed.starts_with("Answer in plain English")
            {
                lines.next();
            } else {
                break;
            }
        }
        s = lines.collect::<Vec<_>>().join("\n");
    }

    // Strip any `<think>...</think>` block if a reasoning model emitted one.
    while let (Some(a), Some(b)) = (s.find("<think>"), s.find("</think>")) {
        if b >= a {
            s.replace_range(a..b + "</think>".len(), "");
        } else {
            break;
        }
    }

    // Strip trailing llama-cli performance footer (`[ Prompt: ... | Generation: ... ]` and `Exiting...`).
    let mut kept: Vec<&str> = Vec::new();
    for line in s.lines() {
        let t = line.trim();
        if t.starts_with("[ Prompt:") && t.contains("Generation:") {
            continue;
        }
        if t == "Exiting..." || t == "Loading model..." {
            continue;
        }
        kept.push(line);
    }
    kept.join("\n").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_gguf_header() {
        let dir = std::env::temp_dir().join(format!("learnkana-ai-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("tiny.gguf");
        let bad = dir.join("fake.gguf");
        std::fs::write(&good, b"GGUF\x03\x00\x00\x00test").unwrap();
        std::fs::write(&bad, b"NOT_GGUF").unwrap();

        assert!(validate_gguf(&good).is_ok());
        assert!(validate_gguf(&bad).is_err());
        assert!(validate_gguf(&dir.join("missing.gguf")).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn builds_prompts_and_handles_missing_config() {
        let p = build_prompt(AiTask::MakePolite, "水飲む");
        assert!(p.contains("水飲む") && p.contains("polite"));
        assert!(run_local_ai("", "", AiTask::Explain, "こんにちは").is_err());
        assert!(recommended_models().len() >= 3);
    }

    #[test]
    fn cleans_llama_cli_banner_and_think_tags() {
        let raw = "Loading model...\n\navailable commands:\n  /exit\n\n> You are a concise tutor.\nTask: Explain\nAnswer in plain English:\n<think>internal</think>\"Konnichiwa\" means hello.\n\n[ Prompt: 15.0 t/s | Generation: 20.0 t/s ]\n\nExiting...\n";
        assert_eq!(clean_llama_output(raw), "\"Konnichiwa\" means hello.");
    }

    #[test]
    fn scans_models_and_llama_folders() {
        let root = std::env::temp_dir().join(format!("learnkana-scan-{}", std::process::id()));
        let models = root.join("Models");
        let llama = root.join("llama-cpp");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::create_dir_all(&llama).unwrap();
        std::fs::write(models.join("Qwen3.5-4B.gguf"), b"GGUF\x03\x00\x00\x00data").unwrap();
        std::fs::write(models.join("mmproj-qwen.gguf"), b"GGUF\x03\x00\x00\x00proj").unwrap();
        std::fs::write(llama.join("llama-cli.exe"), b"MZ").unwrap();

        let scanned = scan_local_models(&models, &llama);
        assert_eq!(scanned.llms.len(), 1);
        assert_eq!(scanned.mmprojs.len(), 1);
        assert_eq!(scanned.runners.len(), 1);
        let _ = std::fs::remove_dir_all(root);
    }
}
