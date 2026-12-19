//! Optional offline Local AI integration (GGUF models via an external `llama-cli` binary).
//!
//! No model or runtime is bundled with LearnKana. The user points Settings/Grammar at
//! a downloaded `.gguf` model file and a `llama-cli` executable (e.g., official llama.cpp
//! Windows Vulkan release for AMD RX 5700 XT). Everything else works without it.

use std::{
    fs::File,
    io::Read,
    path::Path,
    process::Command,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AiTask {
    Explain,
    FixMistakes,
    MakePolite,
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
    };
    format!(
        "You are a concise, friendly Japanese tutor.\n\
         Task: {instruction}\n\
         Sentence: {sentence}\n\
         Answer in plain English (keep it short, under 120 words):"
    )
}

/// Run the local GGUF model via `llama-cli` (from `runner_path`, or `llama-cli` on PATH).
pub fn run_local_ai(
    model_path: &str,
    runner_path: &str,
    task: AiTask,
    sentence: &str,
) -> Result<String, String> {
    let sentence = sentence.trim();
    if sentence.is_empty() {
        return Err("Enter a Japanese sentence first.".into());
    }
    let model = model_path.trim();
    if model.is_empty() {
        return Err("No GGUF model configured yet. Set a .gguf file path below (see PC_SETUP.md).".into());
    }
    validate_gguf(Path::new(model))?;

    let runner = if runner_path.trim().is_empty() {
        "llama-cli"
    } else {
        runner_path.trim()
    };
    let prompt = build_prompt(task, sentence);

    let output = Command::new(runner)
        .args([
            "-m",
            model,
            "-p",
            &prompt,
            "-n",
            "220",
            "-ngl",
            "99",
            "--no-display-prompt",
            "--temp",
            "0.3",
        ])
        .output()
        .map_err(|e| {
            format!(
                "Could not launch '{runner}': {e}. Download llama.cpp Vulkan binaries (see PC_SETUP.md) and set the llama-cli path."
            )
        })?;

    if !output.status.success() {
        let err = String::from_utf8_lossy(&output.stderr);
        return Err(format!("llama-cli exited with error: {}", err.trim()));
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        Err("Model returned empty output.".into())
    } else {
        Ok(text)
    }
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
}
