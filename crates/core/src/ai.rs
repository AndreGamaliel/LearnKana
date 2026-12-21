//! Optional offline Local AI integration (GGUF models via `llama-server` + `llama-cli` fallback).
//!
//! No model or runtime is bundled with LearnKana. When `llama-server` is available (next to
//! `llama-cli` in `C:\Tools\llama-cpp` or on PATH), LearnKana keeps a single loopback-only
//! (`127.0.0.1`) worker alive so the GGUF stays warm in GPU VRAM across prompts instead of
//! cold-reloading 4+ GB on every click, streams tokens live via SSE, and caches repeated
//! text replies to disk (`ai_cache.json`) for instant replay.

use crate::{libra_tts, onnx_ocr, tts};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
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
    out.tts_models.sort_by_key(|m| {
        let l = m.label.to_ascii_lowercase();
        (!l.contains("libra"), l)
    });

    // 4. llama.cpp runners in llama_dir (prefer llama-server for persistent VRAM warm-up)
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
                    "llama-server.exe"
                        | "llama-server"
                        | "llama-cli.exe"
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
        let prio = if l.starts_with("llama-server") {
            0
        } else if l.starts_with("llama-cli") {
            1
        } else if l.starts_with("llama-mtmd") {
            2
        } else {
            3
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

impl AiTask {
    pub fn key(self) -> &'static str {
        match self {
            AiTask::Explain => "explain",
            AiTask::FixMistakes => "fix",
            AiTask::MakePolite => "polite",
            AiTask::AskFree => "ask",
            AiTask::ReviewWriting => "write",
            AiTask::ExplainWord => "word",
        }
    }

    pub fn max_tokens(self) -> u32 {
        match self {
            AiTask::ReviewWriting => 220,
            AiTask::ExplainWord => 220,
            AiTask::Explain | AiTask::FixMistakes | AiTask::MakePolite => 240,
            AiTask::AskFree => 300,
        }
    }

    pub fn instruction(self) -> &'static str {
        match self {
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
        }
    }
}

const SYSTEM_PROMPT: &str = "You are a concise, friendly Japanese tutor helping an English-speaking beginner prepare to live, study, or work in Japan. Answer in plain English, keep replies clear, practical, and under 200 words, and include kana readings for kanji.";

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
            note: "Provides llama-server.exe & llama-cli.exe with AMD Vulkan GPU acceleration (no build required).",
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
    format!(
        "You are a concise, friendly Japanese tutor.\n\
         Task: {}\n\
         Input: {sentence}\n\
         Answer in plain English (keep it clear, practical, and under 200 words):",
        task.instruction()
    )
}

fn build_user_message(task: AiTask, sentence: &str) -> String {
    format!("Task: {}\n\nInput:\n{sentence}", task.instruction())
}

/// Best-effort lookup of a `.gguf` model, `llama-server`/`llama-cli` executable, and optional `mmproj*.gguf`.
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
        r"C:\Tools\llama-cpp\llama-server.exe",
        r"C:\Tools\llama-cpp\llama-cli.exe",
        r"C:\Tools\llama.cpp\llama-server.exe",
        r"C:\Tools\llama.cpp\llama-cli.exe",
        r"C:\llama-cpp\llama-server.exe",
        r"C:\llama-cpp\llama-cli.exe",
        r"C:\Program Files\llama-cpp\llama-server.exe",
        r"C:\Program Files\llama-cpp\llama-cli.exe",
    ];
    let found_runner = runner_candidates
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
        .map(|p| p.display().to_string());

    (found_model, found_runner, found_mmproj)
}

/// Resolve `llama-server` executable if present next to `runner_path` or in standard directories.
pub fn resolve_server_runner(runner_path: &str) -> Option<String> {
    let trimmed = runner_path.trim();
    if !trimmed.is_empty() {
        let p = Path::new(trimmed);
        let lower = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if (lower == "llama-server.exe" || lower == "llama-server") && p.is_file() {
            return Some(trimmed.to_string());
        }
        if let Some(parent) = p.parent() {
            for cand in ["llama-server.exe", "llama-server"] {
                let full = parent.join(cand);
                if full.is_file() {
                    return Some(full.display().to_string());
                }
            }
        }
    }
    for cand in [
        r"C:\Tools\llama-cpp\llama-server.exe",
        r"C:\Tools\llama.cpp\llama-server.exe",
        r"C:\llama-cpp\llama-server.exe",
        r"C:\Program Files\llama-cpp\llama-server.exe",
    ] {
        if Path::new(cand).is_file() {
            return Some(cand.to_string());
        }
    }
    // Check PATH by probing `llama-server --version` only if runner_path was empty.
    if trimmed.is_empty() {
        let bin = if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        let mut cmd = Command::new(bin);
        cmd.arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if cmd.status().is_ok_and(|s| s.success()) {
            return Some(bin.to_string());
        }
    }
    None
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

/// Resolve the CLI runner (`llama-cli`) next to `runner_path` if `runner_path` points to `llama-server`.
fn resolve_cli_runner(runner_path: &str) -> String {
    let trimmed = runner_path.trim();
    if trimmed.is_empty() {
        return if cfg!(windows) {
            "llama-cli.exe".to_string()
        } else {
            "llama-cli".to_string()
        };
    }
    let p = Path::new(trimmed);
    let lower = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.starts_with("llama-server") {
        if let Some(parent) = p.parent() {
            for cand in ["llama-cli.exe", "llama-cli"] {
                let full = parent.join(cand);
                if full.is_file() {
                    return full.display().to_string();
                }
            }
        }
    }
    trimmed.to_string()
}

// ============================================================================
// Persistent disk + in-memory reply cache (`ai_cache.json`)
// ============================================================================

const MAX_CACHE_ENTRIES: usize = 300;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CachedReply {
    reply: String,
    updated_at: u64,
}

#[derive(Default, Serialize, Deserialize)]
struct AiCacheStore {
    entries: HashMap<String, CachedReply>,
}

pub struct AiCache {
    path: Option<PathBuf>,
    store: AiCacheStore,
}

impl AiCache {
    pub fn open(path: Option<PathBuf>) -> Self {
        let store = path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<AiCacheStore>(&s).ok())
            .unwrap_or_default();
        Self { path, store }
    }

    pub fn make_key(model_path: &str, task: AiTask, input: &str) -> String {
        let model_name = Path::new(model_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(model_path);
        format!("{model_name}|{}|{}", task.key(), input.trim())
    }

    pub fn get(&self, key: &str) -> Option<String> {
        self.store.entries.get(key).map(|e| e.reply.clone())
    }

    pub fn put(&mut self, key: String, reply: String) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        self.store
            .entries
            .insert(key, CachedReply { reply, updated_at: now });
        // Evict oldest entries if over the cap.
        while self.store.entries.len() > MAX_CACHE_ENTRIES {
            if let Some(oldest_key) = self
                .store
                .entries
                .iter()
                .min_by_key(|(_, v)| v.updated_at)
                .map(|(k, _)| k.clone())
            {
                self.store.entries.remove(&oldest_key);
            } else {
                break;
            }
        }
        self.persist();
    }

    pub fn len(&self) -> usize {
        self.store.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.entries.is_empty()
    }

    pub fn clear(&mut self) -> Result<(), String> {
        self.store.entries.clear();
        if let Some(p) = &self.path {
            if p.exists() {
                std::fs::remove_file(p).map_err(|e| format!("Failed to remove cache file: {e}"))?;
            }
        }
        Ok(())
    }

    fn persist(&self) {
        let Some(path) = &self.path else { return };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.store) {
            let tmp = path.with_extension("json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, path);
            }
        }
    }
}

fn global_cache() -> &'static Mutex<AiCache> {
    static CACHE: OnceLock<Mutex<AiCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let path = dirs::data_dir().map(|d| d.join("LearnKana").join("ai_cache.json"));
        Mutex::new(AiCache::open(path))
    })
}

/// Number of cached AI tutor replies currently stored.
pub fn cache_count() -> usize {
    global_cache().lock().map(|c| c.len()).unwrap_or(0)
}

/// Clear all cached AI tutor replies from memory and disk.
pub fn clear_cache() -> Result<(), String> {
    global_cache()
        .lock()
        .map_err(|_| "AI cache lock poisoned".to_string())?
        .clear()
}

// ============================================================================
// Persistent loopback `llama-server` worker (`127.0.0.1`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct ServerConfig {
    server_bin: String,
    model_path: String,
    mmproj_path: String,
    fast_vulkan: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerStatus {
    pub running: bool,
    pub model_name: String,
    pub port: u16,
}

struct LlamaServerManager {
    child: Option<Child>,
    port: u16,
    config: Option<ServerConfig>,
    last_stderr: Arc<Mutex<String>>,
}

impl LlamaServerManager {
    fn new() -> Self {
        Self {
            child: None,
            port: 0,
            config: None,
            last_stderr: Arc::new(Mutex::new(String::new())),
        }
    }

    fn is_alive(&mut self) -> bool {
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(None) => return true,
                _ => {
                    self.child = None;
                    self.config = None;
                    self.port = 0;
                }
            }
        }
        false
    }

    fn status(&mut self) -> ServerStatus {
        let running = self.is_alive();
        let model_name = if running {
            self.config
                .as_ref()
                .and_then(|c| Path::new(&c.model_path).file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string()
        } else {
            String::new()
        };
        ServerStatus {
            running,
            model_name,
            port: if running { self.port } else { 0 },
        }
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.config = None;
        self.port = 0;
    }

    fn ensure_running(
        &mut self,
        cfg: &ServerConfig,
        on_status: &mut dyn FnMut(&str),
    ) -> Result<u16, String> {
        if self.is_alive() && self.config.as_ref() == Some(cfg) {
            return Ok(self.port);
        }

        self.stop();
        on_status("Loading model into GPU VRAM (first request only — stays warm afterward)...");

        // Try tuned Vulkan flags first (-fa on, KV quant q8_0, --cache-reuse 256); gracefully fall back
        // if an older llama-server binary does not support one of those flags.
        let attempts: &[(bool, bool)] = if cfg.fast_vulkan {
            &[(true, true), (true, false), (false, false)]
        } else {
            &[(true, false), (false, false)]
        };
        let mut last_err = String::new();
        for &(use_cache_reuse, use_fast_vk) in attempts {
            match self.spawn_and_wait(cfg, use_cache_reuse, use_fast_vk) {
                Ok(port) => return Ok(port),
                Err(e) => {
                    let is_flag_err = e.contains("unknown")
                        || e.contains("invalid argument")
                        || e.contains("unrecognized")
                        || e.contains("cache-reuse")
                        || e.contains("flash-attn")
                        || e.contains("ctk");
                    last_err = e;
                    if !is_flag_err {
                        break;
                    }
                }
            }
        }
        Err(last_err)
    }

    fn spawn_and_wait(
        &mut self,
        cfg: &ServerConfig,
        use_cache_reuse: bool,
        use_fast_vulkan: bool,
    ) -> Result<u16, String> {
        let port = pick_free_loopback_port()?;
        let stderr_buf = Arc::new(Mutex::new(String::new()));
        self.last_stderr = stderr_buf.clone();

        let mut cmd = Command::new(&cfg.server_bin);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .args([
                "-m",
                &cfg.model_path,
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "-c",
                "2048",
                "-ngl",
                "99",
            ]);
        if use_cache_reuse {
            cmd.args(["--cache-reuse", "256"]);
        }
        if use_fast_vulkan {
            cmd.args(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]);
        }
        if !cfg.mmproj_path.is_empty() {
            cmd.args(["--mmproj", &cfg.mmproj_path]);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Could not start '{}': {e}", cfg.server_bin))?;

        // Drain stderr continuously on a tiny helper thread so the server never blocks on a full pipe.
        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stderr);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        break;
                    }
                    if let Ok(mut buf) = stderr_buf.lock() {
                        if buf.len() > 8192 {
                            let drain_to = buf.len() - 4096;
                            buf.drain(..drain_to);
                        }
                        buf.push_str(&line);
                    }
                    line.clear();
                }
            });
        }

        self.child = Some(child);
        self.port = port;
        self.config = Some(cfg.clone());

        // Wait up to 90 seconds for `/health` to return HTTP 200 (model loaded in VRAM).
        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            if let Some(child) = self.child.as_mut() {
                if let Ok(Some(status)) = child.try_wait() {
                    let err_tail = self
                        .last_stderr
                        .lock()
                        .map(|s| s.trim().to_string())
                        .unwrap_or_default();
                    self.child = None;
                    self.config = None;
                    self.port = 0;
                    let snippet = last_lines(&err_tail, 6);
                    return Err(format!(
                        "llama-server exited early ({status}). {}",
                        if snippet.is_empty() {
                            "Check model & Vulkan drivers."
                        } else {
                            &snippet
                        }
                    ));
                }
            }
            if check_server_health(port) {
                return Ok(port);
            }
            std::thread::sleep(Duration::from_millis(200));
        }

        self.stop();
        Err("Timed out waiting for llama-server to finish loading the model.".into())
    }
}

impl Drop for LlamaServerManager {
    fn drop(&mut self) {
        self.stop();
    }
}

fn global_server() -> &'static Mutex<LlamaServerManager> {
    static MGR: OnceLock<Mutex<LlamaServerManager>> = OnceLock::new();
    MGR.get_or_init(|| Mutex::new(LlamaServerManager::new()))
}

/// Inspect whether the persistent `llama-server` worker is currently warm in VRAM.
pub fn server_status() -> ServerStatus {
    global_server()
        .lock()
        .map(|mut m| m.status())
        .unwrap_or(ServerStatus {
            running: false,
            model_name: String::new(),
            port: 0,
        })
}

/// Stop the background `llama-server` worker and free GPU VRAM (also call on app exit).
pub fn shutdown_server() {
    if let Ok(mut mgr) = global_server().lock() {
        mgr.stop();
    }
}

/// Explicitly pre-load the configured GGUF (and optional mmproj) into VRAM so the first prompt is instant.
pub fn warm_up_server(
    model_path: &str,
    runner_path: &str,
    mmproj_path: &str,
    fast_vulkan: bool,
) -> Result<ServerStatus, String> {
    let model = model_path.trim();
    if model.is_empty() {
        return Err("Select a .gguf model first.".into());
    }
    validate_gguf(Path::new(model))?;
    let mmproj = mmproj_path.trim();
    if !mmproj.is_empty() {
        validate_gguf(Path::new(mmproj))?;
    }
    let server_bin = resolve_server_runner(runner_path).ok_or_else(|| {
        "llama-server was not found next to your runner. Download llama.cpp Vulkan binaries (includes llama-server.exe)."
            .to_string()
    })?;
    let cfg = ServerConfig {
        server_bin,
        model_path: model.to_string(),
        mmproj_path: mmproj.to_string(),
        fast_vulkan,
    };
    let mut mgr = global_server()
        .lock()
        .map_err(|_| "AI server lock poisoned".to_string())?;
    let mut noop = |_: &str| {};
    mgr.ensure_running(&cfg, &mut noop)?;
    Ok(mgr.status())
}

fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Could not bind local loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Could not read local port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn last_lines(s: &str, n: usize) -> String {
    let lines: Vec<&str> = s.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

fn check_server_health(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    let Ok(mut stream) = TcpStream::connect_timeout(
        &addr.parse().expect("valid loopback addr"),
        Duration::from_millis(300),
    ) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200")
}

// ============================================================================
// Streaming HTTP/1.1 + SSE client over 127.0.0.1 (zero external HTTP crates)
// ============================================================================

/// Reader adapter that decodes HTTP/1.1 `Transfer-Encoding: chunked` on the fly.
struct ChunkedReader<R: BufRead> {
    inner: R,
    remaining: usize,
    done: bool,
}

impl<R: BufRead> ChunkedReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            remaining: 0,
            done: false,
        }
    }

    fn next_chunk_size(&mut self) -> io::Result<usize> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self.inner.read_line(&mut line)?;
            if n == 0 {
                self.done = true;
                return Ok(0);
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let hex = trimmed.split(';').next().unwrap_or(trimmed).trim();
            let size = usize::from_str_radix(hex, 16)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
            if size == 0 {
                self.done = true;
            }
            return Ok(size);
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.done {
            return Ok(0);
        }
        if self.remaining == 0 {
            self.remaining = self.next_chunk_size()?;
            if self.remaining == 0 {
                return Ok(0);
            }
        }
        let to_read = buf.len().min(self.remaining);
        let n = self.inner.read(&mut buf[..to_read])?;
        if n == 0 {
            self.done = true;
            return Ok(0);
        }
        self.remaining -= n;
        Ok(n)
    }
}

/// Incrementally filter out `<think>...</think>` reasoning blocks during live token streaming.
struct ThinkFilter {
    in_think: bool,
    pending: String,
    visible: String,
}

impl ThinkFilter {
    fn new() -> Self {
        Self {
            in_think: false,
            pending: String::new(),
            visible: String::new(),
        }
    }

    fn push(&mut self, delta: &str) -> bool {
        self.pending.push_str(delta);
        let before = self.visible.len();
        loop {
            if self.in_think {
                if let Some(end) = self.pending.find("</think>") {
                    self.pending.drain(..end + "</think>".len());
                    self.in_think = false;
                } else {
                    // Keep only the last 8 bytes in case `</think>` spans two chunks.
                    if self.pending.len() > 8 {
                        let keep_from = floor_char_boundary(&self.pending, self.pending.len() - 8);
                        self.pending.drain(..keep_from);
                    }
                    break;
                }
            } else if let Some(start) = self.pending.find("<think>") {
                self.visible.push_str(&self.pending[..start]);
                self.pending.drain(..start + "<think>".len());
                self.in_think = true;
            } else {
                // Flush everything except a possible partial `<think>` prefix at the tail.
                let flush_end = safe_flush_prefix(&self.pending, "<think>");
                if flush_end > 0 {
                    self.visible.push_str(&self.pending[..flush_end]);
                    self.pending.drain(..flush_end);
                }
                break;
            }
        }
        self.visible.len() != before
    }

    fn finish(mut self) -> String {
        if !self.in_think {
            self.visible.push_str(&self.pending);
        }
        self.visible.trim().to_string()
    }

    fn current(&self) -> &str {
        self.visible.trim_start()
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn safe_flush_prefix(s: &str, tag: &str) -> usize {
    let max_suffix = (tag.len() - 1).min(s.len());
    for len in (1..=max_suffix).rev() {
        let start = s.len() - len;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return start;
        }
    }
    s.len()
}

/// One completed user/assistant exchange kept for multi-turn follow-up chat.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatTurn {
    pub user: String,
    pub assistant: String,
}

/// Stream a chat completion from a running `llama-server` on `127.0.0.1:<port>`.
/// Returns `(text, cancelled)`.
fn stream_chat_completion(
    port: u16,
    task: AiTask,
    user_text: &str,
    image_path: Option<&Path>,
    history: &[ChatTurn],
    cancel: Option<&AtomicBool>,
    on_update: &mut dyn FnMut(&str),
) -> Result<(String, bool), String> {
    let user_content = if let Some(img_path) = image_path {
        let bytes =
            std::fs::read(img_path).map_err(|e| format!("Failed to read canvas PNG: {e}"))?;
        let data_url = format!("data:image/png;base64,{}", encode_base64(&bytes));
        serde_json::json!([
            { "type": "text", "text": build_user_message(task, user_text) },
            { "type": "image_url", "image_url": { "url": data_url } }
        ])
    } else {
        serde_json::Value::String(build_user_message(task, user_text))
    };

    let mut messages = Vec::with_capacity(2 + history.len() * 2);
    messages.push(serde_json::json!({ "role": "system", "content": SYSTEM_PROMPT }));
    for turn in history {
        messages.push(serde_json::json!({ "role": "user", "content": turn.user }));
        messages.push(serde_json::json!({ "role": "assistant", "content": turn.assistant }));
    }
    messages.push(serde_json::json!({ "role": "user", "content": user_content }));

    let body = serde_json::json!({
        "messages": messages,
        "stream": true,
        "temperature": 0.3,
        "max_tokens": task.max_tokens(),
        "chat_template_kwargs": { "enable_thinking": false }
    })
    .to_string();

    let addr = format!("127.0.0.1:{port}");
    let mut stream = TcpStream::connect_timeout(
        &addr.parse().expect("valid loopback addr"),
        Duration::from_secs(5),
    )
    .map_err(|e| format!("Failed to connect to local llama-server: {e}"))?;
    // Short read timeout so we can check `cancel` every ~250 ms and abort generation promptly.
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(15)));

    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Content-Type: application/json\r\n\
         Accept: text/event-stream\r\n\
         Connection: close\r\n\
         Content-Length: {}\r\n\
         \r\n\
         {body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Failed to send request to llama-server: {e}"))?;

    let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    let deadline = Instant::now() + Duration::from_secs(120);

    let read_line_cancellable = |r: &mut dyn BufRead, buf: &mut String| -> Result<Option<usize>, String> {
        loop {
            if is_cancelled() {
                return Ok(None);
            }
            if Instant::now() >= deadline {
                return Err("Timed out waiting for local AI response.".into());
            }
            match r.read_line(buf) {
                Ok(n) => return Ok(Some(n)),
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(format!("Stream read error: {e}")),
            }
        }
    };

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    match read_line_cancellable(&mut reader, &mut status_line)? {
        None => return Ok((String::new(), true)),
        Some(0) => return Err("llama-server closed connection before status.".into()),
        Some(_) => {}
    }
    let status_ok =
        status_line.starts_with("HTTP/1.1 200") || status_line.starts_with("HTTP/1.0 200");

    let mut is_chunked = false;
    loop {
        let mut hdr = String::new();
        match read_line_cancellable(&mut reader, &mut hdr)? {
            None => return Ok((String::new(), true)),
            Some(0) => break,
            Some(_) => {
                if hdr == "\r\n" || hdr == "\n" {
                    break;
                }
                let lower = hdr.to_ascii_lowercase();
                if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                    is_chunked = true;
                }
            }
        }
    }

    if !status_ok {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        return Err(format!(
            "llama-server returned {}: {}",
            status_line.trim(),
            err_body.trim()
        ));
    }

    let mut filter = ThinkFilter::new();
    let mut was_cancelled = false;
    let mut read_sse = |sse_reader: &mut dyn BufRead| -> Result<(), String> {
        let mut line = String::new();
        let mut last_emit = Instant::now() - Duration::from_millis(100);
        loop {
            line.clear();
            let Some(n) = read_line_cancellable(sse_reader, &mut line)? else {
                was_cancelled = true;
                break;
            };
            if n == 0 {
                break;
            }
            let trimmed = line.trim();
            let Some(payload) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload == "[DONE]" {
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
                if let Some(delta) = val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(|t| t.as_str())
                {
                    if filter.push(delta) && last_emit.elapsed() >= Duration::from_millis(40) {
                        on_update(filter.current());
                        last_emit = Instant::now();
                    }
                }
            }
        }
        Ok(())
    };

    if is_chunked {
        let mut chunked = BufReader::new(ChunkedReader::new(reader));
        read_sse(&mut chunked)?;
    } else {
        read_sse(&mut reader)?;
    }

    let final_text = clean_llama_output(&filter.finish());
    if was_cancelled {
        return Ok((final_text, true));
    }
    if final_text.is_empty() {
        Err("Model returned empty output.".into())
    } else {
        on_update(&final_text);
        Ok((final_text, false))
    }
}

/// Minimal pure-Rust standard Base64 encoder (used for Vision PNG data URLs).
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

// ============================================================================
// Public entry points (cached + persistent server streaming + CLI fallback)
// ============================================================================

/// Result returned by a local AI query.
#[derive(Clone, Debug)]
pub struct AiReply {
    pub text: String,
    pub from_cache: bool,
    pub used_server: bool,
    pub cancelled: bool,
}

/// Parameters for a streaming local AI request.
pub struct AiRequest<'a> {
    pub model_path: &'a str,
    pub runner_path: &'a str,
    pub mmproj_path: &'a str,
    pub task: AiTask,
    pub sentence: &'a str,
    pub image_path: Option<&'a Path>,
    pub history: &'a [ChatTurn],
    pub bypass_cache: bool,
    pub fast_vulkan: bool,
    pub cancel: Option<&'a AtomicBool>,
}

/// Run the local GGUF model (uses reply cache + persistent `llama-server` streaming if available,
/// otherwise falls back to one-shot `llama-cli`).
pub fn run_local_ai(
    model_path: &str,
    runner_path: &str,
    task: AiTask,
    sentence: &str,
) -> Result<String, String> {
    let mut noop = |_: &str| {};
    run_local_ai_streaming(model_path, runner_path, "", task, sentence, None, &mut noop)
        .map(|r| r.text)
}

pub fn run_local_ai_with_image(
    model_path: &str,
    runner_path: &str,
    mmproj_path: &str,
    task: AiTask,
    sentence: &str,
    image_path: Option<&Path>,
) -> Result<String, String> {
    let mut noop = |_: &str| {};
    run_local_ai_streaming(
        model_path,
        runner_path,
        mmproj_path,
        task,
        sentence,
        image_path,
        &mut noop,
    )
    .map(|r| r.text)
}

pub fn run_local_ai_streaming(
    model_path: &str,
    runner_path: &str,
    mmproj_path: &str,
    task: AiTask,
    sentence: &str,
    image_path: Option<&Path>,
    on_update: &mut dyn FnMut(&str),
) -> Result<AiReply, String> {
    run_local_ai_request(
        &AiRequest {
            model_path,
            runner_path,
            mmproj_path,
            task,
            sentence,
            image_path,
            history: &[],
            bypass_cache: false,
            fast_vulkan: true,
            cancel: None,
        },
        on_update,
    )
}

/// Stream a local AI reply with optional multi-turn chat history, cache bypass (Regenerate),
/// Vulkan tuning flags, and instant cancellation.
pub fn run_local_ai_request(
    req: &AiRequest<'_>,
    on_update: &mut dyn FnMut(&str),
) -> Result<AiReply, String> {
    let sentence = req.sentence.trim();
    if sentence.is_empty() && req.image_path.is_none() {
        return Err("Enter a Japanese sentence or draw on the canvas first.".into());
    }
    let model = req.model_path.trim();
    if model.is_empty() {
        return Err(
            "No GGUF model configured yet. Open the Local AI tab to select a .gguf model (see PC_SETUP.md)."
                .into(),
        );
    }
    validate_gguf(Path::new(model))?;

    let mmproj = req.mmproj_path.trim();
    let use_vision = !mmproj.is_empty() && req.image_path.is_some();
    if use_vision {
        validate_gguf(Path::new(mmproj))?;
    }

    // 1. Check reply cache for single-turn text requests unless Regenerate (`bypass_cache`) was clicked.
    let cache_key = if req.image_path.is_none() && req.history.is_empty() {
        Some(AiCache::make_key(model, req.task, sentence))
    } else {
        None
    };
    if !req.bypass_cache {
        if let Some(key) = &cache_key {
            if let Ok(cache) = global_cache().lock() {
                if let Some(hit) = cache.get(key) {
                    on_update(&hit);
                    return Ok(AiReply {
                        text: hit,
                        from_cache: true,
                        used_server: false,
                        cancelled: false,
                    });
                }
            }
        }
    }

    // 2. Try persistent loopback `llama-server` with live SSE streaming.
    if let Some(server_bin) = resolve_server_runner(req.runner_path) {
        let server_mmproj = if !mmproj.is_empty() && validate_gguf(Path::new(mmproj)).is_ok() {
            mmproj.to_string()
        } else {
            String::new()
        };
        let cfg = ServerConfig {
            server_bin,
            model_path: model.to_string(),
            mmproj_path: server_mmproj,
            fast_vulkan: req.fast_vulkan,
        };
        let port_res = {
            let mut mgr = global_server()
                .lock()
                .map_err(|_| "AI server lock poisoned".to_string())?;
            mgr.ensure_running(&cfg, on_update)
        };
        if req.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Ok(AiReply {
                text: String::new(),
                from_cache: false,
                used_server: true,
                cancelled: true,
            });
        }
        if let Ok(port) = port_res {
            on_update("Generating...");
            match stream_chat_completion(
                port,
                req.task,
                sentence,
                if use_vision { req.image_path } else { None },
                req.history,
                req.cancel,
                on_update,
            ) {
                Ok((text, cancelled)) => {
                    if !cancelled {
                        if let Some(key) = cache_key {
                            if let Ok(mut cache) = global_cache().lock() {
                                cache.put(key, text.clone());
                            }
                        }
                    }
                    return Ok(AiReply {
                        text,
                        from_cache: false,
                        used_server: true,
                        cancelled,
                    });
                }
                Err(stream_err) => {
                    shutdown_server();
                    eprintln!("llama-server request failed ({stream_err}), falling back to CLI");
                }
            }
        }
    }

    if req.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(AiReply {
            text: String::new(),
            from_cache: false,
            used_server: false,
            cancelled: true,
        });
    }

    // 3. Fallback: one-shot `llama-cli` / `llama-mtmd-cli`.
    let text = run_cli_oneshot(
        model,
        req.runner_path,
        mmproj,
        use_vision,
        req.task,
        sentence,
        req.image_path,
    )?;
    if let Some(key) = cache_key {
        if let Ok(mut cache) = global_cache().lock() {
            cache.put(key, text.clone());
        }
    }
    on_update(&text);
    Ok(AiReply {
        text,
        from_cache: false,
        used_server: false,
        cancelled: false,
    })
}

fn run_cli_oneshot(
    model: &str,
    runner_path: &str,
    mmproj: &str,
    use_vision: bool,
    task: AiTask,
    sentence: &str,
    image_path: Option<&Path>,
) -> Result<String, String> {
    let runner = if use_vision {
        resolve_vision_runner(runner_path)
    } else {
        resolve_cli_runner(runner_path)
    };
    let prompt = build_prompt(task, sentence);
    let max_tok = task.max_tokens().to_string();

    let mut cmd = Command::new(&runner);
    cmd.stdin(Stdio::null());
    if use_vision {
        let img = image_path.unwrap().to_string_lossy().to_string();
        cmd.args([
            "-m", model, "--mmproj", mmproj, "--image", &img, "-p", &prompt, "-n", &max_tok, "-c",
            "2048", "-ngl", "99", "--temp", "0.3",
        ]);
    } else {
        cmd.args([
            "-m",
            model,
            "-p",
            &prompt,
            "-n",
            &max_tok,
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

    if let Some(pos) = s.find("\n> ") {
        let after_gt = &s[pos + 1..];
        let mut lines = after_gt.lines().peekable();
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

    while let (Some(a), Some(b)) = (s.find("<think>"), s.find("</think>")) {
        if b >= a {
            s.replace_range(a..b + "</think>".len(), "");
        } else {
            break;
        }
    }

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
    fn scans_models_and_prefers_llama_server() {
        let root = std::env::temp_dir().join(format!("learnkana-scan-{}", std::process::id()));
        let models = root.join("Models");
        let llama = root.join("llama-cpp");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::create_dir_all(&llama).unwrap();
        std::fs::write(models.join("Qwen3.5-4B.gguf"), b"GGUF\x03\x00\x00\x00data").unwrap();
        std::fs::write(models.join("mmproj-qwen.gguf"), b"GGUF\x03\x00\x00\x00proj").unwrap();
        std::fs::write(llama.join("llama-cli.exe"), b"MZ").unwrap();
        std::fs::write(llama.join("llama-server.exe"), b"MZ").unwrap();

        let scanned = scan_local_models(&models, &llama);
        assert_eq!(scanned.llms.len(), 1);
        assert_eq!(scanned.mmprojs.len(), 1);
        assert_eq!(scanned.runners.len(), 2);
        assert_eq!(scanned.runners[0].label, "llama-server.exe");

        // Resolving server from llama-cli.exe finds sibling llama-server.exe
        let cli = llama.join("llama-cli.exe").display().to_string();
        let resolved = resolve_server_runner(&cli).unwrap();
        assert!(resolved.ends_with("llama-server.exe"));

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn cache_persists_and_clears() {
        let dir = std::env::temp_dir().join(format!("learnkana-aicache-{}", std::process::id()));
        let path = dir.join("ai_cache.json");
        let _ = std::fs::remove_dir_all(&dir);

        let key = AiCache::make_key(r"C:\Models\Qwen.gguf", AiTask::Explain, "こんにちは");
        let mut c1 = AiCache::open(Some(path.clone()));
        assert!(c1.get(&key).is_none());
        c1.put(key.clone(), "Hello!".into());
        assert_eq!(c1.len(), 1);

        let mut c2 = AiCache::open(Some(path.clone()));
        assert_eq!(c2.get(&key).as_deref(), Some("Hello!"));
        c2.clear().unwrap();
        assert!(c2.is_empty());
        assert!(!path.exists());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn streams_chunked_sse_and_strips_think_blocks() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 4096];
            let _ = sock.read(&mut req_buf);

            let chunks = [
                "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"nk>secret</think>Hello \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"world!\"}}]}\n\n",
                "data: [DONE]\n\n",
            ];
            let mut resp = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            );
            for ch in chunks {
                resp.push_str(&format!("{:x}\r\n{}\r\n", ch.len(), ch));
            }
            resp.push_str("0\r\n\r\n");
            sock.write_all(resp.as_bytes()).unwrap();
        });

        let mut updates = Vec::new();
        let mut on_upd = |s: &str| updates.push(s.to_string());
        let history = vec![ChatTurn {
            user: "What is は?".into(),
            assistant: "Topic particle.".into(),
        }];
        let (ans, cancelled) = stream_chat_completion(
            port,
            AiTask::Explain,
            "こんにちは",
            None,
            &history,
            None,
            &mut on_upd,
        )
        .unwrap();
        server.join().unwrap();

        assert!(!cancelled);
        assert_eq!(ans, "Hello world!");
        assert_eq!(updates.last().map(String::as_str), Some("Hello world!"));
    }

    #[test]
    fn cancels_stream_promptly_when_flag_set() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let cancel = Arc::new(AtomicBool::new(true));

        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 2048];
            let _ = sock.read(&mut req_buf);
            let _ = sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
            std::thread::sleep(Duration::from_millis(50));
        });

        let mut noop = |_: &str| {};
        let (_, cancelled) = stream_chat_completion(
            port,
            AiTask::Explain,
            "テスト",
            None,
            &[],
            Some(&cancel),
            &mut noop,
        )
        .unwrap();
        let _ = server.join();
        assert!(cancelled);
    }
}
