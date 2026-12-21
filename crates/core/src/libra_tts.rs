//! Native Rust ONNX Runtime engine for `Ekam/Libra-TTS` (Apache-2.0).
//!
//! Supports all 16 languages (default: `ja` Japanese) and all 8 voices (default: `maya`),
//! running `onnx/talker.onnx`, `onnx/predictor.onnx`, and `onnx/decoder.onnx` directly on CPU
//! via `ort` + `tokenizers` with zero Python dependencies.

use crate::onnx_ocr;
use ort::{
    session::Session,
    value::{DynValue, Tensor},
};
use serde::Deserialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};
use tokenizers::{EncodeOptions, Tokenizer};

/// Libra-TTS outputs 24 kHz mono PCM float32 audio.
pub const SAMPLE_RATE: u32 = 24_000;
/// Larger initial chunk (~0.64 s) keeps audio playback ahead of CPU decode on sentences.
const FIRST_DECODER_CHUNK: usize = 8;
const DECODER_CHUNK: usize = 8;

/// All 8 voices in Libra-TTS (default: `maya`).
pub const LIBRA_VOICES: &[(&str, &str)] = &[
    ("maya", "Maya (F)"),
    ("nina", "Nina (F)"),
    ("sofia", "Sofia (F)"),
    ("aliya", "Aliya (F)"),
    ("omar", "Omar (M)"),
    ("jon", "Jon (M)"),
    ("bob", "Bob (M)"),
    ("sam", "Sam (M)"),
];

/// All 16 languages in Libra-TTS (default: `ja`).
pub const LIBRA_LANGUAGES: &[(&str, &str)] = &[
    ("ja", "Japanese"),
    ("en", "English"),
    ("zh", "Chinese"),
    ("ko", "Korean"),
    ("id", "Indonesian"),
    ("de", "German"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("pa", "Punjabi"),
    ("bn", "Bengali"),
    ("ur", "Urdu"),
];

/// Sample greeting per language for the Test Voice button.
pub fn sample_greeting(lang: &str) -> &'static str {
    match lang {
        "en" => "Hello! Let's practice together today.",
        "zh" => "你好！我们今天一起学习吧。",
        "ko" => "안녕하세요! 오늘 같이 공부해요.",
        "id" => "Halo! Ayo kita belajar bersama hari ini.",
        "de" => "Hallo! Lass uns heute zusammen lernen.",
        "fr" => "Bonjour ! Apprenons ensemble aujourd'hui.",
        "es" => "¡Hola! Vamos a practicar juntos hoy.",
        "it" => "Ciao! Impariamo insieme oggi.",
        "pt" => "Olá! Vamos praticar juntos hoje.",
        "ru" => "Привет! Давай учиться вместе сегодня.",
        "ar" => "مرحباً! هيا نتعلم معاً اليوم.",
        "hi" => "नमस्ते! आइए आज साथ मिलकर सीखें।",
        "pa" => "ਸਤ ਸ੍ਰੀ ਅਕਾਲ! ਆਓ ਅੱਜ ਮਿਲ ਕੇ ਸਿੱਖੀਏ।",
        "bn" => "নমস্কার! চলুন আজ একসাথে শিখি।",
        "ur" => "السلام علیکم! آئیں آج مل کر سیکھتے ہیں۔",
        _ => "こんにちは！一緒に日本語を勉強しましょう。",
    }
}

#[derive(Deserialize)]
struct LibraConfig {
    frame_rate: f32,
    max_frames: usize,
    talker: ModelDims,
    predictor: ModelDims,
    num_code_groups: usize,
    tokens: TokenIds,
    codec_ids: CodecIds,
    suppressed_code0: [usize; 2],
    sampling: SamplingCfg,
    languages: HashMap<String, LangCfg>,
    voices: Vec<VoiceCfg>,
}

#[derive(Deserialize)]
struct ModelDims {
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
}

#[derive(Deserialize)]
struct TokenIds {
    im_start: i64,
    im_end: i64,
    tts_pad: i64,
    tts_bos: i64,
    tts_eos: i64,
}

#[derive(Deserialize)]
struct CodecIds {
    pad: i64,
    bos: i64,
    eos: i64,
    think: i64,
    think_bos: i64,
    think_eos: i64,
}

#[derive(Deserialize, Clone, Copy)]
struct SamplingCfg {
    temperature: f32,
    top_k: usize,
    repetition_penalty: f32,
    min_new_frames: usize,
    sub_temperature: f32,
    sub_top_k: usize,
}

#[derive(Deserialize)]
struct LangCfg {
    id: i64,
    chars_per_second: f32,
}

#[derive(Deserialize)]
struct VoiceCfg {
    name: String,
    id: i64,
}

struct Prompt {
    text_ids: Vec<i64>,
    text_mask: Vec<f32>,
    codec_ids: Vec<i64>,
    codec_mask: Vec<f32>,
}

pub struct LibraTts {
    root_dir: PathBuf,
    cfg: LibraConfig,
    tokenizer: Tokenizer,
    talker: Session,
    predictor: Session,
    decoder: Session,
    dec_state_specs: Vec<(String, Vec<usize>)>,
}

/// Resolve a Libra-TTS model folder (accepts either the root dir `C:\Models\libra-tts`
/// or a file inside it such as `config.json` or `onnx\talker.onnx`).
pub fn resolve_libra_dir(path: &Path) -> Result<PathBuf, String> {
    if !path.exists() {
        return Err(format!("Libra-TTS path not found: {}", path.display()));
    }
    let dir = if path.is_dir() {
        if path.join("talker.onnx").is_file() && path.parent().is_some_and(|p| p.join("config.json").is_file()) {
            path.parent().unwrap().to_path_buf()
        } else {
            path.to_path_buf()
        }
    } else if path.parent().is_some_and(|p| p.join("talker.onnx").is_file())
        && path
            .parent()
            .and_then(|p| p.parent())
            .is_some_and(|p| p.join("config.json").is_file())
    {
        path.parent().unwrap().parent().unwrap().to_path_buf()
    } else {
        path.parent()
            .ok_or_else(|| "Invalid Libra-TTS path.".to_string())?
            .to_path_buf()
    };

    for req in [
        "config.json",
        "tokenizer.json",
        "onnx/talker.onnx",
        "onnx/predictor.onnx",
        "onnx/decoder.onnx",
    ] {
        if !dir.join(req).is_file() {
            return Err(format!("Missing {req} in {}", dir.display()));
        }
    }
    Ok(dir)
}

/// Best-effort lookup for `libra-tts` in common local model directories.
pub fn auto_detect_libra() -> Option<String> {
    let mut dirs_to_check: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Models\libra-tts"),
        PathBuf::from(r"C:\Models\Libra-TTS"),
    ];
    if let Some(home) = dirs::home_dir() {
        dirs_to_check.push(home.join("Models").join("libra-tts"));
        dirs_to_check.push(home.join("models").join("libra-tts"));
    }
    if let Some(dl) = dirs::download_dir() {
        dirs_to_check.push(dl.join("libra-tts"));
    }
    for dir in dirs_to_check {
        if let Ok(resolved) = resolve_libra_dir(&dir) {
            return Some(resolved.display().to_string());
        }
    }
    None
}

fn optimal_cpu_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    (logical / 2).clamp(4, 8)
}

fn load_session(path: &Path) -> Result<Session, String> {
    let env = onnx_ocr::ort_env()?;
    Session::builder(env)
        .map_err(|e| format!("ONNX builder failed: {e}"))?
        .with_intra_threads(optimal_cpu_threads())
        .map_err(|e| format!("ONNX threads failed: {e}"))?
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(|e| format!("ONNX spinning config failed: {e}"))?
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load {}: {e}", path.display()))
}

impl LibraTts {
    pub fn load(path: &Path) -> Result<Self, String> {
        let dir = resolve_libra_dir(path)?;
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("Could not read Libra-TTS config.json: {e}"))?;
        let cfg: LibraConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| format!("Invalid Libra-TTS config.json: {e}"))?;

        let tokenizer = tokenizers::from_file(dir.join("tokenizer.json"))
            .map_err(|e| format!("Could not load Libra-TTS tokenizer.json: {e}"))?;

        let talker = load_session(&dir.join("onnx").join("talker.onnx"))?;
        let predictor = load_session(&dir.join("onnx").join("predictor.onnx"))?;
        let decoder = load_session(&dir.join("onnx").join("decoder.onnx"))?;

        let mut dec_state_specs = Vec::new();
        for inp in decoder.inputs() {
            let name = inp.name();
            if name == "codes" || name == "start" {
                continue;
            }
            let shape: Vec<usize> = inp
                .dtype()
                .tensor_shape()
                .map(|s| s.iter().map(|&d| d.max(0) as usize).collect())
                .unwrap_or_default();
            dec_state_specs.push((name.to_string(), shape));
        }

        Ok(Self {
            root_dir: dir,
            cfg,
            tokenizer,
            talker,
            predictor,
            decoder,
            dec_state_specs,
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.root_dir
    }

    fn resolve_voice_id(&self, voice: &str) -> i64 {
        let want = voice.trim().to_ascii_lowercase();
        self.cfg
            .voices
            .iter()
            .find(|v| v.name.eq_ignore_ascii_case(&want))
            .or_else(|| self.cfg.voices.iter().find(|v| v.name == "maya"))
            .map(|v| v.id)
            .unwrap_or(3070)
    }

    fn resolve_lang(&self, lang: &str) -> (i64, f32) {
        let want = lang.trim().to_ascii_lowercase();
        let entry = self
            .cfg
            .languages
            .get(&want)
            .or_else(|| self.cfg.languages.get("ja"));
        match entry {
            Some(l) => (l.id, l.chars_per_second),
            None => (2058, 5.1),
        }
    }

    fn build_prompt(&self, text: &str, voice: &str, lang: &str) -> Result<(Prompt, f32), String> {
        let formatted = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = false;
        let encs = self
            .tokenizer
            .encode(formatted.as_str(), &opts)
            .wait()
            .map_err(|e| format!("Libra-TTS tokenization failed: {e}"))?;
        let ids: Vec<i64> = encs
            .first()
            .ok_or_else(|| "Empty tokenizer output.".to_string())?
            .ids()
            .iter()
            .map(|&id| id as i64)
            .collect();

        let t = &self.cfg.tokens;
        let c = &self.cfg.codec_ids;
        if ids.len() < 8 || ids[0] != t.im_start || ids[ids.len() - 5] != t.im_end {
            return Err("Unexpected Libra-TTS prompt template tokens.".into());
        }

        let role = &ids[..3];
        let text_toks = &ids[3..ids.len() - 5];
        let (lang_id, cps) = self.resolve_lang(lang);
        let voice_id = self.resolve_voice_id(voice);

        let codec_ctrl = [c.think, c.think_bos, lang_id, c.think_eos, voice_id, c.pad];
        let mut text_ids = Vec::with_capacity(role.len() + codec_ctrl.len() + text_toks.len() + 2);
        text_ids.extend_from_slice(role);
        for _ in 0..codec_ctrl.len() - 1 {
            text_ids.push(t.tts_pad);
        }
        text_ids.push(t.tts_bos);
        text_ids.extend_from_slice(text_toks);
        text_ids.push(t.tts_eos);
        text_ids.push(t.tts_pad);

        let mut codec_ids = Vec::with_capacity(text_ids.len());
        let mut codec_mask = Vec::with_capacity(text_ids.len());
        for _ in 0..role.len() {
            codec_ids.push(0);
            codec_mask.push(0.0);
        }
        for &cid in &codec_ctrl {
            codec_ids.push(cid);
            codec_mask.push(1.0);
        }
        for _ in 0..(text_toks.len() + 1) {
            codec_ids.push(c.pad);
            codec_mask.push(1.0);
        }
        codec_ids.push(c.bos);
        codec_mask.push(1.0);

        let text_mask = vec![1.0f32; text_ids.len()];
        Ok((
            Prompt {
                text_ids,
                text_mask,
                codec_ids,
                codec_mask,
            },
            cps,
        ))
    }

    fn run_talker(
        &mut self,
        prompt: Option<&Prompt>,
        codes: Option<&[i64]>,
        past_k: DynValue,
        past_v: DynValue,
    ) -> Result<(Vec<f32>, Vec<f32>, DynValue, DynValue), String> {
        let num_groups = self.cfg.num_code_groups;
        let (t_ids, t_mask, c_ids, c_mask, p_len) = match prompt {
            Some(p) => (
                p.text_ids.clone(),
                p.text_mask.clone(),
                p.codec_ids.clone(),
                p.codec_mask.clone(),
                p.text_ids.len(),
            ),
            None => (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0),
        };
        let (code_vec, code_steps) = match codes {
            Some(c) => (c.to_vec(), 1usize),
            None => (Vec::new(), 0usize),
        };

        let text_ids_t = Tensor::from_array(([1usize, p_len], t_ids))
            .map_err(|e| format!("talker text_ids error: {e}"))?;
        let text_mask_t = Tensor::from_array(([1usize, p_len], t_mask))
            .map_err(|e| format!("talker text_mask error: {e}"))?;
        let codec_ids_t = Tensor::from_array(([1usize, p_len], c_ids))
            .map_err(|e| format!("talker codec_ids error: {e}"))?;
        let codec_mask_t = Tensor::from_array(([1usize, p_len], c_mask))
            .map_err(|e| format!("talker codec_mask error: {e}"))?;
        let codes_t = Tensor::from_array(([1usize, code_steps, num_groups], code_vec))
            .map_err(|e| format!("talker codes error: {e}"))?;

        let mut outs = self
            .talker
            .run(ort::inputs![
                "text_ids" => text_ids_t,
                "text_mask" => text_mask_t,
                "codec_ids" => codec_ids_t,
                "codec_mask" => codec_mask_t,
                "codes" => codes_t,
                "past_k" => past_k,
                "past_v" => past_v,
            ])
            .map_err(|e| format!("talker run failed: {e}"))?;

        let h_val = outs.remove("h").or_else(|| outs.remove("hidden")).unwrap_or_else(|| {
            let k = outs.keys().next().unwrap().to_string();
            outs.remove(k).unwrap()
        });
        let h_vec = h_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("talker h extract error: {e}"))?
            .1
            .to_vec();

        // Remaining outputs in order: logits, present_k, present_v
        let rem_keys: Vec<String> = outs.keys().map(|k| k.to_string()).collect();
        if rem_keys.len() < 3 {
            return Err(format!("Unexpected talker outputs: {rem_keys:?}"));
        }
        let lg_val = outs.remove(&rem_keys[0]).unwrap();
        let lg_vec = lg_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("talker logits extract error: {e}"))?
            .1
            .to_vec();
        let next_k = outs.remove(&rem_keys[1]).unwrap();
        let next_v = outs.remove(&rem_keys[2]).unwrap();

        Ok((h_vec, lg_vec, next_k, next_v))
    }

    fn run_residuals(
        &mut self,
        h: &[f32],
        c0: i64,
        seed: u32,
        frame: u32,
    ) -> Result<Vec<i64>, String> {
        let p = &self.cfg.predictor;
        let kv_shape = [p.layers, 1usize, p.kv_heads, 0usize, p.head_dim];
        let mut k: DynValue = Tensor::from_array((kv_shape, Vec::<f32>::new()))
            .map_err(|e| format!("pred kv error: {e}"))?
            .into_dyn();
        let mut v: DynValue = Tensor::from_array((kv_shape, Vec::<f32>::new()))
            .map_err(|e| format!("pred kv error: {e}"))?
            .into_dyn();

        {
            let h_t = Tensor::from_array(([1usize, h.len()], h.to_vec()))
                .map_err(|e| format!("pred h error: {e}"))?;
            let c_t = Tensor::from_array(([1usize], vec![c0]))
                .map_err(|e| format!("pred code error: {e}"))?;

            let mut outs = self
                .predictor
                .run(ort::inputs![
                    "h" => h_t,
                    "code" => c_t,
                    "past_k" => k,
                    "past_v" => v,
                ])
                .map_err(|e| format!("predictor step 0 failed: {e}"))?;
            let out_keys: Vec<String> = outs.keys().map(|s| s.to_string()).collect();
            let _ = outs.remove(&out_keys[0]);
            k = outs.remove(&out_keys[1]).unwrap();
            v = outs.remove(&out_keys[2]).unwrap();
        }

        let mut codes = Vec::with_capacity(self.cfg.num_code_groups);
        codes.push(c0);
        let mut code = c0;
        let s = self.cfg.sampling;

        for g in 1..self.cfg.num_code_groups {
            let h_t = Tensor::from_array(([1usize, h.len()], h.to_vec()))
                .map_err(|e| format!("pred h error: {e}"))?;
            let c_t = Tensor::from_array(([1usize], vec![code]))
                .map_err(|e| format!("pred code error: {e}"))?;
            let mut outs = self
                .predictor
                .run(ort::inputs![
                    "h" => h_t,
                    "code" => c_t,
                    "past_k" => k,
                    "past_v" => v,
                ])
                .map_err(|e| format!("predictor step {g} failed: {e}"))?;
            let keys: Vec<String> = outs.keys().map(|s| s.to_string()).collect();
            let lg_val = outs.remove(&keys[0]).unwrap();
            let lg = lg_val
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("pred logits extract error: {e}"))?
                .1;
            let processed = residual_code(lg, s);
            code = sample_gumbel(&processed, seed, frame, g as u32) as i64;
            codes.push(code);
            k = outs.remove(&keys[1]).unwrap();
            v = outs.remove(&keys[2]).unwrap();
        }
        Ok(codes)
    }

    fn init_decoder_states(&self) -> Result<Vec<(String, DynValue)>, String> {
        let mut states: Vec<(String, DynValue)> = Vec::with_capacity(self.dec_state_specs.len());
        for (name, shape) in &self.dec_state_specs {
            let elems: usize = shape.iter().product();
            let t = Tensor::from_array((shape.clone(), vec![0.0f32; elems]))
                .map_err(|e| format!("decoder init state {name} error: {e}"))?
                .into_dyn();
            states.push((name.clone(), t));
        }
        Ok(states)
    }

    fn decode_chunk(
        &mut self,
        chunk: &[Vec<i64>],
        start_frame: usize,
        states: &mut Vec<(String, DynValue)>,
    ) -> Result<Vec<f32>, String> {
        if chunk.is_empty() {
            return Ok(Vec::new());
        }
        let num_groups = self.cfg.num_code_groups;
        let chunk_len = chunk.len();
        let mut flat_codes = Vec::with_capacity(chunk_len * num_groups);
        for fr in chunk {
            for &c in fr {
                flat_codes.push(c.max(0));
            }
        }
        let codes_t = Tensor::from_array(([1usize, chunk_len, num_groups], flat_codes))
            .map_err(|e| format!("decoder codes error: {e}"))?
            .into_dyn();
        let start_t = Tensor::from_array(([1usize], vec![start_frame as i64]))
            .map_err(|e| format!("decoder start error: {e}"))?
            .into_dyn();

        let mut feed: Vec<(String, DynValue)> = Vec::with_capacity(2 + states.len());
        feed.push(("codes".to_string(), codes_t));
        feed.push(("start".to_string(), start_t));
        feed.append(states);

        let mut outs = self
            .decoder
            .run(feed)
            .map_err(|e| format!("decoder run failed: {e}"))?;

        let wave_val = outs
            .remove("wave")
            .ok_or_else(|| "decoder missing 'wave' output".to_string())?;
        let wave = wave_val
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("decoder wave extract error: {e}"))?
            .1
            .to_vec();

        for (name, _) in &self.dec_state_specs {
            let new_name = format!("new_{name}");
            let next_val = outs
                .remove(&new_name)
                .ok_or_else(|| format!("decoder missing '{new_name}' output"))?;
            states.push((name.clone(), next_val));
        }
        Ok(wave)
    }

    /// Synthesize text in any of the 16 languages and 8 voices into 24 kHz mono f32 PCM.
    pub fn synthesize(&mut self, text: &str, voice: &str, lang: &str) -> Result<Vec<f32>, String> {
        let never = AtomicBool::new(false);
        self.synthesize_streaming_cancellable(text, voice, lang, false, &never, |_| {})
    }

    /// Synthesize while streaming decoded audio chunks to `on_chunk` as frames arrive.
    pub fn synthesize_streaming<F>(
        &mut self,
        text: &str,
        voice: &str,
        lang: &str,
        on_chunk: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(&[f32]),
    {
        let never = AtomicBool::new(false);
        self.synthesize_streaming_cancellable(text, voice, lang, true, &never, on_chunk)
    }

    /// Cancellable synthesis. When `stream_chunks` is `false` (recommended for short kana &
    /// single words <= 14 chars), decodes the full utterance before playback so CPU decode
    /// latency can never cause a mid-word audio underrun gap.
    pub fn synthesize_streaming_cancellable<F>(
        &mut self,
        text: &str,
        voice: &str,
        lang: &str,
        stream_chunks: bool,
        cancel: &AtomicBool,
        mut on_chunk: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(&[f32]),
    {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err("Empty text.".into());
        }
        let (prompt, cps) = self.build_prompt(trimmed, voice, lang)?;
        let char_count = trimmed.chars().count().max(1) as f32;
        // Generous frame budget so slow/expressive pronunciations never get cut off mid-word.
        let est_frames = ((char_count / cps.max(1.0)) * self.cfg.frame_rate * 3.5 + 48.0)
            .clamp(48.0, self.cfg.max_frames.min(480) as f32) as usize;

        let t = &self.cfg.talker;
        let kv_shape = [t.layers, 1usize, t.kv_heads, 0usize, t.head_dim];
        let k0: DynValue = Tensor::from_array((kv_shape, Vec::<f32>::new()))
            .map_err(|e| format!("talker kv error: {e}"))?
            .into_dyn();
        let v0: DynValue = Tensor::from_array((kv_shape, Vec::<f32>::new()))
            .map_err(|e| format!("talker kv error: {e}"))?
            .into_dyn();

        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let (mut h, mut lg, mut k, mut v) = self.run_talker(Some(&prompt), None, k0, v0)?;
        let mut seen = vec![false; lg.len()];
        let mut pending: Vec<Vec<i64>> = Vec::with_capacity(DECODER_CHUNK);
        let mut dec_states = self.init_decoder_states()?;
        let mut decoded_frames = 0usize;
        let mut full_wave = Vec::new();
        let mut first_chunk_sent = false;

        let eos = self.cfg.codec_ids.eos as usize;
        let suppressed = self.cfg.suppressed_code0;
        let s = self.cfg.sampling;
        let seed: u32 = 0;

        for f in 0..est_frames {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let proc = first_code(&lg, &seen, f, s, eos, suppressed);
            let c0 = sample_gumbel(&proc, seed, f as u32, 0);
            if c0 == eos {
                break;
            }
            if c0 < seen.len() {
                seen[c0] = true;
            }
            let codes = self.run_residuals(&h, c0 as i64, seed, f as u32)?;
            pending.push(codes.clone());

            let chunk_target = if first_chunk_sent {
                DECODER_CHUNK
            } else {
                FIRST_DECODER_CHUNK
            };
            if pending.len() >= chunk_target {
                let wave = self.decode_chunk(&pending, decoded_frames, &mut dec_states)?;
                decoded_frames += pending.len();
                pending.clear();
                first_chunk_sent = true;
                if !wave.is_empty() {
                    if stream_chunks {
                        on_chunk(&wave);
                    }
                    full_wave.extend_from_slice(&wave);
                }
            }

            if f + 1 < est_frames {
                let (nh, nlg, nk, nv) = self.run_talker(None, Some(&codes), k, v)?;
                h = nh;
                lg = nlg;
                k = nk;
                v = nv;
            }
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        if !pending.is_empty() {
            let wave = self.decode_chunk(&pending, decoded_frames, &mut dec_states)?;
            if !wave.is_empty() {
                if stream_chunks {
                    on_chunk(&wave);
                }
                full_wave.extend_from_slice(&wave);
            }
        }

        // For non-streamed short words/kana, post-process and emit as one smooth buffer.
        if !stream_chunks && !full_wave.is_empty() {
            let clean = crate::tts::postprocess_pcm(&full_wave);
            on_chunk(&clean);
            return Ok(clean);
        }

        // Append a tiny silence tail so Windows WASAPI never clips the final syllable.
        if stream_chunks && !full_wave.is_empty() {
            let tail = vec![0.0f32; (SAMPLE_RATE as usize * 120) / 1000];
            on_chunk(&tail);
        }

        Ok(crate::tts::postprocess_pcm(&full_wave))
    }
}

// ---- Deterministic seeded Gumbel-top-k sampling (matches libra_tts/sampling.py) ----

const K_SEED: u32 = 0x9E37_79B1;
const K_STEP: u32 = 0x85EB_CA77;
const K_GROUP: u32 = 0xC2B2_AE3D;
const K_TOK: u32 = 0x27D4_EB2F;

#[inline]
fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

fn sample_gumbel(x: &[f32], seed: u32, frame: u32, group: u32) -> usize {
    let base = fmix32(
        seed.wrapping_mul(K_SEED)
            .wrapping_add(frame.wrapping_mul(K_STEP))
            .wrapping_add(group.wrapping_mul(K_GROUP)),
    );
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;

    for (tok, &logit) in x.iter().enumerate() {
        if !logit.is_finite() {
            continue;
        }
        let h = fmix32(base ^ (tok as u32).wrapping_mul(K_TOK));
        let h = fmix32(h.wrapping_add(0x6A09_E667));
        let u = ((h >> 8) as f32 + 0.5) / 16_777_216.0;
        let g = -(-u.ln()).ln();
        let y = logit + g;
        if y.is_finite() && y > best_val {
            best_val = y;
            best_idx = tok;
        }
    }
    best_idx
}

fn top_k_mask(mut x: Vec<f32>, k: usize) -> Vec<f32> {
    if k == 0 || k >= x.len() {
        return x;
    }
    let mut sorted = x.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let kth = sorted[k - 1];
    for v in &mut x {
        if *v < kth {
            *v = f32::NEG_INFINITY;
        }
    }
    x
}

fn first_code(
    logits: &[f32],
    seen: &[bool],
    frame: usize,
    s: SamplingCfg,
    eos: usize,
    suppressed: [usize; 2],
) -> Vec<f32> {
    let mut x: Vec<f32> = logits.to_vec();
    if (s.repetition_penalty - 1.0).abs() > 1e-6 {
        for (v, &was_seen) in x.iter_mut().zip(seen.iter()) {
            if was_seen {
                *v = if *v < 0.0 {
                    *v * s.repetition_penalty
                } else {
                    *v / s.repetition_penalty
                };
            }
        }
    }
    let keep = if frame >= s.min_new_frames && eos < x.len() {
        x[eos]
    } else {
        f32::NEG_INFINITY
    };
    let lo = suppressed[0].min(x.len());
    let hi = suppressed[1].min(x.len());
    for v in &mut x[lo..hi] {
        *v = f32::NEG_INFINITY;
    }
    if eos < x.len() {
        x[eos] = keep;
    }
    let inv_t = 1.0 / s.temperature.max(1e-5);
    for v in &mut x {
        *v *= inv_t;
    }
    top_k_mask(x, s.top_k)
}

fn residual_code(logits: &[f32], s: SamplingCfg) -> Vec<f32> {
    let inv_t = 1.0 / s.sub_temperature.max(1e-5);
    let x: Vec<f32> = logits.iter().map(|&v| v * inv_t).collect();
    top_k_mask(x, s.sub_top_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposes_16_languages_and_8_voices_with_japanese_maya_default() {
        assert_eq!(LIBRA_LANGUAGES.len(), 16);
        assert_eq!(LIBRA_LANGUAGES[0].0, "ja");
        assert_eq!(LIBRA_VOICES.len(), 8);
        assert_eq!(LIBRA_VOICES[0].0, "maya");
    }

    #[test]
    fn synthesizes_real_libra_japanese_maya_if_present() {
        let Some(dir) = auto_detect_libra() else {
            return;
        };
        let mut tts = LibraTts::load(Path::new(&dir)).expect("load Libra-TTS ONNX");
        let audio = tts
            .synthesize("こんにちは", "maya", "ja")
            .expect("Libra-TTS Japanese Maya inference");
        assert!(
            audio.len() > SAMPLE_RATE as usize / 4,
            "Libra audio too short: {}",
            audio.len()
        );
        let peak = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.01, "Libra audio silent (peak={peak})");
    }
}
