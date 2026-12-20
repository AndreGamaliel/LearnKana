//! Optional offline Japanese female Text-to-Speech using `Kokoro-82M-v1.0-ONNX` via ONNX Runtime (`ort`).
//!
//! Runs 100% natively in Rust (no Python, no espeak, no Windows language packs).
//! Model files live outside the git repo (e.g. `C:\Models\kokoro-82m-onnx\`):
//! - `model_q8f16.onnx` (or `model_quantized.onnx` / `model_fp16.onnx` / `model.onnx`)
//! - `tokenizer.json`
//! - `voices/jf_alpha.bin` (and optional `jf_gongitsune.bin`, `jf_nezumi.bin`, `jf_tebukuro.bin`)

use crate::{libra_tts, onnx_ocr};
use ort::{session::Session, value::Tensor};
use serde::Deserialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};
use wana_kana::ConvertJapanese;

/// Kokoro-82M outputs 24 kHz mono PCM float32 audio.
pub const SAMPLE_RATE: u32 = 24_000;

/// Built-in Kokoro Japanese female voices.
pub const JAPANESE_FEMALE_VOICES: &[(&str, &str)] = &[
    ("jf_alpha", "Alpha (Clear, standard)"),
    ("jf_gongitsune", "Gongitsune (Warm, narrative)"),
    ("jf_nezumi", "Nezumi (Soft, gentle)"),
    ("jf_tebukuro", "Tebukuro (Calm, expressive)"),
];

#[derive(Deserialize)]
struct TokenizerFile {
    model: TokenizerModel,
}

#[derive(Deserialize)]
struct TokenizerModel {
    vocab: HashMap<String, i64>,
}

pub struct KokoroTts {
    session: Session,
    vocab: HashMap<String, i64>,
    voices_dir: PathBuf,
    voice_cache: HashMap<String, Vec<f32>>,
    model_path: PathBuf,
    available_voices: Vec<String>,
}

/// Resolve the Kokoro `.onnx` file (accepts either the `.onnx` file or its folder) + `tokenizer.json` + `voices/`.
pub fn resolve_tts_files(path: &Path) -> Result<(PathBuf, PathBuf, PathBuf), String> {
    if !path.exists() {
        return Err(format!("Kokoro TTS path not found: {}", path.display()));
    }
    let onnx_file = if path.is_dir() {
        [
            "model_quantized.onnx",
            "model.onnx",
            "model_fp16.onnx",
            "model_q8f16.onnx",
        ]
        .iter()
        .map(|f| path.join(f))
        .find(|p| p.is_file())
        .ok_or_else(|| format!("No Kokoro .onnx model found in {}", path.display()))?
    } else {
        path.to_path_buf()
    };

    if !onnx_file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
    {
        return Err("Selected TTS file is not an .onnx model.".into());
    }

    let dir = onnx_file
        .parent()
        .ok_or_else(|| "Invalid Kokoro model path.".to_string())?;
    let tok_file = dir.join("tokenizer.json");
    if !tok_file.is_file() {
        return Err(format!("Missing tokenizer.json next to {}", onnx_file.display()));
    }
    let voices_dir = dir.join("voices");
    if !voices_dir.is_dir() {
        return Err(format!("Missing voices/ folder next to {}", onnx_file.display()));
    }
    Ok((onnx_file, tok_file, voices_dir))
}

/// Best-effort lookup preferring `Libra-TTS` (16 languages, 8 voices), falling back to Kokoro-82M.
pub fn auto_detect_best_tts() -> Option<String> {
    libra_tts::auto_detect_libra().or_else(auto_detect_tts)
}

/// Validate either a Libra-TTS folder or a Kokoro-82M ONNX path without loading weights into RAM yet.
pub fn validate_tts_path(path: &Path) -> Result<(PathBuf, &'static str), String> {
    if let Ok(dir) = libra_tts::resolve_libra_dir(path) {
        return Ok((dir, "Libra-TTS (16 langs · 8 voices)"));
    }
    if let Ok((onnx, _, _)) = resolve_tts_files(path) {
        return Ok((onnx, "Kokoro-82M"));
    }
    Err(format!(
        "Not a valid Libra-TTS folder (config.json + tokenizer.json + onnx/*.onnx) or Kokoro ONNX path: {}",
        path.display()
    ))
}

/// Unified offline TTS engine supporting Libra-TTS (primary) and Kokoro-82M (fallback).
pub enum TtsEngine {
    Libra(Box<libra_tts::LibraTts>),
    Kokoro(Box<KokoroTts>),
}

impl TtsEngine {
    pub fn load(path: &Path) -> Result<Self, String> {
        if libra_tts::resolve_libra_dir(path).is_ok() {
            return Ok(Self::Libra(Box::new(libra_tts::LibraTts::load(path)?)));
        }
        Ok(Self::Kokoro(Box::new(KokoroTts::load(path)?)))
    }

    pub fn engine_tag(&self) -> &'static str {
        match self {
            Self::Libra(_) => "libra",
            Self::Kokoro(_) => "kokoro",
        }
    }

    pub fn synthesize(&mut self, text: &str, voice: &str, lang: &str) -> Result<Vec<f32>, String> {
        self.synthesize_streaming(text, voice, lang, |_| {})
    }

    /// Synthesize and stream PCM chunks via `on_chunk` as soon as they are decoded.
    pub fn synthesize_streaming<F>(
        &mut self,
        text: &str,
        voice: &str,
        lang: &str,
        mut on_chunk: F,
    ) -> Result<Vec<f32>, String>
    where
        F: FnMut(&[f32]),
    {
        match self {
            Self::Libra(l) => l.synthesize_streaming(text, voice, lang, on_chunk),
            Self::Kokoro(k) => {
                let pcm = k.synthesize(text, voice, 0.95)?;
                on_chunk(&pcm);
                Ok(pcm)
            }
        }
    }
}

/// Default persistent disk audio cache directory (`%APPDATA%\LearnKana\tts_cache` on Windows).
pub fn default_cache_dir() -> Option<PathBuf> {
    dirs::data_dir().map(|d| d.join("LearnKana").join("tts_cache"))
}

fn cache_file_path(dir: &Path, engine_tag: &str, lang: &str, voice: &str, text: &str) -> PathBuf {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in [engine_tag, lang, voice, text] {
        for b in part.as_bytes() {
            hash ^= *b as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    dir.join(format!("{engine_tag}_{hash:016x}.pcm16"))
}

/// Load a cached 24 kHz mono PCM clip from disk (raw little-endian i16 converted back to f32).
pub fn load_cached_pcm(
    cache_dir: &Path,
    engine_tag: &str,
    lang: &str,
    voice: &str,
    text: &str,
) -> Option<Vec<f32>> {
    let path = cache_file_path(cache_dir, engine_tag, lang, voice, text);
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 4 || !bytes.len().is_multiple_of(2) {
        return None;
    }
    let samples: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b) as f32 / 32768.0)
        .collect();
    Some(samples)
}

/// Save a 24 kHz mono f32 PCM clip to disk as compact i16 samples for instant future replay.
pub fn save_cached_pcm(
    cache_dir: &Path,
    engine_tag: &str,
    lang: &str,
    voice: &str,
    text: &str,
    samples: &[f32],
) {
    if samples.is_empty() {
        return;
    }
    if std::fs::create_dir_all(cache_dir).is_err() {
        return;
    }
    let path = cache_file_path(cache_dir, engine_tag, lang, voice, text);
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    let tmp = path.with_extension("pcm16.tmp");
    if std::fs::write(&tmp, &bytes).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

/// Best-effort lookup for `kokoro-82m-onnx` in common local model directories.
pub fn auto_detect_tts() -> Option<String> {
    let mut dirs_to_check: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Models\kokoro-82m-onnx"),
        PathBuf::from(r"C:\Models\kokoro"),
    ];
    if let Some(home) = dirs::home_dir() {
        dirs_to_check.push(home.join("Models").join("kokoro-82m-onnx"));
        dirs_to_check.push(home.join("models").join("kokoro-82m-onnx"));
    }
    if let Some(dl) = dirs::download_dir() {
        dirs_to_check.push(dl.join("kokoro-82m-onnx"));
    }
    for dir in dirs_to_check {
        if let Ok((onnx_file, _, _)) = resolve_tts_files(&dir) {
            return Some(onnx_file.display().to_string());
        }
    }
    None
}

impl KokoroTts {
    pub fn load(path: &Path) -> Result<Self, String> {
        let (onnx_file, tok_file, voices_dir) = resolve_tts_files(path)?;

        let tok_raw = std::fs::read_to_string(&tok_file)
            .map_err(|e| format!("Could not read tokenizer.json: {e}"))?;
        let tok: TokenizerFile = serde_json::from_str(&tok_raw)
            .map_err(|e| format!("Invalid Kokoro tokenizer.json: {e}"))?;

        let mut available_voices = Vec::new();
        if let Ok(entries) = std::fs::read_dir(&voices_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case("bin"))
                {
                    if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                        available_voices.push(stem.to_string());
                    }
                }
            }
        }
        available_voices.sort();
        if available_voices.is_empty() {
            return Err("No voice .bin files found in voices/ folder.".into());
        }

        let env = onnx_ocr::ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| format!("ONNX TTS init failed: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("ONNX TTS threads failed: {e}"))?
            .commit_from_file(&onnx_file)
            .map_err(|e| format!("Could not load Kokoro ONNX model: {e}"))?;

        Ok(Self {
            session,
            vocab: tok.model.vocab,
            voices_dir,
            voice_cache: HashMap::new(),
            model_path: onnx_file,
            available_voices,
        })
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn available_voices(&self) -> &[String] {
        &self.available_voices
    }

    fn load_voice(&mut self, voice_name: &str) -> Result<&[f32], String> {
        let name = if self.available_voices.iter().any(|v| v == voice_name) {
            voice_name.to_string()
        } else {
            self.available_voices
                .first()
                .cloned()
                .ok_or_else(|| "No Kokoro voices installed.".to_string())?
        };
        if !self.voice_cache.contains_key(&name) {
            let p = self.voices_dir.join(format!("{name}.bin"));
            let bytes =
                std::fs::read(&p).map_err(|e| format!("Could not read voice {}: {e}", p.display()))?;
            if bytes.len() < 256 * 4 || !bytes.len().is_multiple_of(4) {
                return Err(format!("Invalid Kokoro voice file: {}", p.display()));
            }
            let floats: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            self.voice_cache.insert(name.clone(), floats);
        }
        Ok(self.voice_cache.get(&name).unwrap().as_slice())
    }

    /// Synthesize Japanese kana (or romaji) text into 24 kHz mono f32 PCM samples.
    pub fn synthesize(
        &mut self,
        text: &str,
        voice_name: &str,
        speed: f32,
    ) -> Result<Vec<f32>, String> {
        let ipa = japanese_to_kokoro_ipa(text);
        let mut ids: Vec<i64> = Vec::with_capacity(ipa.chars().count() + 2);
        ids.push(0);
        for ch in ipa.chars() {
            let s = ch.to_string();
            if let Some(&id) = self.vocab.get(&s) {
                ids.push(id);
            }
        }
        // Kokoro v1.0 supports up to 510 phoneme tokens per pass.
        if ids.len() > 511 {
            ids.truncate(511);
        }
        ids.push(0);
        if ids.len() <= 2 {
            return Err("No speakable Japanese kana found in text.".into());
        }

        let phoneme_len = ids.len() - 2;
        let style_slice: Vec<f32> = {
            let voice = self.load_voice(voice_name)?;
            let max_rows = voice.len() / 256;
            let row = phoneme_len.min(max_rows.saturating_sub(1));
            voice[row * 256..(row + 1) * 256].to_vec()
        };

        let seq_len = ids.len();
        let input_ids = Tensor::from_array(([1usize, seq_len], ids))
            .map_err(|e| format!("TTS input_ids error: {e}"))?;
        let style = Tensor::from_array(([1usize, 256usize], style_slice))
            .map_err(|e| format!("TTS style error: {e}"))?;
        let spd = Tensor::from_array(([1usize], vec![speed.clamp(0.5, 2.0)]))
            .map_err(|e| format!("TTS speed error: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "style" => style,
                "speed" => spd
            ])
            .map_err(|e| format!("Kokoro ONNX inference failed: {e}"))?;

        let (_shape, audio) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Kokoro waveform extract failed: {e}"))?;
        Ok(audio.to_vec())
    }
}

/// Convert Japanese Hiragana / Katakana (or romaji fallback) into Kokoro v1.0 IPA phonemes
/// matching `misaki/cutlet.py`'s exact `HEPBURN` table.
pub fn japanese_to_kokoro_ipa(text: &str) -> String {
    // Normalize Katakana & ASCII romaji to Hiragana while keeping Japanese punctuation & spaces.
    let mut hira = String::with_capacity(text.len());
    let mut ascii_buf = String::new();

    let flush_ascii = |buf: &mut String, out: &mut String| {
        if !buf.is_empty() {
            out.push_str(&buf.to_hiragana());
            buf.clear();
        }
    };

    for ch in text.chars() {
        if ch.is_ascii_alphabetic() || ch == '\'' || ch == '-' {
            ascii_buf.push(ch);
            continue;
        }
        flush_ascii(&mut ascii_buf, &mut hira);
        // Convert Katakana (ァ..ヶ) to Hiragana (ぁ..ゖ) directly so long-vowel ー stays intact.
        let code = ch as u32;
        if (0x30A1..=0x30F6).contains(&code) {
            if let Some(h) = char::from_u32(code - 0x60) {
                hira.push(h);
                continue;
            }
        }
        hira.push(ch);
    }
    flush_ascii(&mut ascii_buf, &mut hira);

    let chars: Vec<char> = hira.chars().collect();
    let mut out = String::with_capacity(chars.len() * 3);
    let mut i = 0usize;

    while i < chars.len() {
        // Try 2-character digraphs first (きゃ, しゃ, ちゅ, ふぁ, etc.)
        if i + 1 < chars.len() {
            let pair = [chars[i], chars[i + 1]];
            if let Some(ipa) = map_digraph(pair[0], pair[1]) {
                out.push_str(ipa);
                i += 2;
                continue;
            }
        }

        let c = chars[i];
        match c {
            'っ' => out.push('ʔ'),
            'ん' => out.push('ɴ'),
            'ー' => out.push('ː'),
            '。' | '.' => out.push('.'),
            '、' | ',' | '，' => out.push(','),
            '？' | '?' => out.push('?'),
            '！' | '!' => out.push('!'),
            ' ' | '\u{3000}' | '・' => out.push(' '),
            '～' | '〜' | '—' => out.push('—'),
            _ => {
                if let Some(ipa) = map_single_hira(c) {
                    out.push_str(ipa);
                }
            }
        }
        i += 1;
    }

    out.trim().to_string()
}

fn map_digraph(a: char, b: char) -> Option<&'static str> {
    Some(match (a, b) {
        ('い', 'ぇ') => "je",
        ('う', 'ぃ') => "βi",
        ('う', 'ぇ') => "βe",
        ('う', 'ぉ') => "βo",
        ('き', 'ぇ') => "kʲe",
        ('き', 'ゃ') => "kʲa",
        ('き', 'ゅ') => "kʲɨ",
        ('き', 'ょ') => "kʲo",
        ('ぎ', 'ゃ') => "ɡʲa",
        ('ぎ', 'ゅ') => "ɡʲɨ",
        ('ぎ', 'ょ') => "ɡʲo",
        ('く', 'ぁ') => "kᵝa",
        ('く', 'ぃ') => "kᵝi",
        ('く', 'ぇ') => "kᵝe",
        ('く', 'ぉ') => "kᵝo",
        ('ぐ', 'ぁ') => "ɡᵝa",
        ('ぐ', 'ぃ') => "ɡᵝi",
        ('ぐ', 'ぇ') => "ɡᵝe",
        ('ぐ', 'ぉ') => "ɡᵝo",
        ('し', 'ぇ') => "ɕe",
        ('し', 'ゃ') => "ɕa",
        ('し', 'ゅ') => "ɕɨ",
        ('し', 'ょ') => "ɕo",
        ('じ', 'ぇ') => "ʥe",
        ('じ', 'ゃ') => "ʥa",
        ('じ', 'ゅ') => "ʥɨ",
        ('じ', 'ょ') => "ʥo",
        ('ち', 'ぇ') => "ʨe",
        ('ち', 'ゃ') => "ʨa",
        ('ち', 'ゅ') => "ʨɨ",
        ('ち', 'ょ') => "ʨo",
        ('ぢ', 'ゃ') => "ʥa",
        ('ぢ', 'ゅ') => "ʥɨ",
        ('ぢ', 'ょ') => "ʥo",
        ('つ', 'ぁ') => "ʦa",
        ('つ', 'ぃ') => "ʦʲi",
        ('つ', 'ぇ') => "ʦe",
        ('つ', 'ぉ') => "ʦo",
        ('て', 'ぃ') => "tʲi",
        ('て', 'ゅ') => "tʲɨ",
        ('で', 'ぃ') => "dʲi",
        ('で', 'ゅ') => "dʲɨ",
        ('と', 'ぅ') => "tɯ",
        ('ど', 'ぅ') => "dɯ",
        ('に', 'ぇ') => "ɲe",
        ('に', 'ゃ') => "ɲa",
        ('に', 'ゅ') => "ɲɨ",
        ('に', 'ょ') => "ɲo",
        ('ひ', 'ぇ') => "çe",
        ('ひ', 'ゃ') => "ça",
        ('ひ', 'ゅ') => "çɨ",
        ('ひ', 'ょ') => "ço",
        ('び', 'ゃ') => "bʲa",
        ('び', 'ゅ') => "bʲɨ",
        ('び', 'ょ') => "bʲo",
        ('ぴ', 'ゃ') => "pʲa",
        ('ぴ', 'ゅ') => "pʲɨ",
        ('ぴ', 'ょ') => "pʲo",
        ('ふ', 'ぁ') => "ɸa",
        ('ふ', 'ぃ') => "ɸʲi",
        ('ふ', 'ぇ') => "ɸe",
        ('ふ', 'ぉ') => "ɸo",
        ('ふ', 'ゅ') => "ɸʲɨ",
        ('ふ', 'ょ') => "ɸʲo",
        ('み', 'ゃ') => "mʲa",
        ('み', 'ゅ') => "mʲɨ",
        ('み', 'ょ') => "mʲo",
        ('り', 'ゃ') => "ɾʲa",
        ('り', 'ゅ') => "ɾʲɨ",
        ('り', 'ょ') => "ɾʲo",
        ('ゔ', 'ぁ') => "va",
        ('ゔ', 'ぃ') => "vʲi",
        ('ゔ', 'ぇ') => "ve",
        ('ゔ', 'ぉ') => "vo",
        ('ゔ', 'ゅ') => "bʲɨ",
        ('ゔ', 'ょ') => "bʲo",
        _ => return None,
    })
}

fn map_single_hira(c: char) -> Option<&'static str> {
    Some(match c {
        'ぁ' | 'あ' => "a",
        'ぃ' | 'い' | 'ゐ' => "i",
        'ぅ' | 'う' => "ɯ",
        'ぇ' | 'え' | 'ゑ' => "e",
        'ぉ' | 'お' | 'を' => "o",
        'か' | 'ゕ' => "ka",
        'が' => "ɡa",
        'き' => "kʲi",
        'ぎ' => "ɡʲi",
        'く' => "kɯ",
        'ぐ' => "ɡɯ",
        'け' | 'ゖ' => "ke",
        'げ' => "ɡe",
        'こ' => "ko",
        'ご' => "ɡo",
        'さ' => "sa",
        'ざ' => "ʣa",
        'し' => "ɕi",
        'じ' | 'ぢ' => "ʥi",
        'す' => "sɨ",
        'ず' | 'づ' => "zɨ",
        'せ' => "se",
        'ぜ' => "ʣe",
        'そ' => "so",
        'ぞ' => "ʣo",
        'た' => "ta",
        'だ' => "da",
        'ち' => "ʨi",
        'つ' => "ʦɨ",
        'て' => "te",
        'で' => "de",
        'と' => "to",
        'ど' => "do",
        'な' => "na",
        'に' => "ɲi",
        'ぬ' => "nɯ",
        'ね' => "ne",
        'の' => "no",
        'は' => "ha",
        'ば' => "ba",
        'ぱ' => "pa",
        'ひ' => "çi",
        'び' => "bʲi",
        'ぴ' => "pʲi",
        'ふ' => "ɸɯ",
        'ぶ' => "bɯ",
        'ぷ' => "pɯ",
        'へ' => "he",
        'べ' => "be",
        'ぺ' => "pe",
        'ほ' => "ho",
        'ぼ' => "bo",
        'ぽ' => "po",
        'ま' => "ma",
        'み' => "mʲi",
        'む' => "mɯ",
        'め' => "me",
        'も' => "mo",
        'ゃ' | 'や' => "ja",
        'ゅ' | 'ゆ' => "jɯ",
        'ょ' | 'よ' => "jo",
        'ら' => "ɾa",
        'り' => "ɾʲi",
        'る' => "ɾɯ",
        'れ' => "ɾe",
        'ろ' => "ɾo",
        'ゎ' | 'わ' => "βa",
        'ゔ' => "vɯ",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_kana_and_romaji_to_kokoro_ipa() {
        assert_eq!(japanese_to_kokoro_ipa("こんにちは"), "koɴɲiʨiha");
        assert_eq!(japanese_to_kokoro_ipa("ありがとう"), "aɾʲiɡatoɯ");
        assert_eq!(japanese_to_kokoro_ipa("カフェ"), "kaɸe");
        assert_eq!(japanese_to_kokoro_ipa("がっこう"), "ɡaʔkoɯ");
    }

    #[test]
    fn disk_pcm_cache_roundtrip() {
        let dir = std::env::temp_dir().join(format!("learnkana-tts-cache-{}", std::process::id()));
        let orig = vec![0.0f32, 0.5, -0.5, 0.99, -0.99];
        save_cached_pcm(&dir, "libra", "ja", "maya", "こんにちは", &orig);
        let loaded = load_cached_pcm(&dir, "libra", "ja", "maya", "こんにちは").unwrap();
        assert_eq!(loaded.len(), orig.len());
        for (a, b) in orig.iter().zip(loaded.iter()) {
            assert!((a - b).abs() < 0.001, "{a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn synthesizes_real_kokoro_audio_if_present() {
        let Some(model_path) = auto_detect_tts() else {
            return;
        };
        let mut tts = KokoroTts::load(Path::new(&model_path)).expect("load Kokoro ONNX");
        let audio = tts
            .synthesize("こんにちは", "jf_alpha", 1.0)
            .expect("Kokoro TTS inference");
        assert!(audio.len() > SAMPLE_RATE as usize / 4, "audio too short: {}", audio.len());
        let peak = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.01, "audio appears silent (peak={peak})");
    }
}
