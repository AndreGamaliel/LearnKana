//! User settings, stored as JSON in the platform config directory
//! (`%APPDATA%\LearnKana\settings.json` on Windows).

use serde::{Deserialize, Serialize};
use std::{fs, io, path::{Path, PathBuf}};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    System,
    Light,
    Dark,
}

impl ThemeMode {
    pub fn to_index(self) -> i32 {
        match self {
            ThemeMode::System => 0,
            ThemeMode::Light => 1,
            ThemeMode::Dark => 2,
        }
    }

    pub fn from_index(i: i32) -> Self {
        match i {
            1 => ThemeMode::Light,
            2 => ThemeMode::Dark,
            _ => ThemeMode::System,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub theme: ThemeMode,
    /// Accent color as `#RRGGBB`.
    pub accent: String,
    /// Text scale, 1.0 = normal.
    pub font_scale: f32,
    pub high_contrast: bool,
    pub show_guide: bool,
    pub show_romaji: bool,
    pub show_reading: bool,
    pub brush_size: f32,
    pub stabilizer: f32,
    /// Default root folder scanned for local models (`.gguf`, ONNX OCR, Libra-TTS, Kokoro).
    pub models_dir: String,
    /// Default folder scanned for `llama.cpp` binaries (`llama-cli.exe`, `llama-mtmd-cli.exe`).
    pub llama_dir: String,
    /// Optional path to a user-downloaded `.gguf` model for offline AI grammar help.
    pub ai_model_path: String,
    /// Optional path to `llama-cli` / `llama-cli.exe` (empty = search PATH).
    pub ai_runner_path: String,
    /// Optional path to a multimodal projector `.gguf` (`mmproj*.gguf`) for Vision AI handwriting checks.
    pub ai_mmproj_path: String,
    /// Optional path to `LT8/japanese-handwriting-onnx` (`model.fp16.onnx`) for 3,082-class Japanese OCR.
    pub ai_onnx_path: String,
    /// Optional path to TTS model (Libra-TTS folder `C:\Models\libra-tts` or Kokoro `.onnx`).
    pub tts_model_path: String,
    /// Selected TTS voice name (Libra default: `maya`, plus `nina`, `sofia`, `aliya`, `omar`, `jon`, `bob`, `sam`).
    pub tts_voice: String,
    /// Selected TTS language code (default: `ja`; supports all 16 Libra-TTS languages).
    pub tts_lang: String,
    /// TTS playback speed (`1.0` = normal, `0.75` = slow learner mode).
    pub tts_speed: f32,
    /// Automatically warm up `llama-server` in GPU VRAM on startup when configured.
    pub ai_auto_warm: bool,
    /// Pass Flash Attention (`-fa on`) + KV cache quantization (`-ctk q8_0 -ctv q8_0`) to `llama-server`.
    pub ai_fast_vulkan: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::System,
            accent: "#5E9C94".to_string(),
            font_scale: 1.0,
            high_contrast: false,
            show_guide: true,
            show_romaji: true,
            show_reading: true,
            brush_size: 14.0,
            stabilizer: 0.4,
            models_dir: if cfg!(windows) {
                r"C:\Models".to_string()
            } else {
                String::new()
            },
            llama_dir: if cfg!(windows) {
                r"C:\Tools\llama-cpp".to_string()
            } else {
                String::new()
            },
            ai_model_path: String::new(),
            ai_runner_path: String::new(),
            ai_mmproj_path: String::new(),
            ai_onnx_path: String::new(),
            tts_model_path: String::new(),
            tts_voice: "maya".to_string(),
            tts_lang: "ja".to_string(),
            tts_speed: 1.0,
            ai_auto_warm: false,
            ai_fast_vulkan: true,
        }
    }
}

impl Settings {
    /// Keep every value inside a sane range (guards against hand-edited files).
    pub fn sanitized(mut self) -> Self {
        self.font_scale = self.font_scale.clamp(0.8, 1.6);
        self.brush_size = self.brush_size.clamp(4.0, 60.0);
        self.stabilizer = self.stabilizer.clamp(0.0, 1.0);
        self.tts_speed = self.tts_speed.clamp(0.6, 1.25);
        if parse_hex(&self.accent).is_none() {
            self.accent = Settings::default().accent;
        }
        self
    }

    pub fn default_path() -> Option<PathBuf> {
        dirs::config_dir().map(|d| d.join("LearnKana").join("settings.json"))
    }

    /// Load settings; a missing or broken file yields the defaults.
    pub fn load(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str::<Settings>(&s).ok())
            .unwrap_or_default()
            .sanitized()
    }

    /// Save atomically (write a temp file, then rename).
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        let json = serde_json::to_string_pretty(self).map_err(io::Error::other)?;
        fs::write(&tmp, json)?;
        fs::rename(&tmp, path)
    }
}

/// Parse `#RRGGBB` (the leading `#` is optional).
pub fn parse_hex(s: &str) -> Option<(u8, u8, u8)> {
    let s = s.trim().trim_start_matches('#');
    if s.len() != 6 || !s.is_ascii() {
        return None;
    }
    let v = u32::from_str_radix(s, 16).ok()?;
    Some(((v >> 16) as u8, (v >> 8) as u8, v as u8))
}

pub fn to_hex(r: u8, g: u8, b: u8) -> String {
    format!("#{r:02X}{g:02X}{b:02X}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_roundtrip() {
        assert_eq!(parse_hex("#5E9C94"), Some((0x5E, 0x9C, 0x94)));
        assert_eq!(parse_hex("5e9c94"), Some((0x5E, 0x9C, 0x94)));
        assert_eq!(parse_hex("#12345"), None);
        assert_eq!(parse_hex("#GGGGGG"), None);
        assert_eq!(to_hex(0x5E, 0x9C, 0x94), "#5E9C94");
    }

    #[test]
    fn partial_json_uses_defaults() {
        let s: Settings = serde_json::from_str(r#"{"theme":"dark"}"#).unwrap();
        assert_eq!(s.theme, ThemeMode::Dark);
        assert_eq!(s.brush_size, 14.0);
    }

    #[test]
    fn sanitize_clamps_values() {
        let s = Settings {
            font_scale: 9.0,
            brush_size: -3.0,
            accent: "nope".into(),
            ..Settings::default()
        }
        .sanitized();
        assert_eq!(s.font_scale, 1.6);
        assert_eq!(s.brush_size, 4.0);
        assert_eq!(s.accent, "#5E9C94");
    }

    #[test]
    fn save_and_load() {
        let dir = std::env::temp_dir().join(format!("learnkana-test-{}", std::process::id()));
        let path = dir.join("settings.json");
        let s = Settings {
            theme: ThemeMode::Light,
            high_contrast: true,
            ..Settings::default()
        };
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path), s);
        let _ = fs::remove_dir_all(dir);
    }
}
