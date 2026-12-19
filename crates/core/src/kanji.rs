//! Starter N5 kanji entries (loaded from `content/starter_kanji.toml`).
//! Full KANJIDIC2 lookup can also be queried from `dictionary.db` once built.

use serde::Deserialize;

const STARTER_KANJI_TOML: &str = include_str!("../../../content/starter_kanji.toml");

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct KanjiEntry {
    pub literal: String,
    pub meanings: String,
    #[serde(default)]
    pub on_readings: String,
    #[serde(default)]
    pub kun_readings: String,
    pub strokes: u8,
    #[serde(default)]
    pub jlpt: u8,
    #[serde(default)]
    pub examples: String,
}

#[derive(Deserialize)]
struct KanjiFile {
    kanji: Vec<KanjiEntry>,
}

pub fn load_starter_kanji() -> Vec<KanjiEntry> {
    toml::from_str::<KanjiFile>(STARTER_KANJI_TOML)
        .map(|f| f.kanji)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_starter_kanji() {
        let list = load_starter_kanji();
        assert!(list.len() >= 20);
        assert!(list.iter().any(|k| k.literal == "日" && k.strokes == 4));
    }
}
