//! Offline Japanese dictionary, common words, and everyday sentences (SQLite + FTS5).
//!
//! Uses a shared schema for `dictionary.db` (which `tools/data-builder` will populate
//! from JMdict, KANJIDIC2, and Tatoeba). When no `dictionary.db` file is present yet,
//! seeds an in-memory database from the editable TOML files in `content/` so all
//! lookup, common-word, and sentence screens work immediately offline.

use rusqlite::{params, Connection};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use wana_kana::ConvertJapanese;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const STARTER_WORDS_TOML: &str = include_str!("../../../content/starter_words.toml");
const STARTER_SENTENCES_TOML: &str = include_str!("../../../content/starter_sentences.toml");

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct WordEntry {
    #[serde(default)]
    pub kanji: String,
    pub reading: String,
    pub romaji: String,
    pub meaning: String,
    #[serde(default)]
    pub pos: String,
    #[serde(default)]
    pub jlpt: u8,
    #[serde(default)]
    pub topic: String,
    #[serde(default = "default_rank")]
    pub freq_rank: u32,
}

fn default_rank() -> u32 {
    999_999
}

impl WordEntry {
    /// Primary Japanese display form (kanji if present, otherwise kana reading).
    pub fn display_jp(&self) -> &str {
        if self.kanji.is_empty() {
            &self.reading
        } else {
            &self.kanji
        }
    }

    /// True if kanji differs from the kana reading (so showing reading/furigana adds info).
    pub fn has_distinct_reading(&self) -> bool {
        !self.kanji.is_empty() && self.kanji != self.reading
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct SentenceEntry {
    pub japanese: String,
    pub reading: String,
    pub romaji: String,
    pub english: String,
    #[serde(default)]
    pub topic: String,
    #[serde(default)]
    pub jlpt: u8,
    #[serde(default = "default_attribution")]
    pub attribution: String,
}

fn default_attribution() -> String {
    "LearnKana Starter".to_string()
}

#[derive(Deserialize)]
struct StarterWordsFile {
    words: Vec<WordEntry>,
}

#[derive(Deserialize)]
struct StarterSentencesFile {
    sentences: Vec<SentenceEntry>,
}

pub struct Dictionary {
    conn: Connection,
    starter: bool,
}

impl Dictionary {
    /// Shared SQLite schema (used both by the app's starter DB and future `tools/data-builder`).
    pub fn create_schema(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS words (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kanji TEXT NOT NULL,
                reading TEXT NOT NULL,
                romaji TEXT NOT NULL,
                meaning TEXT NOT NULL,
                pos TEXT NOT NULL,
                jlpt INTEGER NOT NULL DEFAULT 0,
                topic TEXT NOT NULL DEFAULT '',
                freq_rank INTEGER NOT NULL DEFAULT 999999
            );
            CREATE INDEX IF NOT EXISTS idx_words_rank ON words(freq_rank);
            CREATE INDEX IF NOT EXISTS idx_words_topic ON words(topic, freq_rank);
            CREATE INDEX IF NOT EXISTS idx_words_reading ON words(reading);
            CREATE INDEX IF NOT EXISTS idx_words_kanji ON words(kanji);

            CREATE VIRTUAL TABLE IF NOT EXISTS words_fts USING fts5(
                kanji, reading, romaji, meaning,
                content='words', content_rowid='id'
            );

            CREATE TABLE IF NOT EXISTS sentences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                japanese TEXT NOT NULL,
                reading TEXT NOT NULL,
                romaji TEXT NOT NULL,
                english TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT '',
                jlpt INTEGER NOT NULL DEFAULT 0,
                attribution TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_sentences_topic ON sentences(topic, id);

            CREATE TABLE IF NOT EXISTS kanji (
                literal TEXT PRIMARY KEY,
                meanings TEXT NOT NULL,
                on_readings TEXT NOT NULL,
                kun_readings TEXT NOT NULL,
                strokes INTEGER NOT NULL,
                jlpt INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );",
        )?;
        Ok(())
    }

    /// Rebuild the FTS5 index from the `words` table.
    pub fn rebuild_fts(conn: &Connection) -> Result<()> {
        conn.execute("INSERT INTO words_fts(words_fts) VALUES('rebuild')", [])?;
        Ok(())
    }

    /// Open an existing `dictionary.db` file on disk.
    pub fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)?;
        Ok(Self { conn, starter: false })
    }

    /// Build an in-memory database seeded from `content/starter_*.toml`.
    pub fn open_starter() -> Result<Self> {
        let mut conn = Connection::open_in_memory()?;
        Self::create_schema(&conn)?;

        let words_file: StarterWordsFile = toml::from_str(STARTER_WORDS_TOML)?;
        let sentences_file: StarterSentencesFile = toml::from_str(STARTER_SENTENCES_TOML)?;

        let tx = conn.transaction()?;
        for w in &words_file.words {
            tx.execute(
                "INSERT INTO words (kanji, reading, romaji, meaning, pos, jlpt, topic, freq_rank)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![w.kanji, w.reading, w.romaji, w.meaning, w.pos, w.jlpt, w.topic, w.freq_rank],
            )?;
        }
        for s in &sentences_file.sentences {
            tx.execute(
                "INSERT INTO sentences (japanese, reading, romaji, english, topic, jlpt, attribution)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![s.japanese, s.reading, s.romaji, s.english, s.topic, s.jlpt, s.attribution],
            )?;
        }
        tx.execute("INSERT INTO meta (key, value) VALUES ('source', 'starter')", [])?;
        tx.commit()?;
        Self::rebuild_fts(&conn)?;

        Ok(Self { conn, starter: true })
    }

    /// Open `dictionary.db` if it exists on disk; otherwise fall back to the built-in starter pack.
    pub fn open_or_starter(path: Option<&Path>) -> Result<Self> {
        if let Some(p) = path {
            if p.exists() {
                if let Ok(db) = Self::open(p) {
                    if db.word_count().unwrap_or(0) > 0 {
                        return Ok(db);
                    }
                }
            }
        }
        Self::open_starter()
    }

    pub fn is_starter(&self) -> bool {
        self.starter
    }

    pub fn default_path() -> Option<PathBuf> {
        dirs::data_dir().map(|d| d.join("LearnKana").join("dictionary.db"))
    }

    pub fn word_count(&self) -> Result<usize> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM words", [], |r| r.get(0))?;
        Ok(n.max(0) as usize)
    }

    pub fn sentence_count(&self) -> Result<usize> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM sentences", [], |r| r.get(0))?;
        Ok(n.max(0) as usize)
    }

    pub fn word_topics(&self) -> Result<Vec<String>> {
        let mut st = self.conn.prepare(
            "SELECT topic FROM words WHERE topic != '' GROUP BY topic ORDER BY MIN(freq_rank)",
        )?;
        let rows = st.query_map([], |r| r.get::<_, String>(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn sentence_topics(&self) -> Result<Vec<String>> {
        let mut st = self.conn.prepare(
            "SELECT topic FROM sentences WHERE topic != '' GROUP BY topic ORDER BY MIN(id)",
        )?;
        let rows = st.query_map([], |r| r.get::<_, String>(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Common words ordered by frequency rank, optionally filtered by topic.
    pub fn common_words(&self, topic: Option<&str>, limit: usize) -> Result<Vec<WordEntry>> {
        let limit = limit as i64;
        if let Some(t) = topic.filter(|s| !s.is_empty()) {
            let mut st = self.conn.prepare(
                "SELECT kanji, reading, romaji, meaning, pos, jlpt, topic, freq_rank
                 FROM words WHERE topic = ?1 ORDER BY freq_rank, id LIMIT ?2",
            )?;
            let rows = st.query_map(params![t, limit], row_to_word)?;
            Ok(rows.collect::<std::result::Result<_, _>>()?)
        } else {
            let mut st = self.conn.prepare(
                "SELECT kanji, reading, romaji, meaning, pos, jlpt, topic, freq_rank
                 FROM words ORDER BY freq_rank, id LIMIT ?1",
            )?;
            let rows = st.query_map([limit], row_to_word)?;
            Ok(rows.collect::<std::result::Result<_, _>>()?)
        }
    }

    /// Search words by English, romaji, hiragana, katakana, or kanji.
    pub fn search_words(&self, query: &str, limit: usize) -> Result<Vec<WordEntry>> {
        let q = query.trim();
        if q.is_empty() {
            return self.common_words(None, limit);
        }

        let q_lower = q.to_lowercase();
        let hira = q_lower.to_hiragana();
        let like_raw = format!("%{q_lower}%");
        let like_hira = format!("%{hira}%");
        let fts_query = build_fts_query(&q_lower);
        let limit = limit as i64;

        // Combine FTS5 prefix hits (fast for English/romaji tokens) with direct kanji/reading
        // matches (handles Japanese substrings and romaji->hiragana queries).
        let sql = if fts_query.is_some() {
            "SELECT w.kanji, w.reading, w.romaji, w.meaning, w.pos, w.jlpt, w.topic, w.freq_rank
             FROM words w
             WHERE w.id IN (SELECT rowid FROM words_fts WHERE words_fts MATCH ?1)
                OR w.kanji LIKE ?2
                OR w.reading LIKE ?2
                OR w.reading LIKE ?3
                OR LOWER(w.romaji) LIKE ?2
                OR LOWER(w.meaning) LIKE ?2
             ORDER BY
                CASE
                    WHEN w.kanji = ?4 OR w.reading = ?4 OR w.reading = ?5 OR LOWER(w.romaji) = ?6 THEN 0
                    WHEN w.kanji LIKE ?4 || '%' OR w.reading LIKE ?5 || '%' OR LOWER(w.romaji) LIKE ?6 || '%' THEN 1
                    ELSE 2
                END,
                w.freq_rank, w.id
             LIMIT ?7"
        } else {
            "SELECT w.kanji, w.reading, w.romaji, w.meaning, w.pos, w.jlpt, w.topic, w.freq_rank
             FROM words w
             WHERE w.kanji LIKE ?2
                OR w.reading LIKE ?2
                OR w.reading LIKE ?3
                OR LOWER(w.romaji) LIKE ?2
                OR LOWER(w.meaning) LIKE ?2
             ORDER BY
                CASE
                    WHEN w.kanji = ?4 OR w.reading = ?4 OR w.reading = ?5 OR LOWER(w.romaji) = ?6 THEN 0
                    ELSE 1
                END,
                w.freq_rank, w.id
             LIMIT ?7"
        };

        let fts_arg = fts_query.unwrap_or_default();
        let mut st = self.conn.prepare(sql)?;
        let rows = st.query_map(
            params![fts_arg, like_raw, like_hira, q, hira, q_lower, limit],
            row_to_word,
        )?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Everyday sentences, optionally filtered by topic.
    pub fn sentences(&self, topic: Option<&str>, limit: usize) -> Result<Vec<SentenceEntry>> {
        let limit = limit as i64;
        if let Some(t) = topic.filter(|s| !s.is_empty()) {
            let mut st = self.conn.prepare(
                "SELECT japanese, reading, romaji, english, topic, jlpt, attribution
                 FROM sentences WHERE topic = ?1 ORDER BY id LIMIT ?2",
            )?;
            let rows = st.query_map(params![t, limit], row_to_sentence)?;
            Ok(rows.collect::<std::result::Result<_, _>>()?)
        } else {
            let mut st = self.conn.prepare(
                "SELECT japanese, reading, romaji, english, topic, jlpt, attribution
                 FROM sentences ORDER BY id LIMIT ?1",
            )?;
            let rows = st.query_map([limit], row_to_sentence)?;
            Ok(rows.collect::<std::result::Result<_, _>>()?)
        }
    }

    /// Search everyday sentences by Japanese, reading, romaji, or English.
    pub fn search_sentences(&self, query: &str, limit: usize) -> Result<Vec<SentenceEntry>> {
        let q = query.trim();
        if q.is_empty() {
            return self.sentences(None, limit);
        }
        let q_lower = q.to_lowercase();
        let hira = q_lower.to_hiragana();
        let like_raw = format!("%{q_lower}%");
        let like_hira = format!("%{hira}%");
        let mut st = self.conn.prepare(
            "SELECT japanese, reading, romaji, english, topic, jlpt, attribution
             FROM sentences
             WHERE japanese LIKE ?1 OR reading LIKE ?1 OR reading LIKE ?2
                OR LOWER(romaji) LIKE ?1 OR LOWER(english) LIKE ?1
             ORDER BY id LIMIT ?3",
        )?;
        let rows = st.query_map(params![like_raw, like_hira, limit as i64], row_to_sentence)?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }
}

fn row_to_word(r: &rusqlite::Row<'_>) -> rusqlite::Result<WordEntry> {
    Ok(WordEntry {
        kanji: r.get(0)?,
        reading: r.get(1)?,
        romaji: r.get(2)?,
        meaning: r.get(3)?,
        pos: r.get(4)?,
        jlpt: r.get(5)?,
        topic: r.get(6)?,
        freq_rank: r.get(7)?,
    })
}

fn row_to_sentence(r: &rusqlite::Row<'_>) -> rusqlite::Result<SentenceEntry> {
    Ok(SentenceEntry {
        japanese: r.get(0)?,
        reading: r.get(1)?,
        romaji: r.get(2)?,
        english: r.get(3)?,
        topic: r.get(4)?,
        jlpt: r.get(5)?,
        attribution: r.get(6)?,
    })
}

/// Turn safe alphanumeric tokens into an FTS5 prefix query (e.g. `train sta*`).
fn build_fts_query(q: &str) -> Option<String> {
    let tokens: Vec<String> = q
        .split_whitespace()
        .map(|t| t.chars().filter(|c| c.is_alphanumeric()).collect::<String>())
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{t}\"*"))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starter_loads_and_lists_topics() {
        let db = Dictionary::open_starter().unwrap();
        assert!(db.is_starter());
        assert!(db.word_count().unwrap() >= 40);
        assert!(db.sentence_count().unwrap() >= 20);
        let topics = db.word_topics().unwrap();
        assert!(topics.contains(&"Greetings".to_string()));
        assert!(topics.contains(&"Work & Study".to_string()));
    }

    #[test]
    fn search_supports_english_romaji_kana_and_kanji() {
        let db = Dictionary::open_starter().unwrap();

        // English
        let en = db.search_words("train", 10).unwrap();
        assert!(en.iter().any(|w| w.kanji == "電車"));

        // Romaji
        let ro = db.search_words("taberu", 10).unwrap();
        assert_eq!(ro[0].kanji, "食べる");

        // Hiragana
        let hi = db.search_words("しごと", 10).unwrap();
        assert_eq!(hi[0].kanji, "仕事");

        // Katakana converted to hiragana
        let ka = db.search_words("タベル", 10).unwrap();
        assert_eq!(ka[0].kanji, "食べる");

        // Kanji
        let kj = db.search_words("会社", 10).unwrap();
        assert_eq!(kj[0].reading, "かいしゃ");
    }

    #[test]
    fn search_handles_punctuation_safely() {
        let db = Dictionary::open_starter().unwrap();
        // Characters that would break raw FTS5 syntax if unescaped.
        let _ = db.search_words("thank \"you\" (polite) - : *", 10).unwrap();
    }

    #[test]
    fn sentences_filter_and_search() {
        let db = Dictionary::open_starter().unwrap();
        let work = db.sentences(Some("Work & Study"), 50).unwrap();
        assert!(!work.is_empty());
        assert!(work.iter().all(|s| s.topic == "Work & Study"));

        let water = db.search_sentences("water", 10).unwrap();
        assert!(water.iter().any(|s| s.japanese.contains("水")));
    }

    #[test]
    fn open_or_starter_falls_back_when_missing() {
        let missing = Path::new("/tmp/does-not-exist-learnkana-dict.db");
        let db = Dictionary::open_or_starter(Some(missing)).unwrap();
        assert!(db.is_starter());
    }
}
