//! Local progress database (SQLite): SRS cards, answer stats, small key/value metadata,
//! plus JSON export/import for backups.

use crate::{
    kana::{self, Script},
    srs::Card,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Snapshot of overall learning progress for the Home and Practice screens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub due_count: usize,
    pub studied_count: usize,
    pub total_correct: u32,
    pub total_wrong: u32,
    pub hira_unlocked: usize,
    pub kata_unlocked: usize,
}

impl Summary {
    /// Whole-percent accuracy across all recorded answers, or `None` if no answers yet.
    pub fn accuracy_pct(&self) -> Option<u32> {
        let total = self.total_correct + self.total_wrong;
        (self.total_correct * 100 + total / 2).checked_div(total)
    }
}

fn unlock_key(script: Script) -> &'static str {
    match script {
        Script::Hiragana => "unlocked_hira",
        Script::Katakana => "unlocked_kata",
    }
}

pub struct Progress {
    conn: Connection,
}

#[derive(Serialize, Deserialize)]
struct CardRow {
    item: String,
    ease: f32,
    interval_days: f32,
    reps: u32,
    lapses: u32,
    due: i64,
}

#[derive(Serialize, Deserialize)]
struct StatRow {
    item: String,
    correct: u32,
    wrong: u32,
}

#[derive(Serialize, Deserialize)]
struct Backup {
    version: u32,
    cards: Vec<CardRow>,
    stats: Vec<StatRow>,
    meta: Vec<(String, String)>,
}

impl Progress {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        Self::init(Connection::open(path)?)
    }

    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS cards (
                item TEXT PRIMARY KEY, ease REAL NOT NULL, interval_days REAL NOT NULL,
                reps INTEGER NOT NULL, lapses INTEGER NOT NULL, due INTEGER NOT NULL);
             CREATE TABLE IF NOT EXISTS stats (
                item TEXT PRIMARY KEY, correct INTEGER NOT NULL DEFAULT 0, wrong INTEGER NOT NULL DEFAULT 0);
             CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);",
        )?;
        Ok(Self { conn })
    }

    pub fn get_card(&self, item: &str) -> Result<Option<Card>> {
        Ok(self
            .conn
            .query_row(
                "SELECT ease, interval_days, reps, lapses, due FROM cards WHERE item = ?1",
                [item],
                |r| {
                    Ok(Card {
                        ease: r.get(0)?,
                        interval_days: r.get(1)?,
                        reps: r.get(2)?,
                        lapses: r.get(3)?,
                        due: r.get(4)?,
                    })
                },
            )
            .optional()?)
    }

    pub fn save_card(&self, item: &str, c: &Card) -> Result<()> {
        self.conn.execute(
            "INSERT INTO cards (item, ease, interval_days, reps, lapses, due) VALUES (?1,?2,?3,?4,?5,?6)
             ON CONFLICT(item) DO UPDATE SET ease=?2, interval_days=?3, reps=?4, lapses=?5, due=?6",
            params![item, c.ease, c.interval_days, c.reps, c.lapses, c.due],
        )?;
        Ok(())
    }

    /// Ids of cards that are due now, most overdue first.
    pub fn due_items(&self, now: i64) -> Result<Vec<String>> {
        let mut st = self
            .conn
            .prepare("SELECT item FROM cards WHERE due <= ?1 ORDER BY due")?;
        let rows = st.query_map([now], |r| r.get::<_, String>(0))?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn record_answer(&self, item: &str, correct: bool) -> Result<()> {
        let (c, w) = if correct { (1, 0) } else { (0, 1) };
        self.conn.execute(
            "INSERT INTO stats (item, correct, wrong) VALUES (?1,?2,?3)
             ON CONFLICT(item) DO UPDATE SET correct = correct + ?2, wrong = wrong + ?3",
            params![item, c, w],
        )?;
        Ok(())
    }

    /// `(correct, wrong)` totals for an item.
    pub fn stats(&self, item: &str) -> Result<(u32, u32)> {
        Ok(self
            .conn
            .query_row("SELECT correct, wrong FROM stats WHERE item = ?1", [item], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?
            .unwrap_or((0, 0)))
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0))
            .optional()?)
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO meta (key, value) VALUES (?1, ?2) ON CONFLICT(key) DO UPDATE SET value = ?2",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn export_json(&self) -> Result<String> {
        let cards = self
            .conn
            .prepare("SELECT item, ease, interval_days, reps, lapses, due FROM cards")?
            .query_map([], |r| {
                Ok(CardRow {
                    item: r.get(0)?,
                    ease: r.get(1)?,
                    interval_days: r.get(2)?,
                    reps: r.get(3)?,
                    lapses: r.get(4)?,
                    due: r.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let stats = self
            .conn
            .prepare("SELECT item, correct, wrong FROM stats")?
            .query_map([], |r| {
                Ok(StatRow { item: r.get(0)?, correct: r.get(1)?, wrong: r.get(2)? })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let meta = self
            .conn
            .prepare("SELECT key, value FROM meta")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(serde_json::to_string_pretty(&Backup { version: 1, cards, stats, meta })?)
    }

    /// Replace all progress with the contents of a backup.
    pub fn import_json(&mut self, json: &str) -> Result<()> {
        let b: Backup = serde_json::from_str(json)?;
        let tx = self.conn.transaction()?;
        tx.execute_batch("DELETE FROM cards; DELETE FROM stats; DELETE FROM meta;")?;
        for c in &b.cards {
            tx.execute(
                "INSERT INTO cards VALUES (?1,?2,?3,?4,?5,?6)",
                params![c.item, c.ease, c.interval_days, c.reps, c.lapses, c.due],
            )?;
        }
        for s in &b.stats {
            tx.execute("INSERT INTO stats VALUES (?1,?2,?3)", params![s.item, s.correct, s.wrong])?;
        }
        for (k, v) in &b.meta {
            tx.execute("INSERT INTO meta VALUES (?1,?2)", params![k, v])?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Record the result of a review: update stats and the SRS card.
    pub fn review_item(&self, item: &str, correct: bool, now: i64) -> Result<()> {
        use crate::srs::Rating;
        self.record_answer(item, correct)?;
        let mut card = self.get_card(item)?.unwrap_or_else(|| Card::new(now));
        card.review(if correct { Rating::Good } else { Rating::Again }, now);
        self.save_card(item, &card)
    }

    /// How many kana rows (1..=total_groups) are unlocked for `script`.
    pub fn unlocked_groups(&self, script: Script) -> Result<usize> {
        let max = kana::total_groups().max(1);
        let parsed = self
            .get_meta(unlock_key(script))?
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1);
        Ok(parsed.clamp(1, max))
    }

    pub fn set_unlocked_groups(&self, script: Script, n: usize) -> Result<()> {
        let max = kana::total_groups().max(1);
        self.set_meta(unlock_key(script), &n.clamp(1, max).to_string())
    }

    /// Unlock the next kana row if the user scored at least 80% (on at least 5 questions)
    /// while practicing up to or beyond their current unlocked row. Returns the new unlocked count.
    pub fn try_unlock_next(
        &self,
        script: Script,
        practiced_groups: usize,
        score: u32,
        total: usize,
    ) -> Result<Option<usize>> {
        let current = self.unlocked_groups(script)?;
        let max = kana::total_groups();
        if current >= max || total < 5 || practiced_groups < current {
            return Ok(None);
        }
        if score * 100 >= (total as u32) * 80 {
            let next = current + 1;
            self.set_unlocked_groups(script, next)?;
            Ok(Some(next))
        } else {
            Ok(None)
        }
    }

    pub fn summary(&self, now: i64) -> Result<Summary> {
        let due_count: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM cards WHERE due <= ?1", [now], |r| r.get(0))?;
        let studied_count: i64 =
            self.conn
                .query_row("SELECT COUNT(*) FROM cards", [], |r| r.get(0))?;
        let (total_correct, total_wrong): (u32, u32) = self.conn.query_row(
            "SELECT COALESCE(SUM(correct), 0), COALESCE(SUM(wrong), 0) FROM stats",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok(Summary {
            due_count: due_count.max(0) as usize,
            studied_count: studied_count.max(0) as usize,
            total_correct,
            total_wrong,
            hira_unlocked: self.unlocked_groups(Script::Hiragana)?,
            kata_unlocked: self.unlocked_groups(Script::Katakana)?,
        })
    }

    /// Write a JSON backup atomically to `path`.
    pub fn export_to_file(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let json = self.export_json()?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Restore progress from a JSON backup file.
    pub fn import_from_file(&mut self, path: &Path) -> Result<()> {
        let json = std::fs::read_to_string(path)?;
        self.import_json(&json)
    }

    pub fn default_path() -> Option<std::path::PathBuf> {
        dirs::data_dir().map(|d| d.join("LearnKana").join("progress.db"))
    }

    pub fn default_backup_path() -> Option<std::path::PathBuf> {
        dirs::data_dir().map(|d| d.join("LearnKana").join("progress-backup.json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::srs::Rating;

    #[test]
    fn cards_and_due_items() {
        let p = Progress::open_in_memory().unwrap();
        assert!(p.get_card("hira:あ").unwrap().is_none());
        let mut c = Card::new(0);
        p.save_card("hira:あ", &c).unwrap();
        assert_eq!(p.due_items(0).unwrap(), vec!["hira:あ".to_string()]);
        c.review(Rating::Good, 0);
        p.save_card("hira:あ", &c).unwrap();
        assert!(p.due_items(0).unwrap().is_empty());
        assert_eq!(p.get_card("hira:あ").unwrap().unwrap(), c);
    }

    #[test]
    fn stats_and_meta() {
        let p = Progress::open_in_memory().unwrap();
        p.record_answer("x", true).unwrap();
        p.record_answer("x", true).unwrap();
        p.record_answer("x", false).unwrap();
        assert_eq!(p.stats("x").unwrap(), (2, 1));
        assert_eq!(p.stats("none").unwrap(), (0, 0));
        assert!(p.get_meta("k").unwrap().is_none());
        p.set_meta("k", "1").unwrap();
        p.set_meta("k", "2").unwrap();
        assert_eq!(p.get_meta("k").unwrap().as_deref(), Some("2"));
    }

    #[test]
    fn review_item_updates_card_and_stats() {
        let p = Progress::open_in_memory().unwrap();
        p.review_item("hira:あ", true, 1000).unwrap();
        p.review_item("hira:あ", false, 2000).unwrap();
        assert_eq!(p.stats("hira:あ").unwrap(), (1, 1));
        let c = p.get_card("hira:あ").unwrap().unwrap();
        assert_eq!(c.lapses, 1);
        assert!(c.due > 2000);
    }

    #[test]
    fn unlock_gating_and_summary() {
        let p = Progress::open_in_memory().unwrap();
        assert_eq!(p.unlocked_groups(Script::Hiragana).unwrap(), 1);
        // Below 80% does not unlock.
        assert_eq!(p.try_unlock_next(Script::Hiragana, 1, 3, 5).unwrap(), None);
        // Too few questions does not unlock.
        assert_eq!(p.try_unlock_next(Script::Hiragana, 1, 4, 4).unwrap(), None);
        // 80% on 5 questions unlocks row 2.
        assert_eq!(p.try_unlock_next(Script::Hiragana, 1, 4, 5).unwrap(), Some(2));
        assert_eq!(p.unlocked_groups(Script::Hiragana).unwrap(), 2);
        // Practicing row 1 again does not unlock row 3.
        assert_eq!(p.try_unlock_next(Script::Hiragana, 1, 5, 5).unwrap(), None);

        p.save_card("hira:あ", &Card::new(10)).unwrap();
        p.record_answer("hira:あ", true).unwrap();
        p.record_answer("hira:あ", true).unwrap();
        p.record_answer("hira:あ", false).unwrap();
        let s = p.summary(10).unwrap();
        assert_eq!(s.due_count, 1);
        assert_eq!(s.studied_count, 1);
        assert_eq!(s.accuracy_pct(), Some(67));
        assert_eq!(s.hira_unlocked, 2);
        assert_eq!(s.kata_unlocked, 1);
    }

    #[test]
    fn file_backup_roundtrip() {
        let dir = std::env::temp_dir().join(format!("learnkana-bak-{}", std::process::id()));
        let path = dir.join("backup.json");
        let a = Progress::open_in_memory().unwrap();
        a.review_item("kata:ア", true, 500).unwrap();
        a.export_to_file(&path).unwrap();
        let mut b = Progress::open_in_memory().unwrap();
        b.import_from_file(&path).unwrap();
        assert_eq!(b.stats("kata:ア").unwrap(), (1, 0));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn export_import_roundtrip() {
        let a = Progress::open_in_memory().unwrap();
        a.save_card("hira:い", &Card::new(5)).unwrap();
        a.record_answer("hira:い", false).unwrap();
        a.set_meta("unlocked", "3").unwrap();
        let json = a.export_json().unwrap();
        let mut b = Progress::open_in_memory().unwrap();
        b.save_card("junk", &Card::new(0)).unwrap();
        b.import_json(&json).unwrap();
        assert!(b.get_card("junk").unwrap().is_none());
        assert_eq!(b.get_card("hira:い").unwrap().unwrap().due, 5);
        assert_eq!(b.stats("hira:い").unwrap(), (0, 1));
        assert_eq!(b.get_meta("unlocked").unwrap().as_deref(), Some("3"));
    }
}
