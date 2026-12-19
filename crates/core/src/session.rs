//! A kana practice session: a fixed list of questions, answered one at a time.

use crate::kana::{self, first_groups, Kana, Script};
use crate::quiz::{choice_question, Direction, Question, Rng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionKind {
    Practice { script: Script, groups: usize },
    Review,
}

pub struct Session {
    kind: SessionKind,
    items: Vec<(Kana, Question)>,
    pos: usize,
    /// `Some(correct?)` once the current question has been answered.
    answered: Option<bool>,
    typed: bool,
    correct: u32,
}

impl Session {
    /// Questions come from the first `groups` kana groups. `typed` = type the romaji instead of choosing.
    pub fn new(script: Script, groups: usize, count: usize, typed: bool, seed: u64) -> Self {
        let groups = groups.max(1);
        let pool = first_groups(groups);
        let mut rng = Rng::new(seed);
        let count = count.clamp(1, 50);
        let mut targets: Vec<Kana> = Vec::with_capacity(count);
        while targets.len() < count {
            let mut round = pool.clone();
            rng.shuffle(&mut round);
            targets.extend(round);
        }
        targets.truncate(count);
        let items = targets
            .into_iter()
            .map(|k| {
                let dir = if typed || rng.below(2) == 0 {
                    Direction::GlyphToRomaji
                } else {
                    Direction::RomajiToGlyph
                };
                let q = choice_question(&mut rng, &k, &pool, script, dir, 4);
                (k, q)
            })
            .collect();
        Self {
            kind: SessionKind::Practice { script, groups },
            items,
            pos: 0,
            answered: None,
            typed,
            correct: 0,
        }
    }

    /// Build a review session from due SRS item ids (most overdue first).
    /// Returns `None` if none of the ids match a known kana.
    pub fn from_due_ids(due_ids: &[String], typed: bool, max_count: usize, seed: u64) -> Option<Self> {
        let mut rng = Rng::new(seed);
        let full_pool = first_groups(usize::MAX);
        let items: Vec<(Kana, Question)> = due_ids
            .iter()
            .filter_map(|id| kana::from_id(id))
            .take(max_count.clamp(1, 50))
            .map(|(script, k)| {
                let dir = if typed || rng.below(2) == 0 {
                    Direction::GlyphToRomaji
                } else {
                    Direction::RomajiToGlyph
                };
                let q = choice_question(&mut rng, &k, &full_pool, script, dir, 4);
                (k, q)
            })
            .collect();
        if items.is_empty() {
            return None;
        }
        Some(Self {
            kind: SessionKind::Review,
            items,
            pos: 0,
            answered: None,
            typed,
            correct: 0,
        })
    }

    pub fn kind(&self) -> SessionKind {
        self.kind
    }

    pub fn is_typed(&self) -> bool {
        self.typed
    }

    pub fn current(&self) -> Option<&Question> {
        self.items.get(self.pos).map(|(_, q)| q)
    }

    pub fn current_kana(&self) -> Option<&Kana> {
        self.items.get(self.pos).map(|(k, _)| k)
    }

    /// The correct answer as text (for feedback).
    pub fn correct_text(&self) -> String {
        self.current().map(|q| q.options[q.answer].clone()).unwrap_or_default()
    }

    /// Submit a multiple-choice answer. `None` if nothing to answer or already answered.
    pub fn submit_choice(&mut self, choice: usize) -> Option<bool> {
        if self.answered.is_some() {
            return None;
        }
        let ok = self.current()?.is_correct(choice);
        Some(self.finish_answer(ok))
    }

    /// Submit a typed romaji answer.
    pub fn submit_text(&mut self, text: &str) -> Option<bool> {
        if self.answered.is_some() {
            return None;
        }
        let ok = self.current_kana()?.accepts(text);
        Some(self.finish_answer(ok))
    }

    fn finish_answer(&mut self, ok: bool) -> bool {
        self.answered = Some(ok);
        if ok {
            self.correct += 1;
        }
        ok
    }

    pub fn was_answered(&self) -> bool {
        self.answered.is_some()
    }

    /// Move on. Returns `false` when the session is over.
    pub fn advance(&mut self) -> bool {
        if self.answered.is_none() {
            return !self.finished();
        }
        self.pos += 1;
        self.answered = None;
        !self.finished()
    }

    pub fn finished(&self) -> bool {
        self.pos >= self.items.len()
    }

    pub fn position(&self) -> usize {
        (self.pos + 1).min(self.items.len())
    }

    pub fn total(&self) -> usize {
        self.items.len()
    }

    pub fn score(&self) -> u32 {
        self.correct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plays_through() {
        let mut s = Session::new(Script::Hiragana, 2, 6, false, 7);
        assert_eq!(s.total(), 6);
        let mut n = 0;
        loop {
            let a = s.current().unwrap().answer;
            assert_eq!(s.submit_choice(a), Some(true));
            assert_eq!(s.submit_choice(a), None); // already answered
            n += 1;
            if !s.advance() {
                break;
            }
        }
        assert_eq!(n, 6);
        assert_eq!(s.score(), 6);
        assert!(s.finished());
    }

    #[test]
    fn typed_mode_checks_romaji() {
        let mut s = Session::new(Script::Katakana, 1, 5, true, 3);
        assert!(s.is_typed());
        let right = s.current_kana().unwrap().romaji;
        assert_eq!(s.submit_text(right), Some(true));
        s.advance();
        assert_eq!(s.submit_text("zzz"), Some(false));
        assert_eq!(s.score(), 1);
    }

    #[test]
    fn review_session_from_due_ids() {
        let ids = vec!["hira:あ".into(), "bogus:x".into(), "kata:カ".into()];
        let mut s = Session::from_due_ids(&ids, false, 10, 9).unwrap();
        assert_eq!(s.kind(), SessionKind::Review);
        assert_eq!(s.total(), 2);
        assert_eq!(s.current().unwrap().item_id, "hira:あ");
        let a = s.current().unwrap().answer;
        s.submit_choice(a);
        assert!(s.advance());
        assert_eq!(s.current().unwrap().item_id, "kata:カ");
        assert!(Session::from_due_ids(&["bogus:x".into()], false, 10, 1).is_none());
    }

    #[test]
    fn count_larger_than_pool_cycles() {
        let s = Session::new(Script::Hiragana, 1, 12, false, 1);
        assert_eq!(s.total(), 12);
    }
}
