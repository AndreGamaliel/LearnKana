//! Quiz question generation for kana.

use crate::kana::{Kana, Script};

/// Tiny deterministic RNG (xorshift) so quizzes are testable without extra dependencies.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// Show a kana, pick the romaji.
    GlyphToRomaji,
    /// Show romaji, pick the kana.
    RomajiToGlyph,
}

#[derive(Clone, Debug)]
pub struct Question {
    /// SRS / stats id of the item being tested.
    pub item_id: String,
    pub prompt: String,
    pub options: Vec<String>,
    pub answer: usize,
    pub direction: Direction,
}

impl Question {
    pub fn is_correct(&self, choice: usize) -> bool {
        choice == self.answer
    }
}

/// Build a multiple-choice question about `target`, with distractors from `pool`.
pub fn choice_question(
    rng: &mut Rng,
    target: &Kana,
    pool: &[Kana],
    script: Script,
    direction: Direction,
    n_options: usize,
) -> Question {
    let label = |k: &Kana| match direction {
        Direction::GlyphToRomaji => k.romaji.to_string(),
        Direction::RomajiToGlyph => k.glyph(script).to_string(),
    };
    let correct = label(target);
    let mut options = vec![correct.clone()];
    let mut candidates: Vec<&Kana> = pool.iter().filter(|k| label(k) != correct).collect();
    rng.shuffle(&mut candidates);
    for k in candidates {
        if options.len() >= n_options {
            break;
        }
        let l = label(k);
        if !options.contains(&l) {
            options.push(l);
        }
    }
    rng.shuffle(&mut options);
    let answer = options.iter().position(|o| *o == correct).unwrap_or(0);
    Question {
        item_id: target.id(script),
        prompt: match direction {
            Direction::GlyphToRomaji => target.glyph(script).to_string(),
            Direction::RomajiToGlyph => target.romaji.to_string(),
        },
        options,
        answer,
        direction,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kana::first_groups;

    #[test]
    fn question_has_the_right_answer_once() {
        let pool = first_groups(3);
        let mut rng = Rng::new(42);
        for target in &pool {
            for dir in [Direction::GlyphToRomaji, Direction::RomajiToGlyph] {
                let q = choice_question(&mut rng, target, &pool, Script::Hiragana, dir, 4);
                assert_eq!(q.options.len(), 4);
                let expected = match dir {
                    Direction::GlyphToRomaji => target.romaji,
                    Direction::RomajiToGlyph => target.hira,
                };
                assert_eq!(q.options[q.answer], expected);
                assert_eq!(q.options.iter().filter(|o| *o == expected).count(), 1);
            }
        }
    }

    #[test]
    fn small_pool_still_works() {
        let pool = first_groups(1);
        let mut rng = Rng::new(1);
        let q = choice_question(&mut rng, &pool[0], &pool[..2], Script::Katakana, Direction::GlyphToRomaji, 4);
        assert_eq!(q.options.len(), 2);
        assert!(q.is_correct(q.answer));
    }
}
