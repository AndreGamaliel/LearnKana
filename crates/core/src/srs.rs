//! A small spaced-repetition scheduler (SM-2 flavoured). Dependency free and easy to test.
//! It can be replaced by FSRS later without touching the rest of the app.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rating {
    Again,
    Hard,
    Good,
    Easy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Card {
    pub ease: f32,
    pub interval_days: f32,
    pub reps: u32,
    pub lapses: u32,
    /// Unix seconds when the card is next due.
    pub due: i64,
}

const DAY: f32 = 86_400.0;
const MIN_EASE: f32 = 1.3;

impl Card {
    /// A new card is due immediately.
    pub fn new(now: i64) -> Self {
        Self { ease: 2.5, interval_days: 0.0, reps: 0, lapses: 0, due: now }
    }

    pub fn review(&mut self, rating: Rating, now: i64) {
        match rating {
            Rating::Again => {
                self.lapses += 1;
                self.reps = 0;
                self.ease = (self.ease - 0.2).max(MIN_EASE);
                self.interval_days = 10.0 / 1440.0; // retry in 10 minutes
            }
            Rating::Hard => {
                self.ease = (self.ease - 0.15).max(MIN_EASE);
                self.interval_days = (self.interval_days * 1.2).max(0.5);
                self.reps += 1;
            }
            Rating::Good => {
                self.interval_days = match self.reps {
                    0 => 1.0,
                    1 => 3.0,
                    _ => self.interval_days.max(1.0) * self.ease,
                };
                self.reps += 1;
            }
            Rating::Easy => {
                self.ease += 0.15;
                self.interval_days = match self.reps {
                    0 => 3.0,
                    1 => 6.0,
                    _ => self.interval_days.max(1.0) * self.ease * 1.3,
                };
                self.reps += 1;
            }
        }
        self.due = now + (self.interval_days * DAY) as i64;
    }

    pub fn is_due(&self, now: i64) -> bool {
        self.due <= now
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn good_answers_grow_the_interval() {
        let mut c = Card::new(0);
        assert!(c.is_due(0));
        c.review(Rating::Good, 0);
        assert_eq!(c.interval_days, 1.0);
        c.review(Rating::Good, 100);
        assert_eq!(c.interval_days, 3.0);
        c.review(Rating::Good, 200);
        assert!(c.interval_days > 7.0);
        assert!(!c.is_due(200));
    }

    #[test]
    fn again_resets_and_lowers_ease() {
        let mut c = Card::new(0);
        c.review(Rating::Good, 0);
        c.review(Rating::Again, 10);
        assert_eq!(c.reps, 0);
        assert_eq!(c.lapses, 1);
        assert!(c.ease < 2.5);
        assert!(c.interval_days < 0.01);
    }

    #[test]
    fn ease_never_drops_below_minimum() {
        let mut c = Card::new(0);
        for _ in 0..20 {
            c.review(Rating::Again, 0);
        }
        assert!(c.ease >= MIN_EASE);
    }
}
