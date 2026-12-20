//! Lenient handwriting readability checker.
//!
//! Renders reference kana glyphs from the bundled Japanese font into normalized
//! 48x48 bitmaps and compares them against the learner's drawn strokes using
//! symmetric Chamfer distance. Stroke order, stroke count, position, scale, and
//! brush thickness are all ignored.

use crate::{
    kana::{self, Kana, Script},
    stroke::Stroke,
};
use fontdue::{Font, FontSettings};
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke as SkStroke, Transform};

const GRID: usize = 48;
const GRID_LEN: usize = GRID * GRID;
const MARGIN: f32 = 4.0;
const STROKE_WIDTH: f32 = 3.4;
const ALPHA_THRESH: u8 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Empty,
    Pass,
    Close,
    Wrong,
}

#[derive(Clone, Debug)]
pub struct CheckResult {
    pub verdict: Verdict,
    /// Friendly 0..=100 similarity score against the target character.
    pub score: u8,
    pub best_glyph: String,
    pub best_romaji: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct CharGrade {
    pub glyph: String,
    pub verdict: Verdict,
    pub score: u8,
    pub note: String,
}

#[derive(Clone, Debug)]
pub struct SequenceCheckResult {
    pub verdict: Verdict,
    pub avg_score: u8,
    pub drawn_count: usize,
    pub total_count: usize,
    pub recognized_text: String,
    pub chars: Vec<CharGrade>,
    pub summary: String,
}

#[derive(Clone, Debug)]
pub struct SheetCellSpec {
    pub glyph: String,
    pub romaji: String,
    pub script: Script,
}

#[derive(Clone, Debug)]
pub struct SheetCheckResult {
    pub drawn_count: usize,
    pub passed_count: usize,
    pub close_count: usize,
    pub wrong_count: usize,
    pub avg_score: u8,
    pub cells: Vec<CharGrade>,
    pub summary: String,
}

struct GlyphTemplate {
    kana: Kana,
    mask: [bool; GRID_LEN],
    dt: [f32; GRID_LEN],
}

pub struct HandwritingChecker {
    font: Font,
    hira: Vec<GlyphTemplate>,
    kata: Vec<GlyphTemplate>,
}

impl HandwritingChecker {
    /// Build a checker using the bytes of a TrueType/OpenType Japanese font.
    pub fn from_font_bytes(bytes: &[u8]) -> Result<Self, String> {
        let font = Font::from_bytes(bytes, FontSettings::default())
            .map_err(|e| format!("failed to parse font: {e}"))?;
        let all = kana::first_groups(usize::MAX);
        let hira = all
            .iter()
            .filter_map(|&k| build_template(&font, k, Script::Hiragana))
            .collect();
        let kata = all
            .iter()
            .filter_map(|&k| build_template(&font, k, Script::Katakana))
            .collect();
        Ok(Self { font, hira, kata })
    }

    /// Check `strokes` against `target` in `script`.
    pub fn check(&self, script: Script, target: &Kana, strokes: &[Stroke]) -> CheckResult {
        let Some((user_mask, user_dt)) = rasterize_strokes(strokes) else {
            return CheckResult {
                verdict: Verdict::Empty,
                score: 0,
                best_glyph: String::new(),
                best_romaji: String::new(),
                message: "Draw the character first, then press Check.".into(),
            };
        };

        let templates = match script {
            Script::Hiragana => &self.hira,
            Script::Katakana => &self.kata,
        };

        let target_glyph = target.glyph(script);
        let mut target_dist = f32::INFINITY;
        let mut best: Option<(&Kana, f32)> = None;

        for t in templates {
            let d = chamfer_distance(&user_mask, &user_dt, &t.mask, &t.dt);
            if t.kana.glyph(script) == target_glyph {
                target_dist = d;
            }
            if best.is_none_or(|(_, bd)| d < bd) {
                best = Some((&t.kana, d));
            }
        }

        let (best_kana, best_dist) = best.unwrap_or((target, target_dist));
        let best_glyph = best_kana.glyph(script).to_string();
        let best_romaji = best_kana.romaji.to_string();
        let score = dist_to_score(target_dist);

        // Generous beginner-friendly thresholds:
        // - `target_dist` is max(d(user->ref), d(ref->user)) as a fraction of the 48px grid.
        // - ~0.045 is neat (~2px avg error); ~0.095 is messy-but-readable (~4.5px avg error).
        let is_best_or_tied =
            best_glyph == target_glyph || target_dist <= best_dist + 0.015;

        let (verdict, message) = if target_dist <= 0.095 && is_best_or_tied {
            (Verdict::Pass, format!("Nice! Looks like {target_glyph} ({}).", target.romaji))
        } else if target_dist <= 0.125 {
            if best_glyph != target_glyph && best_dist <= 0.095 {
                (
                    Verdict::Close,
                    format!("Close, but looks a bit more like {best_glyph} ({best_romaji})."),
                )
            } else {
                (
                    Verdict::Close,
                    format!("Almost {target_glyph}! Try smoothing the overall shape."),
                )
            }
        } else if best_glyph != target_glyph && best_dist <= 0.095 {
            (
                Verdict::Wrong,
                format!("Looks more like {best_glyph} ({best_romaji}) than {target_glyph}."),
            )
        } else {
            (
                Verdict::Wrong,
                format!("Hard to read as {target_glyph} ({}). Try toggling the ghost guide.", target.romaji),
            )
        };

        CheckResult { verdict, score, best_glyph, best_romaji, message }
    }

    /// Check `strokes` against any Japanese character (Hiragana, Katakana, or Kanji).
    pub fn check_glyph(&self, glyph: &str, strokes: &[Stroke]) -> CheckResult {
        if let Some(t) = self.hira.iter().find(|t| t.kana.hira == glyph) {
            return self.check(Script::Hiragana, &t.kana, strokes);
        }
        if let Some(t) = self.kata.iter().find(|t| t.kana.kata == glyph) {
            return self.check(Script::Katakana, &t.kana, strokes);
        }
        let Some((user_mask, user_dt)) = rasterize_strokes(strokes) else {
            return CheckResult {
                verdict: Verdict::Empty,
                score: 0,
                best_glyph: String::new(),
                best_romaji: String::new(),
                message: "Not drawn yet.".into(),
            };
        };
        let Some(ref_mask) = rasterize_text(&self.font, glyph) else {
            return CheckResult {
                verdict: Verdict::Close,
                score: 70,
                best_glyph: glyph.to_string(),
                best_romaji: String::new(),
                message: format!("Drawn ({glyph})."),
            };
        };
        let ref_dt = distance_transform(&ref_mask);
        let dist = chamfer_distance(&user_mask, &user_dt, &ref_mask, &ref_dt);
        let score = dist_to_score(dist);
        let (verdict, message) = if dist <= 0.105 {
            (Verdict::Pass, format!("Readable {glyph}!"))
        } else if dist <= 0.135 {
            (Verdict::Close, format!("Close to {glyph}."))
        } else {
            (Verdict::Wrong, format!("Hard to read as {glyph}."))
        };
        CheckResult {
            verdict,
            score,
            best_glyph: glyph.to_string(),
            best_romaji: String::new(),
            message,
        }
    }

    /// Recognize a single drawn cluster against all Hiragana & Katakana templates.
    pub fn recognize_kana(&self, strokes: &[Stroke]) -> Option<(String, String, u8)> {
        let (user_mask, user_dt) = rasterize_strokes(strokes)?;
        let mut best: Option<(String, String, f32)> = None;
        for (script, list) in [(Script::Hiragana, &self.hira), (Script::Katakana, &self.kata)] {
            for t in list {
                if t.kana.glyph(script).chars().count() > 1 {
                    continue;
                }
                let d = chamfer_distance(&user_mask, &user_dt, &t.mask, &t.dt);
                if best.as_ref().is_none_or(|(_, _, bd)| d < *bd) {
                    best = Some((
                        t.kana.glyph(script).to_string(),
                        t.kana.romaji.to_string(),
                        d,
                    ));
                }
            }
        }
        best.map(|(g, r, d)| (g, r, dist_to_score(d)))
    }

    /// Check a multi-character Japanese word or sentence drawn across a horizontal canvas.
    ///
    /// When `target_text` is non-empty, strokes are assigned to equal-width character slots across
    /// `canvas_w` (matching the subtle guide boxes). When `target_text` is empty (freehand),
    /// strokes are grouped horizontally by bounding-box spacing and recognized against kana.
    pub fn check_word(
        &self,
        target_text: &str,
        strokes: &[Stroke],
        canvas_w: f32,
    ) -> SequenceCheckResult {
        if strokes.is_empty() {
            return SequenceCheckResult {
                verdict: Verdict::Empty,
                avg_score: 0,
                drawn_count: 0,
                total_count: target_chars(target_text).len(),
                recognized_text: String::new(),
                chars: Vec::new(),
                summary: "Write on the canvas first, then press Check or AI Check.".into(),
            };
        }

        let targets = target_chars(target_text);
        if targets.is_empty() {
            // Freehand mode: cluster strokes left-to-right and recognize each character.
            let clusters = cluster_strokes_horizontal(strokes);
            let mut grades = Vec::with_capacity(clusters.len());
            let mut recognized = String::new();
            let mut score_sum = 0u32;
            for cl in &clusters {
                if let Some((g, r, sc)) = self.recognize_kana(cl) {
                    recognized.push_str(&g);
                    score_sum += sc as u32;
                    grades.push(CharGrade {
                        glyph: g.clone(),
                        verdict: if sc >= 55 { Verdict::Pass } else { Verdict::Close },
                        score: sc,
                        note: format!("{g} ({r}) {sc}%"),
                    });
                }
            }
            let avg = if grades.is_empty() {
                0
            } else {
                (score_sum / grades.len() as u32) as u8
            };
            let summary = if recognized.is_empty() {
                "Could not recognize freehand kana. Try AI Check (Vision) or pick a target word.".into()
            } else {
                format!(
                    "Freehand guess: {recognized} ({} chars · avg {avg}%). Click AI Check to explain & review.",
                    grades.len()
                )
            };
            return SequenceCheckResult {
                verdict: if avg >= 55 { Verdict::Pass } else { Verdict::Close },
                avg_score: avg,
                drawn_count: grades.len(),
                total_count: grades.len(),
                recognized_text: recognized,
                chars: grades,
                summary,
            };
        }

        let n = targets.len();
        let slot_w = (canvas_w / n as f32).max(1.0);
        let mut buckets: Vec<Vec<Stroke>> = vec![Vec::new(); n];
        for s in strokes {
            if let Some((cx, _)) = stroke_center(s) {
                let idx = ((cx / slot_w).floor() as isize).clamp(0, (n - 1) as isize) as usize;
                buckets[idx].push(s.clone());
            }
        }

        let mut grades = Vec::with_capacity(n);
        let mut drawn = 0usize;
        let mut passed = 0usize;
        let mut score_sum = 0u32;
        let mut parts = Vec::with_capacity(n);

        for (ch, slot_strokes) in targets.iter().zip(buckets.iter()) {
            let g = ch.to_string();
            if slot_strokes.is_empty() {
                grades.push(CharGrade {
                    glyph: g.clone(),
                    verdict: Verdict::Empty,
                    score: 0,
                    note: format!("{g}: empty"),
                });
                parts.push(format!("{g} —"));
            } else {
                let res = self.check_glyph(&g, slot_strokes);
                drawn += 1;
                if res.verdict == Verdict::Pass {
                    passed += 1;
                }
                score_sum += res.score as u32;
                let tag = match res.verdict {
                    Verdict::Pass => "OK",
                    Verdict::Close => "close",
                    Verdict::Wrong => "check",
                    Verdict::Empty => "—",
                };
                parts.push(format!("{g} {}% ({tag})", res.score));
                grades.push(CharGrade {
                    glyph: g,
                    verdict: res.verdict,
                    score: res.score,
                    note: res.message,
                });
            }
        }

        let avg = if drawn == 0 {
            0
        } else {
            (score_sum / drawn as u32) as u8
        };
        let verdict = if drawn == 0 {
            Verdict::Empty
        } else if passed == n || (passed * 4 >= drawn * 3 && avg >= 60) {
            Verdict::Pass
        } else if avg >= 45 {
            Verdict::Close
        } else {
            Verdict::Wrong
        };
        let summary = format!(
            "{passed}/{n} readable (drawn {drawn}/{n} · avg {avg}%): {}",
            parts.join("  ·  ")
        );
        SequenceCheckResult {
            verdict,
            avg_score: avg,
            drawn_count: drawn,
            total_count: n,
            recognized_text: targets.iter().collect(),
            chars: grades,
            summary,
        }
    }

    /// Grade an all-kana grid sheet where each cell `(row, col)` corresponds to `cells[row * cols + col]`.
    pub fn check_sheet(
        &self,
        cells: &[SheetCellSpec],
        cols: usize,
        rows: usize,
        canvas_w: f32,
        canvas_h: f32,
        strokes: &[Stroke],
    ) -> SheetCheckResult {
        let total = cells.len();
        if total == 0 || cols == 0 || rows == 0 {
            return SheetCheckResult {
                drawn_count: 0,
                passed_count: 0,
                close_count: 0,
                wrong_count: 0,
                avg_score: 0,
                cells: Vec::new(),
                summary: "Empty sheet.".into(),
            };
        }

        let cell_w = (canvas_w / cols as f32).max(1.0);
        let cell_h = (canvas_h / rows as f32).max(1.0);
        let mut buckets: Vec<Vec<Stroke>> = vec![Vec::new(); total];

        for s in strokes {
            if let Some((cx, cy)) = stroke_center(s) {
                let col = ((cx / cell_w).floor() as isize).clamp(0, (cols - 1) as isize) as usize;
                let row = ((cy / cell_h).floor() as isize).clamp(0, (rows - 1) as isize) as usize;
                let idx = row * cols + col;
                if idx < total {
                    buckets[idx].push(s.clone());
                }
            }
        }

        let mut out = Vec::with_capacity(total);
        let mut drawn = 0usize;
        let mut passed = 0usize;
        let mut close = 0usize;
        let mut wrong = 0usize;
        let mut score_sum = 0u32;
        let mut weak: Vec<String> = Vec::new();

        for (spec, cell_strokes) in cells.iter().zip(buckets.iter()) {
            if spec.glyph.is_empty() || cell_strokes.is_empty() {
                out.push(CharGrade {
                    glyph: spec.glyph.clone(),
                    verdict: Verdict::Empty,
                    score: 0,
                    note: String::new(),
                });
                continue;
            }
            let res = self.check_glyph(&spec.glyph, cell_strokes);
            drawn += 1;
            score_sum += res.score as u32;
            match res.verdict {
                Verdict::Pass => passed += 1,
                Verdict::Close => {
                    close += 1;
                    weak.push(format!("{} ({}%)", spec.glyph, res.score));
                }
                Verdict::Wrong => {
                    wrong += 1;
                    weak.push(format!("{} ({}%)", spec.glyph, res.score));
                }
                Verdict::Empty => {}
            }
            out.push(CharGrade {
                glyph: spec.glyph.clone(),
                verdict: res.verdict,
                score: res.score,
                note: res.message,
            });
        }

        let avg = if drawn == 0 {
            0
        } else {
            (score_sum / drawn as u32) as u8
        };
        let summary = if drawn == 0 {
            "Write characters into any boxes on the sheet, then press Check All or AI Check All."
                .into()
        } else if weak.is_empty() {
            format!("All {drawn} drawn characters look readable! (Avg {avg}%)")
        } else {
            let preview: Vec<_> = weak.iter().take(8).cloned().collect();
            format!(
                "Checked {drawn}: {passed} pass · {close} close · {wrong} needs practice (Avg {avg}%). Focus next: {}",
                preview.join(", ")
            )
        };

        SheetCheckResult {
            drawn_count: drawn,
            passed_count: passed,
            close_count: close,
            wrong_count: wrong,
            avg_score: avg,
            cells: out,
            summary,
        }
    }
}

/// Extract drawable Japanese characters from a word/sentence (ignoring spaces and punctuation).
pub fn target_chars(text: &str) -> Vec<char> {
    text.chars()
        .filter(|c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '。' | '、' | '！' | '？' | '!' | '?' | '.' | ',' | '「' | '」' | '（' | '）' | '(' | ')' | '・'
                )
        })
        .collect()
}

fn stroke_bounds(s: &Stroke) -> Option<(f32, f32, f32, f32)> {
    let pts = if s.path.is_empty() { &s.raw } else { &s.path };
    if pts.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in pts {
        min_x = min_x.min(p.x);
        min_y = min_y.min(p.y);
        max_x = max_x.max(p.x);
        max_y = max_y.max(p.y);
    }
    Some((min_x, min_y, max_x, max_y))
}

pub(crate) fn stroke_center(s: &Stroke) -> Option<(f32, f32)> {
    let (x0, y0, x1, y1) = stroke_bounds(s)?;
    Some(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
}

pub(crate) fn cluster_strokes_horizontal(strokes: &[Stroke]) -> Vec<Vec<Stroke>> {
    let mut items: Vec<(f32, f32, f32, Stroke)> = strokes
        .iter()
        .filter_map(|s| {
            let (x0, y0, x1, y1) = stroke_bounds(s)?;
            Some((x0, x1, (y1 - y0).max(20.0), s.clone()))
        })
        .collect();
    if items.is_empty() {
        return Vec::new();
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));

    let avg_h = items.iter().map(|i| i.2).sum::<f32>() / items.len() as f32;
    let gap_thresh = (avg_h * 0.28).max(18.0);

    let mut groups: Vec<(f32, Vec<Stroke>)> = Vec::new();
    for (x0, x1, _, s) in items {
        if let Some((cur_max_x, cur_strokes)) = groups.last_mut() {
            if x0 <= *cur_max_x + gap_thresh {
                *cur_max_x = cur_max_x.max(x1);
                cur_strokes.push(s);
                continue;
            }
        }
        groups.push((x1, vec![s]));
    }
    groups.into_iter().map(|(_, g)| g).collect()
}

fn dist_to_score(dist: f32) -> u8 {
    // 0.015 -> ~100%, 0.075 -> ~60%, 0.165 -> 0%
    let norm = ((0.165 - dist) / 0.150).clamp(0.0, 1.0);
    (norm * 100.0).round() as u8
}

fn build_template(font: &Font, kana: Kana, script: Script) -> Option<GlyphTemplate> {
    let text = kana.glyph(script);
    let mask = rasterize_text(font, text)?;
    let dt = distance_transform(&mask);
    Some(GlyphTemplate { kana, mask, dt })
}

/// Rasterize a 1-or-2 character kana string using `font` and normalize into a 48x48 mask.
fn rasterize_text(font: &Font, text: &str) -> Option<[bool; GRID_LEN]> {
    const PX: f32 = 96.0;
    let glyphs: Vec<_> = text.chars().map(|c| font.rasterize(c, PX)).collect();
    if glyphs.is_empty() {
        return None;
    }

    // Place glyphs along a shared baseline.
    let mut pen_x: f32 = 0.0;
    let mut placed = Vec::with_capacity(glyphs.len());
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;

    for (m, bmp) in &glyphs {
        let gx = pen_x.round() as i32 + m.xmin;
        // fontdue `ymin` is distance from baseline upward; flip Y so +Y goes down.
        let gy = -(m.ymin + m.height as i32);
        for row in 0..m.height {
            for col in 0..m.width {
                if bmp[row * m.width + col] >= ALPHA_THRESH {
                    let x = gx + col as i32;
                    let y = gy + row as i32;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        placed.push((gx, gy, m.width, m.height, bmp.as_slice()));
        pen_x += m.advance_width;
    }

    if min_x > max_x || min_y > max_y {
        return None;
    }

    let bw = (max_x - min_x + 1) as usize;
    let bh = (max_y - min_y + 1) as usize;
    let mut src = vec![0u8; bw * bh];
    for (gx, gy, w, h, bmp) in placed {
        for row in 0..h {
            for col in 0..w {
                let a = bmp[row * w + col];
                if a > 0 {
                    let x = gx + col as i32 - min_x;
                    let y = gy + row as i32 - min_y;
                    if x >= 0 && y >= 0 && (x as usize) < bw && (y as usize) < bh {
                        let idx = y as usize * bw + x as usize;
                        src[idx] = src[idx].max(a);
                    }
                }
            }
        }
    }

    let inner = GRID as f32 - 2.0 * MARGIN;
    let span = (bw.max(bh) as f32).max(1.0);
    let scale = inner / span;
    let out_w = bw as f32 * scale;
    let out_h = bh as f32 * scale;
    let off_x = (GRID as f32 - out_w) * 0.5;
    let off_y = (GRID as f32 - out_h) * 0.5;

    let mut mask = [false; GRID_LEN];
    for y in 0..GRID {
        let sy = ((y as f32 + 0.5 - off_y) / scale).floor() as i32;
        if sy < 0 || sy >= bh as i32 {
            continue;
        }
        for x in 0..GRID {
            let sx = ((x as f32 + 0.5 - off_x) / scale).floor() as i32;
            if sx >= 0 && sx < bw as i32 && src[sy as usize * bw + sx as usize] >= ALPHA_THRESH {
                mask[y * GRID + x] = true;
            }
        }
    }
    Some(mask)
}

/// Normalize user strokes into a centered 48x48 mask with a fixed stroke width.
fn rasterize_strokes(strokes: &[Stroke]) -> Option<([bool; GRID_LEN], [f32; GRID_LEN])> {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut count = 0usize;

    for s in strokes {
        let pts = if s.path.is_empty() { &s.raw } else { &s.path };
        for p in pts {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }

    let bw = (max_x - min_x).max(1.0);
    let bh = (max_y - min_y).max(1.0);
    let inner = GRID as f32 - 2.0 * MARGIN;
    let span = bw.max(bh);
    let scale = inner / span;
    let off_x = (GRID as f32 - bw * scale) * 0.5;
    let off_y = (GRID as f32 - bh * scale) * 0.5;

    let mut pixmap = Pixmap::new(GRID as u32, GRID as u32)?;
    let mut paint = Paint::default();
    paint.set_color(Color::BLACK);
    paint.anti_alias = true;

    let sk_stroke = SkStroke {
        width: STROKE_WIDTH,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..SkStroke::default()
    };

    for s in strokes {
        let pts = if s.path.is_empty() { &s.raw } else { &s.path };
        if pts.is_empty() {
            continue;
        }
        let map = |x: f32, y: f32| ((x - min_x) * scale + off_x, (y - min_y) * scale + off_y);
        if pts.len() == 1 {
            let (cx, cy) = map(pts[0].x, pts[0].y);
            let mut pb = PathBuilder::new();
            pb.push_circle(cx, cy, STROKE_WIDTH * 0.5);
            if let Some(path) = pb.finish() {
                pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
            }
            continue;
        }
        let mut pb = PathBuilder::new();
        let (x0, y0) = map(pts[0].x, pts[0].y);
        pb.move_to(x0, y0);
        for p in &pts[1..] {
            let (px, py) = map(p.x, p.y);
            pb.line_to(px, py);
        }
        if let Some(path) = pb.finish() {
            pixmap.stroke_path(&path, &paint, &sk_stroke, Transform::identity(), None);
        }
    }

    let data = pixmap.data();
    let mut mask = [false; GRID_LEN];
    let mut any = false;
    for (i, m) in mask.iter_mut().enumerate() {
        let on = data[i * 4 + 3] >= ALPHA_THRESH;
        *m = on;
        any |= on;
    }
    if !any {
        return None;
    }
    let dt = distance_transform(&mask);
    Some((mask, dt))
}

/// Two-pass 2D Chamfer distance transform (in grid pixel units).
fn distance_transform(mask: &[bool; GRID_LEN]) -> [f32; GRID_LEN] {
    const INF: f32 = 1e6;
    const DIAG: f32 = std::f32::consts::SQRT_2;
    let mut d = [INF; GRID_LEN];
    for i in 0..GRID_LEN {
        if mask[i] {
            d[i] = 0.0;
        }
    }
    for y in 0..GRID {
        for x in 0..GRID {
            let i = y * GRID + x;
            let mut v = d[i];
            if x > 0 {
                v = v.min(d[i - 1] + 1.0);
            }
            if y > 0 {
                v = v.min(d[i - GRID] + 1.0);
                if x > 0 {
                    v = v.min(d[i - GRID - 1] + DIAG);
                }
                if x + 1 < GRID {
                    v = v.min(d[i - GRID + 1] + DIAG);
                }
            }
            d[i] = v;
        }
    }
    for y in (0..GRID).rev() {
        for x in (0..GRID).rev() {
            let i = y * GRID + x;
            let mut v = d[i];
            if x + 1 < GRID {
                v = v.min(d[i + 1] + 1.0);
            }
            if y + 1 < GRID {
                v = v.min(d[i + GRID] + 1.0);
                if x > 0 {
                    v = v.min(d[i + GRID - 1] + DIAG);
                }
                if x + 1 < GRID {
                    v = v.min(d[i + GRID + 1] + DIAG);
                }
            }
            d[i] = v;
        }
    }
    d
}

/// Symmetric Chamfer distance normalized by grid size (`0.0` = identical).
fn chamfer_distance(
    a_mask: &[bool; GRID_LEN],
    a_dt: &[f32; GRID_LEN],
    b_mask: &[bool; GRID_LEN],
    b_dt: &[f32; GRID_LEN],
) -> f32 {
    let mut sum_ab = 0.0f32;
    let mut cnt_a = 0u32;
    let mut sum_ba = 0.0f32;
    let mut cnt_b = 0u32;
    for i in 0..GRID_LEN {
        if a_mask[i] {
            sum_ab += b_dt[i];
            cnt_a += 1;
        }
        if b_mask[i] {
            sum_ba += a_dt[i];
            cnt_b += 1;
        }
    }
    if cnt_a == 0 || cnt_b == 0 {
        return 1.0;
    }
    // Use the worse of the two directions so missing strokes or extra scribbles
    // cannot be hidden by a near-zero reverse distance.
    let d_ab = sum_ab / cnt_a as f32;
    let d_ba = sum_ba / cnt_b as f32;
    d_ab.max(d_ba) / GRID as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stroke::Point;

    const FONT: &[u8] = include_bytes!("../../app/ui/fonts/MPLUSRounded1c-Regular.ttf");

    fn stroke(pts: &[(f32, f32)]) -> Stroke {
        let p: Vec<Point> = pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| Point::new(x, y, i as u32 * 10))
            .collect();
        Stroke { raw: p.clone(), path: p, width: 12.0 }
    }

    fn find_kana(hira: &str) -> Kana {
        kana::first_groups(usize::MAX)
            .into_iter()
            .find(|k| k.hira == hira)
            .expect("kana exists")
    }

    #[test]
    fn empty_canvas_returns_empty() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        let res = checker.check(Script::Hiragana, &find_kana("く"), &[]);
        assert_eq!(res.verdict, Verdict::Empty);
    }

    #[test]
    fn recognizes_simple_kana_and_ignores_scale_and_position() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        // Hand-drawn く (a `<` chevron)
        let ku_big = vec![stroke(&[(520.0, 120.0), (280.0, 390.0), (530.0, 680.0)])];
        let r1 = checker.check(Script::Hiragana, &find_kana("く"), &ku_big);
        assert_eq!(r1.verdict, Verdict::Pass, "got: {r1:?}");

        // Same shape drawn tiny in the top-left corner
        let ku_tiny = vec![stroke(&[(32.0, 12.0), (14.0, 32.0), (33.0, 54.0)])];
        let r2 = checker.check(Script::Hiragana, &find_kana("く"), &ku_tiny);
        assert_eq!(r2.verdict, Verdict::Pass, "got: {r2:?}");
        assert_eq!(r1.score, r2.score);
    }

    #[test]
    fn ignores_stroke_order_and_direction() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        // Katakana ト (vertical + angled side tick)
        let to_normal = vec![
            stroke(&[(360.0, 120.0), (360.0, 680.0)]),
            stroke(&[(360.0, 340.0), (580.0, 460.0)]),
        ];
        // Reversed order AND reversed stroke directions
        let to_reversed = vec![
            stroke(&[(580.0, 460.0), (360.0, 340.0)]),
            stroke(&[(360.0, 680.0), (360.0, 120.0)]),
        ];
        let r1 = checker.check(Script::Katakana, &find_kana("と"), &to_normal);
        let r2 = checker.check(Script::Katakana, &find_kana("と"), &to_reversed);
        assert_eq!(r1.verdict, Verdict::Pass, "got: {r1:?}");
        assert_eq!(r2.verdict, Verdict::Pass, "got: {r2:?}");
        assert_eq!(r1.score, r2.score);
    }

    #[test]
    fn rejects_wrong_character_and_suggests_closest() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        // Draw く when asked for あ
        let ku = vec![stroke(&[(520.0, 120.0), (280.0, 390.0), (530.0, 680.0)])];
        let res = checker.check(Script::Hiragana, &find_kana("あ"), &ku);
        assert_ne!(res.verdict, Verdict::Pass, "should not pass: {res:?}");
        assert_eq!(res.best_glyph, "く");
    }

    #[test]
    fn recognizes_wobbly_shi_and_he() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        // Slightly wobbly し (vertical hook curving up-right)
        let shi = vec![stroke(&[
            (290.0, 140.0),
            (285.0, 320.0),
            (295.0, 520.0),
            (340.0, 620.0),
            (450.0, 640.0),
            (570.0, 560.0),
            (630.0, 470.0),
        ])];
        let r_shi = checker.check(Script::Hiragana, &find_kana("し"), &shi);
        assert_eq!(r_shi.verdict, Verdict::Pass, "shi got: {r_shi:?}");

        // へ (mountain caret)
        let he = vec![stroke(&[(140.0, 480.0), (320.0, 290.0), (660.0, 530.0)])];
        let r_he = checker.check(Script::Hiragana, &find_kana("へ"), &he);
        assert_eq!(r_he.verdict, Verdict::Pass, "he got: {r_he:?}");
    }

    #[test]
    fn rejects_dense_scribble() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        let mut scribble = Vec::new();
        for i in 0..8 {
            let y = 100.0 + i as f32 * 80.0;
            scribble.push(stroke(&[(100.0, y), (700.0, y)]));
            scribble.push(stroke(&[(y, 100.0), (y, 700.0)]));
        }
        let res = checker.check(Script::Hiragana, &find_kana("く"), &scribble);
        assert_ne!(res.verdict, Verdict::Pass, "scribble should not pass: {res:?}");
    }

    #[test]
    fn checks_multi_char_word_and_sheet() {
        let checker = HandwritingChecker::from_font_bytes(FONT).unwrap();
        // Draw "くへ" across two horizontal slots on a 600px wide canvas
        let ku = stroke(&[(200.0, 50.0), (110.0, 150.0), (205.0, 250.0)]);
        let he = stroke(&[(350.0, 180.0), (420.0, 110.0), (540.0, 200.0)]);
        let word_res = checker.check_word("くへ", &[ku.clone(), he.clone()], 600.0);
        assert_eq!(word_res.drawn_count, 2);
        assert_eq!(word_res.total_count, 2);
        assert_eq!(word_res.verdict, Verdict::Pass, "got: {word_res:?}");

        // Sheet check: 2 cols x 1 row on 600x300 canvas
        let specs = vec![
            SheetCellSpec { glyph: "く".into(), romaji: "ku".into(), script: Script::Hiragana },
            SheetCellSpec { glyph: "へ".into(), romaji: "he".into(), script: Script::Hiragana },
        ];
        let sheet_res = checker.check_sheet(&specs, 2, 1, 600.0, 300.0, &[ku, he]);
        assert_eq!(sheet_res.drawn_count, 2);
        assert_eq!(sheet_res.passed_count, 2, "got: {sheet_res:?}");
    }
}
