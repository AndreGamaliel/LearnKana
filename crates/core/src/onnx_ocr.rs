//! Optional local Japanese handwriting OCR using `LT8/japanese-handwriting-onnx` via ONNX Runtime (`ort`).
//!
//! Recognizes 3,082 handwritten Japanese characters (all Hiragana, Katakana, and 2,965 JIS Level 1 Kanji)
//! in ~3 ms per character on CPU, with zero GPU/VRAM conflict with Qwen running on Vulkan.
//! Model weights are never bundled — the user downloads `model.fp16.onnx` + `labels.json` (+ optional
//! `confusable.json`) outside the git repo (e.g. `C:\Models\japanese-handwriting-onnx\`).

use crate::{
    checker::{
        self, CharGrade, CheckResult, SequenceCheckResult, SheetCellSpec, SheetCheckResult, Verdict,
    },
    stroke::Stroke,
};
use ort::{environment::Environment, session::Session, value::Tensor};
use serde::Deserialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::OnceLock,
};

static ORT_ENV: OnceLock<Result<Environment, String>> = OnceLock::new();

pub(crate) fn ort_env() -> Result<&'static Environment, String> {
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .build()
                .map_err(|e| format!("ONNX Runtime env init failed: {e}"))
        })
        .as_ref()
        .map_err(|e| e.clone())
}
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke as SkStroke, Transform,
};

const IMG_SIZE: usize = 128;
const IMG_LEN: usize = IMG_SIZE * IMG_SIZE;

#[derive(Deserialize)]
struct LabelEntry {
    index: usize,
    #[serde(rename = "char")]
    ch: String,
}

#[derive(Deserialize)]
struct ConfusableEntry {
    chars: Vec<String>,
}

/// Top-5 recognition candidates for a single drawn character.
#[derive(Clone, Debug)]
pub struct OcrPrediction {
    pub top5: Vec<(String, f32)>,
    pub target_prob: f32,
    pub target_rank: Option<usize>,
    pub matched_twin: Option<String>,
}

impl OcrPrediction {
    pub fn top1_char(&self) -> &str {
        self.top5.first().map(|(c, _)| c.as_str()).unwrap_or("")
    }

    pub fn top1_prob(&self) -> f32 {
        self.top5.first().map(|(_, p)| *p).unwrap_or(0.0)
    }

    /// Format top-3 candidates for Qwen prompt context, e.g. `は 78%, ほ 18%, ま 2%`.
    pub fn format_top3(&self) -> String {
        self.top5
            .iter()
            .take(3)
            .map(|(c, p)| format!("{c} {:.0}%", p * 100.0))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

pub struct OnnxRecognizer {
    session: Session,
    labels: Vec<String>,
    label_to_idx: HashMap<String, usize>,
    confusables: HashMap<String, Vec<String>>,
    model_path: PathBuf,
}

/// Resolve an `.onnx` model file (accepts either the `.onnx` file or its folder) and verify `labels.json`.
pub fn resolve_onnx_files(path: &Path) -> Result<(PathBuf, PathBuf, Option<PathBuf>), String> {
    if !path.exists() {
        return Err(format!("ONNX path not found: {}", path.display()));
    }
    let onnx_file = if path.is_dir() {
        ["model.fp16.onnx", "model.int8.onnx", "model.onnx"]
            .iter()
            .map(|f| path.join(f))
            .find(|p| p.is_file())
            .ok_or_else(|| {
                format!(
                    "No model.fp16.onnx / model.int8.onnx / model.onnx found in {}",
                    path.display()
                )
            })?
    } else {
        path.to_path_buf()
    };

    if !onnx_file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
    {
        return Err("Selected file is not an .onnx model.".into());
    }

    let dir = onnx_file
        .parent()
        .ok_or_else(|| "Invalid ONNX model path.".to_string())?;
    let labels_file = dir.join("labels.json");
    if !labels_file.is_file() {
        return Err(format!(
            "Missing labels.json next to {}",
            onnx_file.display()
        ));
    }
    let confusable_file = dir.join("confusable.json");
    let conf = if confusable_file.is_file() {
        Some(confusable_file)
    } else {
        None
    };
    Ok((onnx_file, labels_file, conf))
}

/// Best-effort lookup for `LT8/japanese-handwriting-onnx` in common local model directories.
pub fn auto_detect_onnx() -> Option<String> {
    let mut dirs_to_check: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Models\japanese-handwriting-onnx"),
        PathBuf::from(r"C:\Models"),
    ];
    if let Some(home) = dirs::home_dir() {
        dirs_to_check.push(home.join("Models").join("japanese-handwriting-onnx"));
        dirs_to_check.push(home.join("models").join("japanese-handwriting-onnx"));
    }
    if let Some(dl) = dirs::download_dir() {
        dirs_to_check.push(dl.join("japanese-handwriting-onnx"));
        dirs_to_check.push(dl);
    }
    for dir in dirs_to_check {
        if let Ok((onnx_file, _, _)) = resolve_onnx_files(&dir) {
            return Some(onnx_file.display().to_string());
        }
    }
    None
}

impl OnnxRecognizer {
    pub fn load(path: &Path) -> Result<Self, String> {
        let (onnx_file, labels_file, confusable_file) = resolve_onnx_files(path)?;

        let labels_raw = std::fs::read_to_string(&labels_file)
            .map_err(|e| format!("Could not read labels.json: {e}"))?;
        let mut entries: Vec<LabelEntry> = serde_json::from_str(&labels_raw)
            .map_err(|e| format!("Invalid labels.json: {e}"))?;
        entries.sort_by_key(|e| e.index);

        let mut labels = Vec::with_capacity(entries.len());
        let mut label_to_idx = HashMap::with_capacity(entries.len());
        for (i, e) in entries.into_iter().enumerate() {
            label_to_idx.insert(e.ch.clone(), i);
            labels.push(e.ch);
        }
        if labels.is_empty() {
            return Err("labels.json has no classes.".into());
        }

        let mut confusables: HashMap<String, Vec<String>> = HashMap::new();
        if let Some(cf) = confusable_file {
            if let Ok(raw) = std::fs::read_to_string(&cf) {
                if let Ok(list) = serde_json::from_str::<Vec<ConfusableEntry>>(&raw) {
                    for entry in list {
                        for a in &entry.chars {
                            let twins = confusables.entry(a.clone()).or_default();
                            for b in &entry.chars {
                                if b != a && !twins.contains(b) {
                                    twins.push(b.clone());
                                }
                            }
                        }
                    }
                }
            }
        }

        let env = ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| format!("ONNX Runtime init failed: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("ONNX thread config failed: {e}"))?
            .commit_from_file(&onnx_file)
            .map_err(|e| format!("Could not load ONNX model: {e}"))?;

        Ok(Self {
            session,
            labels,
            label_to_idx,
            confusables,
            model_path: onnx_file,
        })
    }

    pub fn class_count(&self) -> usize {
        self.labels.len()
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    /// Run one batched ONNX inference over multiple stroke groups (optional target char per item).
    pub fn predict_batch(
        &mut self,
        items: &[(&[Stroke], Option<&str>)],
    ) -> Result<Vec<Option<OcrPrediction>>, String> {
        let mut valid_indices = Vec::with_capacity(items.len());
        let mut flat_input: Vec<f32> = Vec::new();

        for (i, (strokes, _)) in items.iter().enumerate() {
            if let Some(plane) = rasterize_128(strokes) {
                valid_indices.push(i);
                flat_input.extend_from_slice(&plane);
            }
        }

        let mut results: Vec<Option<OcrPrediction>> = vec![None; items.len()];
        if valid_indices.is_empty() {
            return Ok(results);
        }

        let batch_n = valid_indices.len();
        let tensor = Tensor::from_array(([batch_n, 1usize, IMG_SIZE, IMG_SIZE], flat_input))
            .map_err(|e| format!("ONNX input tensor error: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => tensor])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;
        let (_shape, logits) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ONNX output tensor error: {e}"))?;

        let num_classes = self.labels.len();
        if logits.len() < batch_n * num_classes {
            return Err(format!(
                "ONNX output size mismatch: got {} logits for {batch_n}x{num_classes}",
                logits.len()
            ));
        }

        for (row_i, &orig_idx) in valid_indices.iter().enumerate() {
            let row = &logits[row_i * num_classes..(row_i + 1) * num_classes];
            let probs = softmax(row);

            // Top-5 classes
            let mut top5: Vec<(usize, f32)> = Vec::with_capacity(6);
            for (c_idx, &p) in probs.iter().enumerate() {
                if top5.len() < 5 || p > top5.last().unwrap().1 {
                    top5.push((c_idx, p));
                    top5.sort_by(|a, b| b.1.total_cmp(&a.1));
                    if top5.len() > 5 {
                        top5.pop();
                    }
                }
            }
            let top5_chars: Vec<(String, f32)> = top5
                .iter()
                .map(|&(idx, p)| (self.labels[idx].clone(), p))
                .collect();

            // Target evaluation (including confusable twins from confusable.json)
            let mut target_prob = 0.0f32;
            let mut target_rank: Option<usize> = None;
            let mut matched_twin: Option<String> = None;

            if let Some(target) = items[orig_idx].1 {
                let mut candidates: Vec<&str> = vec![target];
                if let Some(twins) = self.confusables.get(target) {
                    for tw in twins {
                        candidates.push(tw.as_str());
                    }
                }
                let mut best_p = 0.0f32;
                let mut best_cand: Option<&str> = None;
                for cand in candidates {
                    if let Some(&idx) = self.label_to_idx.get(cand) {
                        let p = probs[idx];
                        if p >= best_p {
                            best_p = p;
                            best_cand = Some(cand);
                        }
                    }
                }
                target_prob = best_p;
                if let Some(bc) = best_cand {
                    if bc != target {
                        matched_twin = Some(bc.to_string());
                    }
                    let rank = probs.iter().filter(|&&p| p > best_p).count() + 1;
                    target_rank = Some(rank);
                }
            }

            results[orig_idx] = Some(OcrPrediction {
                top5: top5_chars,
                target_prob,
                target_rank,
                matched_twin,
            });
        }

        Ok(results)
    }

    /// Check a single character against `target` (Hiragana, Katakana, or any of 2,965 Kanji).
    pub fn check_single(
        &mut self,
        target: &str,
        romaji: &str,
        strokes: &[Stroke],
    ) -> Result<(CheckResult, Option<OcrPrediction>), String> {
        let preds = self.predict_batch(&[(strokes, Some(target))])?;
        let Some(pred) = preds.into_iter().next().flatten() else {
            return Ok((
                CheckResult {
                    verdict: Verdict::Empty,
                    score: 0,
                    best_glyph: String::new(),
                    best_romaji: String::new(),
                    message: "Draw the character first, then press Check.".into(),
                },
                None,
            ));
        };
        let res = grade_prediction(target, romaji, &pred);
        Ok((res, Some(pred)))
    }

    /// Check a multi-character word/sentence (target slots or 3,082-class freehand OCR!) in one batch.
    pub fn check_word(
        &mut self,
        target_text: &str,
        strokes: &[Stroke],
        canvas_w: f32,
    ) -> Result<(SequenceCheckResult, String), String> {
        if strokes.is_empty() {
            return Ok((
                SequenceCheckResult {
                    verdict: Verdict::Empty,
                    avg_score: 0,
                    drawn_count: 0,
                    total_count: checker::target_chars(target_text).len(),
                    recognized_text: String::new(),
                    chars: Vec::new(),
                    summary: "Write on the canvas first, then press Check or AI Check.".into(),
                },
                String::new(),
            ));
        }

        let targets = checker::target_chars(target_text);
        if targets.is_empty() {
            // Freehand mode: cluster strokes left-to-right and recognize across all 3,082 classes!
            let clusters = checker::cluster_strokes_horizontal(strokes);
            let batch_refs: Vec<(&[Stroke], Option<&str>)> =
                clusters.iter().map(|c| (c.as_slice(), None)).collect();
            let preds = self.predict_batch(&batch_refs)?;

            let mut grades = Vec::with_capacity(preds.len());
            let mut recognized = String::new();
            let mut score_sum = 0u32;
            let mut ai_lines = Vec::new();

            for (i, pred) in preds.into_iter().enumerate() {
                if let Some(p) = pred {
                    let ch = p.top1_char().to_string();
                    let sc = prob_to_score(p.top1_prob(), Some(1));
                    recognized.push_str(&ch);
                    score_sum += sc as u32;
                    ai_lines.push(format!("Char {}: {}", i + 1, p.format_top3()));
                    grades.push(CharGrade {
                        glyph: ch.clone(),
                        verdict: if p.top1_prob() >= 0.45 {
                            Verdict::Pass
                        } else {
                            Verdict::Close
                        },
                        score: sc,
                        note: format!("{ch} ({:.0}%)", p.top1_prob() * 100.0),
                    });
                }
            }
            let avg = if grades.is_empty() {
                0
            } else {
                (score_sum / grades.len() as u32) as u8
            };
            let summary = if recognized.is_empty() {
                "Could not recognize freehand writing.".into()
            } else {
                format!(
                    "ONNX read: {recognized} ({} chars · avg {avg}%). Click AI Check to explain meaning & review!",
                    grades.len()
                )
            };
            let res = SequenceCheckResult {
                verdict: if avg >= 60 { Verdict::Pass } else { Verdict::Close },
                avg_score: avg,
                drawn_count: grades.len(),
                total_count: grades.len(),
                recognized_text: recognized,
                chars: grades,
                summary,
            };
            return Ok((res, ai_lines.join(" | ")));
        }

        let n = targets.len();
        let slot_w = (canvas_w / n as f32).max(1.0);
        let mut buckets: Vec<Vec<Stroke>> = vec![Vec::new(); n];
        for s in strokes {
            if let Some((cx, _)) = checker::stroke_center(s) {
                let idx = ((cx / slot_w).floor() as isize).clamp(0, (n - 1) as isize) as usize;
                buckets[idx].push(s.clone());
            }
        }

        let target_strings: Vec<String> = targets.iter().map(|c| c.to_string()).collect();
        let batch_refs: Vec<(&[Stroke], Option<&str>)> = buckets
            .iter()
            .zip(target_strings.iter())
            .map(|(b, t)| (b.as_slice(), Some(t.as_str())))
            .collect();
        let preds = self.predict_batch(&batch_refs)?;

        let mut grades = Vec::with_capacity(n);
        let mut drawn = 0usize;
        let mut passed = 0usize;
        let mut score_sum = 0u32;
        let mut parts = Vec::with_capacity(n);
        let mut ai_lines = Vec::new();

        for (t_str, pred) in target_strings.iter().zip(preds) {
            let Some(p) = pred else {
                grades.push(CharGrade {
                    glyph: t_str.clone(),
                    verdict: Verdict::Empty,
                    score: 0,
                    note: format!("{t_str}: empty"),
                });
                parts.push(format!("{t_str} —"));
                continue;
            };
            let gr = grade_prediction(t_str, "", &p);
            drawn += 1;
            if gr.verdict == Verdict::Pass {
                passed += 1;
            }
            score_sum += gr.score as u32;
            let tag = match gr.verdict {
                Verdict::Pass => "OK",
                Verdict::Close => "close",
                Verdict::Wrong => "check",
                Verdict::Empty => "—",
            };
            parts.push(format!("{t_str} {}% ({tag})", gr.score));
            ai_lines.push(format!("Target {t_str} -> ONNX top3: [{}]", p.format_top3()));
            grades.push(CharGrade {
                glyph: t_str.clone(),
                verdict: gr.verdict,
                score: gr.score,
                note: gr.message,
            });
        }

        let avg = if drawn == 0 {
            0
        } else {
            (score_sum / drawn as u32) as u8
        };
        let verdict = if drawn == 0 {
            Verdict::Empty
        } else if passed == n || (passed * 4 >= drawn * 3 && avg >= 65) {
            Verdict::Pass
        } else if avg >= 45 {
            Verdict::Close
        } else {
            Verdict::Wrong
        };
        let summary = format!(
            "ONNX: {passed}/{n} readable (drawn {drawn}/{n} · avg {avg}%): {}",
            parts.join("  ·  ")
        );
        Ok((
            SequenceCheckResult {
                verdict,
                avg_score: avg,
                drawn_count: drawn,
                total_count: n,
                recognized_text: targets.iter().collect(),
                chars: grades,
                summary,
            },
            ai_lines.join("\n"),
        ))
    }

    /// Grade the entire All-Kana Sheet in ONE batched ONNX call!
    pub fn check_sheet(
        &mut self,
        cells: &[SheetCellSpec],
        cols: usize,
        rows: usize,
        canvas_w: f32,
        canvas_h: f32,
        strokes: &[Stroke],
    ) -> Result<(SheetCheckResult, String), String> {
        let total = cells.len();
        if total == 0 || cols == 0 || rows == 0 {
            return Ok((
                SheetCheckResult {
                    drawn_count: 0,
                    passed_count: 0,
                    close_count: 0,
                    wrong_count: 0,
                    avg_score: 0,
                    cells: Vec::new(),
                    summary: "Empty sheet.".into(),
                },
                String::new(),
            ));
        }

        let cell_w = (canvas_w / cols as f32).max(1.0);
        let cell_h = (canvas_h / rows as f32).max(1.0);
        let mut buckets: Vec<Vec<Stroke>> = vec![Vec::new(); total];

        for s in strokes {
            if let Some((cx, cy)) = checker::stroke_center(s) {
                let col = ((cx / cell_w).floor() as isize).clamp(0, (cols - 1) as isize) as usize;
                let row = ((cy / cell_h).floor() as isize).clamp(0, (rows - 1) as isize) as usize;
                let idx = row * cols + col;
                if idx < total {
                    buckets[idx].push(s.clone());
                }
            }
        }

        let batch_refs: Vec<(&[Stroke], Option<&str>)> = buckets
            .iter()
            .zip(cells.iter())
            .map(|(b, spec)| {
                if spec.glyph.is_empty() {
                    (&[][..], None)
                } else {
                    (b.as_slice(), Some(spec.glyph.as_str()))
                }
            })
            .collect();
        let preds = self.predict_batch(&batch_refs)?;

        let mut out = Vec::with_capacity(total);
        let mut drawn = 0usize;
        let mut passed = 0usize;
        let mut close = 0usize;
        let mut wrong = 0usize;
        let mut score_sum = 0u32;
        let mut weak_ui: Vec<String> = Vec::new();
        let mut ai_weak_details: Vec<String> = Vec::new();

        for (spec, pred) in cells.iter().zip(preds) {
            let Some(p) = pred else {
                out.push(CharGrade {
                    glyph: spec.glyph.clone(),
                    verdict: Verdict::Empty,
                    score: 0,
                    note: String::new(),
                });
                continue;
            };
            let gr = grade_prediction(&spec.glyph, &spec.romaji, &p);
            drawn += 1;
            score_sum += gr.score as u32;
            match gr.verdict {
                Verdict::Pass => passed += 1,
                Verdict::Close => {
                    close += 1;
                    weak_ui.push(format!("{} ({}%)", spec.glyph, gr.score));
                    ai_weak_details.push(format!(
                        "{} ({}) -> ONNX: [{}]",
                        spec.glyph,
                        spec.romaji,
                        p.format_top3()
                    ));
                }
                Verdict::Wrong => {
                    wrong += 1;
                    weak_ui.push(format!("{} ({}%)", spec.glyph, gr.score));
                    ai_weak_details.push(format!(
                        "{} ({}) -> ONNX: [{}]",
                        spec.glyph,
                        spec.romaji,
                        p.format_top3()
                    ));
                }
                Verdict::Empty => {}
            }
            out.push(CharGrade {
                glyph: spec.glyph.clone(),
                verdict: gr.verdict,
                score: gr.score,
                note: gr.message,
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
        } else if weak_ui.is_empty() {
            format!("ONNX: All {drawn} drawn characters look readable! (Avg {avg}%)")
        } else {
            let preview: Vec<_> = weak_ui.iter().take(8).cloned().collect();
            format!(
                "ONNX checked {drawn}: {passed} pass · {close} close · {wrong} needs practice (Avg {avg}%). Focus next: {}",
                preview.join(", ")
            )
        };

        let ai_notes = if ai_weak_details.is_empty() {
            format!("All {drawn} characters passed cleanly (avg {avg}%).")
        } else {
            ai_weak_details
                .into_iter()
                .take(12)
                .collect::<Vec<_>>()
                .join("\n")
        };

        Ok((
            SheetCheckResult {
                drawn_count: drawn,
                passed_count: passed,
                close_count: close,
                wrong_count: wrong,
                avg_score: avg,
                cells: out,
                summary,
            },
            ai_notes,
        ))
    }
}

fn grade_prediction(target: &str, romaji: &str, pred: &OcrPrediction) -> CheckResult {
    let prob = pred.target_prob;
    let rank = pred.target_rank;
    let top1_c = pred.top1_char();
    let top1_p = pred.top1_prob();
    let score = prob_to_score(prob, rank);

    let (verdict, message) = if rank == Some(1) || prob >= 0.25 || (rank.is_some_and(|r| r <= 3) && prob >= 0.12) {
        let twin_note = match &pred.matched_twin {
            Some(tw) => format!(" (matches visually identical {tw})"),
            None => String::new(),
        };
        let rom = if romaji.is_empty() {
            String::new()
        } else {
            format!(" ({romaji})")
        };
        (
            Verdict::Pass,
            format!("Nice! ONNX recognizes {target}{rom}{twin_note}."),
        )
    } else if rank.is_some_and(|r| r <= 5) || prob >= 0.05 {
        (
            Verdict::Close,
            format!(
                "Close to {target}, though ONNX leaned toward {top1_c} ({:.0}%).",
                top1_p * 100.0
            ),
        )
    } else {
        (
            Verdict::Wrong,
            format!(
                "ONNX read this as {top1_c} ({:.0}%) instead of {target}. Try toggling Ghost guide.",
                top1_p * 100.0
            ),
        )
    };

    CheckResult {
        verdict,
        score,
        best_glyph: top1_c.to_string(),
        best_romaji: String::new(),
        message,
    }
}

fn prob_to_score(prob: f32, rank: Option<usize>) -> u8 {
    let p = prob.clamp(0.0, 1.0);
    let base = if p >= 0.50 {
        84.0 + (p - 0.50) * 32.0
    } else if p >= 0.15 {
        62.0 + ((p - 0.15) / 0.35) * 22.0
    } else {
        (p / 0.15) * 62.0
    };
    let boosted = if rank == Some(1) && base < 80.0 {
        base.max(80.0)
    } else {
        base
    };
    boosted.round().clamp(0.0, 100.0) as u8
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-12);
    for v in &mut exps {
        *v /= sum;
    }
    exps
}

/// Rasterize strokes into a centered 128x128 grayscale float32 plane (0 = black ink, 255 = white paper).
fn rasterize_128(strokes: &[Stroke]) -> Option<Vec<f32>> {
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
    let margin = 14.0f32;
    let inner = IMG_SIZE as f32 - 2.0 * margin;
    let scale = inner / bw.max(bh);
    let off_x = (IMG_SIZE as f32 - bw * scale) * 0.5;
    let off_y = (IMG_SIZE as f32 - bh * scale) * 0.5;

    let mut pixmap = Pixmap::new(IMG_SIZE as u32, IMG_SIZE as u32)?;
    pixmap.fill(Color::WHITE);

    let mut paint = Paint::default();
    paint.set_color(Color::BLACK);
    paint.anti_alias = true;

    let stroke_w = 5.0f32;
    let sk_stroke = SkStroke {
        width: stroke_w,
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
            pb.push_circle(cx, cy, stroke_w * 0.5);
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

    let rgba = pixmap.data();
    let mut out = Vec::with_capacity(IMG_LEN);
    for px in rgba.as_chunks::<4>().0 {
        // White background = 255.0, black ink = 0.0
        out.push(px[0] as f32);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stroke::Point;

    fn stroke(pts: &[(f32, f32)]) -> Stroke {
        let p: Vec<Point> = pts
            .iter()
            .enumerate()
            .map(|(i, &(x, y))| Point::new(x, y, i as u32 * 10))
            .collect();
        Stroke { raw: p.clone(), path: p, width: 12.0 }
    }

    #[test]
    fn rasterizes_128_grayscale_plane() {
        let s = stroke(&[(100.0, 50.0), (50.0, 150.0), (105.0, 250.0)]);
        let plane = rasterize_128(&[s]).unwrap();
        assert_eq!(plane.len(), IMG_LEN);
        assert!(plane.iter().any(|&v| v < 10.0));
        assert!(plane.iter().any(|&v| v > 245.0));
    }

    #[test]
    fn runs_real_onnx_model_if_present() {
        let Some(model_path) = auto_detect_onnx() else {
            return; // Skip cleanly on CI / machines without local model downloaded
        };
        let mut rec = OnnxRecognizer::load(Path::new(&model_path)).expect("load ONNX model");
        assert!(rec.class_count() > 3000);

        // Draw く (chevron) and verify ONNX recognizes it!
        let ku = vec![stroke(&[(520.0, 120.0), (280.0, 390.0), (530.0, 680.0)])];
        let (res, pred) = rec.check_single("く", "ku", &ku).expect("ONNX inference");
        assert_eq!(res.verdict, Verdict::Pass, "got res={res:?}, pred={pred:?}");
    }
}
