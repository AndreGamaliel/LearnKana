#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

slint::include_modules!();

use learnkana_core::{
    ai::{self, AiTask},
    canvas::Canvas,
    checker::{self, CharGrade, HandwritingChecker, SheetCellSpec, Verdict},
    dictionary::{Dictionary, SentenceEntry, WordEntry},
    grammar::{self, Severity},
    kana::{self, Kana, Script},
    kanji, lessons, libra_tts,
    onnx_ocr::{self, OnnxRecognizer},
    progress::Progress,
    session::{Session, SessionKind},
    settings::{parse_hex, to_hex, Settings, ThemeMode},
    tts::{self, TtsEngine},
};
use slint::{
    Color, ComponentHandle, Image, ModelRc, Rgba8Pixel, SharedPixelBuffer, SharedString, Timer,
    TimerMode, VecModel,
};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    num::NonZero,
    path::PathBuf,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

enum TtsCmd {
    Load(Option<PathBuf>),
    Speak {
        text: String,
        voice: String,
        lang: String,
        speed: f32,
    },
    PrewarmKana {
        voice: String,
        lang: String,
    },
    ClearCache,
}

fn spawn_tts_worker(
    ui_weak: slint::Weak<MainWindow>,
    cancel_flag: Arc<AtomicBool>,
    prewarm_stop: Arc<AtomicBool>,
) -> mpsc::Sender<TtsCmd> {
    let (tx, rx) = mpsc::channel::<TtsCmd>();
    std::thread::spawn(move || {
        let mut engine: Option<TtsEngine> = None;
        let mut cache: HashMap<(String, String, String, String), Vec<f32>> = HashMap::new();
        let cache_dir = tts::default_cache_dir();
        let mut sink_handle: Option<rodio::MixerDeviceSink> = None;
        let mut player: Option<rodio::Player> = None;

        let set_speaking = |ui_w: &slint::Weak<MainWindow>, speaking: bool| {
            let ui_w = ui_w.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = ui_w.upgrade() {
                    ui.set_tts_speaking(speaking);
                }
            });
        };

        let update_cache_ui = |ui_w: &slint::Weak<MainWindow>, dir: &Option<PathBuf>| {
            let count = dir.as_deref().map(|d| tts::cache_stats(d).0).unwrap_or(0) as i32;
            let ui_w = ui_w.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = ui_w.upgrade() {
                    ui.set_tts_cache_count(count);
                }
            });
        };

        let set_prewarm_ui = |ui_w: &slint::Weak<MainWindow>, active: bool, msg: String| {
            let ui_w = ui_w.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = ui_w.upgrade() {
                    ui.set_tts_prewarming(active);
                    ui.set_tts_prewarm_status(msg.into());
                }
            });
        };

        while let Ok(mut cmd) = rx.recv() {
            // Coalesce queued Speak requests so rapid clicks play only the latest utterance,
            // while still honoring interleaved Load / ClearCache requests immediately.
            while let Ok(next) = rx.try_recv() {
                match (&cmd, &next) {
                    (TtsCmd::Load(path_opt), _) => {
                        cache.clear();
                        engine = path_opt.as_ref().and_then(|p| match TtsEngine::load(p) {
                            Ok(e) => Some(e),
                            Err(err) => {
                                eprintln!("TTS load error: {err}");
                                None
                            }
                        });
                        cmd = next;
                    }
                    (TtsCmd::ClearCache, _) => {
                        cache.clear();
                        if let Some(dir) = &cache_dir {
                            let _ = tts::clear_cache(dir);
                        }
                        update_cache_ui(&ui_weak, &cache_dir);
                        cmd = next;
                    }
                    _ => {
                        cmd = next;
                    }
                }
            }

            cancel_flag.store(false, Ordering::Relaxed);

            match cmd {
                TtsCmd::Load(path_opt) => {
                    cache.clear();
                    engine = path_opt.and_then(|p| match TtsEngine::load(&p) {
                        Ok(e) => Some(e),
                        Err(err) => {
                            eprintln!("TTS load error: {err}");
                            None
                        }
                    });
                }
                TtsCmd::ClearCache => {
                    cache.clear();
                    if let Some(dir) = &cache_dir {
                        let _ = tts::clear_cache(dir);
                    }
                    update_cache_ui(&ui_weak, &cache_dir);
                }
                TtsCmd::PrewarmKana { voice, lang } => {
                    let Some(tts) = engine.as_mut() else {
                        set_prewarm_ui(&ui_weak, false, "Load a TTS engine first.".into());
                        continue;
                    };
                    let Some(dir) = &cache_dir else {
                        set_prewarm_ui(&ui_weak, false, "Cache directory unavailable.".into());
                        continue;
                    };
                    prewarm_stop.store(false, Ordering::Relaxed);
                    set_prewarm_ui(&ui_weak, true, "Starting 92-kana pre-cache...".into());

                    // 46 basic Hiragana + 46 basic Katakana = 92 clips.
                    let basic = kana::first_groups(10);
                    let mut glyphs: Vec<&'static str> = Vec::with_capacity(92);
                    for k in &basic {
                        glyphs.push(k.hira);
                    }
                    for k in &basic {
                        glyphs.push(k.kata);
                    }

                    let engine_tag = tts.engine_tag();
                    let total = glyphs.len();
                    let mut done = 0usize;
                    let mut interrupted = false;

                    for g in glyphs {
                        if prewarm_stop.load(Ordering::Relaxed)
                            || cancel_flag.load(Ordering::Relaxed)
                        {
                            interrupted = true;
                            break;
                        }
                        if tts::load_cached_pcm(dir, engine_tag, &lang, &voice, g).is_some() {
                            done += 1;
                            continue;
                        }
                        set_prewarm_ui(
                            &ui_weak,
                            true,
                            format!("Pre-caching kana ({done} / {total}): {g} ..."),
                        );
                        match tts.synthesize_streaming_cancellable(
                            g,
                            &voice,
                            &lang,
                            1.0,
                            &cancel_flag,
                            |_| {},
                        ) {
                            Ok(pcm) if !pcm.is_empty() => {
                                tts::save_cached_pcm(dir, engine_tag, &lang, &voice, g, &pcm);
                                done += 1;
                                update_cache_ui(&ui_weak, &cache_dir);
                            }
                            Err(e) if e == "Cancelled" => {
                                interrupted = true;
                                break;
                            }
                            _ => {
                                done += 1;
                            }
                        }
                    }

                    let msg = if interrupted {
                        format!("Pre-cache paused at {done} / {total} kana.")
                    } else {
                        format!("All {total} basic kana cached for instant playback!")
                    };
                    set_prewarm_ui(&ui_weak, false, msg);
                }
                TtsCmd::Speak {
                    text,
                    voice,
                    lang,
                    speed,
                } => {
                    let Some(tts) = engine.as_mut() else {
                        continue;
                    };
                    if sink_handle.is_none() {
                        if let Ok(handle) = rodio::DeviceSinkBuilder::open_default_sink() {
                            let p = rodio::Player::connect_new(handle.mixer());
                            player = Some(p);
                            sink_handle = Some(handle);
                        }
                    }

                    let engine_tag = tts.engine_tag();
                    let is_kokoro = tts.is_kokoro();
                    let cache_voice = if is_kokoro && (speed - 1.0).abs() > 0.05 {
                        format!("{voice}@{:.2}", speed)
                    } else {
                        voice.clone()
                    };
                    let key = (
                        engine_tag.to_string(),
                        lang.clone(),
                        cache_voice.clone(),
                        text.clone(),
                    );
                    let cached_pcm = if let Some(cached) = cache.get(&key) {
                        Some(cached.clone())
                    } else if let Some(dir) = &cache_dir {
                        tts::load_cached_pcm(dir, engine_tag, &lang, &cache_voice, &text).inspect(
                            |pcm| {
                                if cache.len() >= 128 {
                                    cache.clear();
                                }
                                cache.insert(key.clone(), pcm.clone());
                            },
                        )
                    } else {
                        None
                    };

                    let playback_speed = if is_kokoro {
                        1.0
                    } else {
                        speed.clamp(0.6, 1.25)
                    };

                    if let Some(samples) = cached_pcm {
                        if let Some(p) = &player {
                            p.clear();
                            p.set_speed(playback_speed);
                            let buf = rodio::buffer::SamplesBuffer::new(
                                NonZero::new(1).unwrap(),
                                NonZero::new(tts::SAMPLE_RATE).unwrap(),
                                samples,
                            );
                            p.append(buf);
                            p.play();
                        }
                        continue;
                    }

                    set_speaking(&ui_weak, true);
                    if let Some(p) = &player {
                        p.clear();
                        p.set_speed(playback_speed);
                    }
                    let player_ref = player.as_ref();
                    let result = tts.synthesize_streaming_cancellable(
                        &text,
                        &voice,
                        &lang,
                        speed,
                        &cancel_flag,
                        |chunk| {
                            if chunk.is_empty() || cancel_flag.load(Ordering::Relaxed) {
                                return;
                            }
                            if let Some(p) = player_ref {
                                let buf = rodio::buffer::SamplesBuffer::new(
                                    NonZero::new(1).unwrap(),
                                    NonZero::new(tts::SAMPLE_RATE).unwrap(),
                                    chunk.to_vec(),
                                );
                                p.append(buf);
                                p.play();
                            }
                        },
                    );
                    set_speaking(&ui_weak, false);

                    match result {
                        Ok(full_pcm) if !full_pcm.is_empty() => {
                            if let Some(dir) = &cache_dir {
                                tts::save_cached_pcm(
                                    dir,
                                    engine_tag,
                                    &lang,
                                    &cache_voice,
                                    &text,
                                    &full_pcm,
                                );
                                update_cache_ui(&ui_weak, &cache_dir);
                            }
                            if cache.len() >= 128 {
                                cache.clear();
                            }
                            cache.insert(key, full_pcm);
                        }
                        Ok(_) => {}
                        Err(e) if e == "Cancelled" => {
                            if let Some(p) = &player {
                                p.clear();
                            }
                        }
                        Err(e) => {
                            eprintln!("TTS error: {e}");
                        }
                    }
                }
            }
        }
    });
    tx
}

/// Fixed canvas resolution for Single Char mode.
const CANVAS_SIZE: u32 = 800;
/// Wide canvas resolution for Word / Sentence mode.
const WORD_CANVAS_W: u32 = 1200;
const WORD_CANVAS_H: u32 = 360;
/// All-Kana Sheet grid dimensions (5 columns x 100px per cell).
const SHEET_COLS: usize = 5;
const SHEET_CELL_PX: u32 = 100;

/// Bundled Japanese font used by the handwriting checker.
const FONT_BYTES: &[u8] = include_bytes!("../ui/fonts/MPLUSRounded1c-Regular.ttf");

fn to_image(canvas: &Canvas) -> Image {
    let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(canvas.width(), canvas.height());
    buf.make_mut_bytes().copy_from_slice(canvas.rgba());
    Image::from_rgba8_premultiplied(buf)
}

fn verdict_code(v: Verdict) -> i32 {
    match v {
        Verdict::Empty => 0,
        Verdict::Pass => 1,
        Verdict::Close => 2,
        Verdict::Wrong => 3,
    }
}

fn word_slots_model(text: &str) -> ModelRc<SharedString> {
    let items: Vec<SharedString> = checker::target_chars(text)
        .into_iter()
        .map(|c| c.to_string().into())
        .collect();
    ModelRc::new(VecModel::from(items))
}

/// Build the 5-column All-Kana Sheet specs & UI rows.
/// `filter`: 0 = Hiragana (46), 1 = Katakana (46), 2 = Both (92).
fn build_sheet(
    filter: i32,
    grades: Option<&[CharGrade]>,
) -> (Vec<SheetCellSpec>, ModelRc<SheetRowItem>, usize) {
    let scripts: &[(&str, Script)] = match filter {
        0 => &[("Hira", Script::Hiragana)],
        1 => &[("Kata", Script::Katakana)],
        _ => &[("Hira", Script::Hiragana), ("Kata", Script::Katakana)],
    };
    let basic_groups = &kana::groups()[..10.min(kana::groups().len())];
    let mut specs = Vec::new();
    let mut ui_rows = Vec::new();
    let mut flat_idx = 0usize;

    for &(prefix, script) in scripts {
        for g in basic_groups {
            let mut row_cells = Vec::with_capacity(SHEET_COLS);
            for col in 0..SHEET_COLS {
                if let Some(k) = g.kana.get(col) {
                    let glyph = k.glyph(script).to_string();
                    let romaji = k.romaji.to_string();
                    let (verdict, score) = grades
                        .and_then(|gs| gs.get(flat_idx))
                        .map(|gr| (verdict_code(gr.verdict), gr.score as i32))
                        .unwrap_or((0, 0));
                    specs.push(SheetCellSpec {
                        glyph: glyph.clone(),
                        romaji: romaji.clone(),
                        script,
                    });
                    row_cells.push(SheetCellItem {
                        glyph: glyph.into(),
                        romaji: romaji.into(),
                        verdict,
                        score,
                    });
                } else {
                    specs.push(SheetCellSpec {
                        glyph: String::new(),
                        romaji: String::new(),
                        script,
                    });
                    row_cells.push(SheetCellItem {
                        glyph: "".into(),
                        romaji: "".into(),
                        verdict: 0,
                        score: 0,
                    });
                }
                flat_idx += 1;
            }
            ui_rows.push(SheetRowItem {
                label: format!("{prefix} · {}", g.name).into(),
                cells: ModelRc::new(VecModel::from(row_cells)),
            });
        }
    }
    let row_count = ui_rows.len();
    (specs, ModelRc::new(VecModel::from(ui_rows)), row_count)
}

fn brush_for_mode(base: f32, mode: i32) -> f32 {
    match mode {
        1 => (base * 0.65).max(3.0),
        2 => (base * 0.36).max(2.5),
        _ => base,
    }
}

fn rope_for_mode(mode: i32) -> f32 {
    match mode {
        1 => 42.0,
        2 => 16.0,
        _ => 90.0,
    }
}

fn upload_active_overlay(ui: &MainWindow, canvas: &Canvas) {
    if let Some((rx, ry, rw, rh, bytes)) = canvas.active_crop_rgba() {
        let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(rw, rh);
        buf.make_mut_bytes().copy_from_slice(&bytes);
        let cw = canvas.width().max(1) as f32;
        let ch = canvas.height().max(1) as f32;
        ui.set_active_x(rx as f32 / cw);
        ui.set_active_y(ry as f32 / ch);
        ui.set_active_w(rw as f32 / cw);
        ui.set_active_h(rh as f32 / ch);
        ui.set_active_image(Image::from_rgba8_premultiplied(buf));
    } else {
        clear_active_overlay(ui);
    }
}

fn clear_active_overlay(ui: &MainWindow) {
    ui.set_active_w(0.0);
    ui.set_active_h(0.0);
}

/// Ink color for a theme style: bit 0 = dark, bit 1 = high contrast.
fn ink_color(style: i32) -> (u8, u8, u8) {
    let dark = style & 1 != 0;
    let high_contrast = style & 2 != 0;
    match (dark, high_contrast) {
        (false, false) => (38, 50, 56),
        (true, false) => (232, 230, 225),
        (false, true) => (0, 0, 0),
        (true, true) => (255, 255, 255),
    }
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
}

fn script_from(i: i32) -> Script {
    if i == 1 {
        Script::Katakana
    } else {
        Script::Hiragana
    }
}

fn kana_rows(script: Script) -> ModelRc<KanaRow> {
    let rows: Vec<KanaRow> = kana::groups()
        .iter()
        .map(|g| {
            let cells: Vec<KanaCell> = g
                .kana
                .iter()
                .map(|k| KanaCell { glyph: k.glyph(script).into(), romaji: k.romaji.into() })
                .collect();
            KanaRow { name: g.name.into(), cells: ModelRc::new(VecModel::from(cells)) }
        })
        .collect();
    ModelRc::new(VecModel::from(rows))
}

fn show_question(ui: &MainWindow, s: &Session) {
    let Some(q) = s.current() else { return };
    let options: Vec<SharedString> = q.options.iter().map(|o| o.as_str().into()).collect();
    let label = match s.kind() {
        SessionKind::Review => format!("Review {} of {}", s.position(), s.total()),
        SessionKind::Practice { .. } => format!("Question {} of {}", s.position(), s.total()),
    };
    ui.set_quiz_progress(label.into());
    ui.set_quiz_prompt(q.prompt.as_str().into());
    ui.set_quiz_options(ModelRc::new(VecModel::from(options)));
    ui.set_quiz_typed(s.is_typed());
    ui.set_quiz_answered(false);
    ui.set_quiz_chosen(-1);
    ui.set_quiz_correct_index(q.answer as i32);
    ui.set_quiz_feedback("".into());
    ui.set_quiz_last_correct(false);
}

fn update_summary(ui: &MainWindow, progress: &Progress) {
    match progress.summary(now_secs()) {
        Ok(s) => {
            ui.set_due_count(s.due_count as i32);
            ui.set_studied_count(s.studied_count as i32);
            let acc = match s.accuracy_pct() {
                Some(p) => format!("{p}%"),
                None => "—".to_string(),
            };
            ui.set_accuracy_text(acc.into());
            ui.set_hira_unlocked(s.hira_unlocked as i32);
            ui.set_kata_unlocked(s.kata_unlocked as i32);
        }
        Err(e) => eprintln!("could not read summary: {e}"),
    }
}

fn show_answer(ui: &MainWindow, s: &Session, progress: &Progress, ok: bool, chosen: i32) {
    if let Some(q) = s.current() {
        if let Err(e) = progress.review_item(&q.item_id, ok, now_secs()) {
            eprintln!("could not save progress: {e}");
        }
    }
    ui.set_quiz_answered(true);
    ui.set_quiz_last_correct(ok);
    ui.set_quiz_chosen(chosen);
    let text = if ok {
        "Correct!".to_string()
    } else {
        format!("Not quite. Answer: {}", s.correct_text())
    };
    ui.set_quiz_feedback(text.into());
}

fn write_list() -> Vec<(&'static str, Kana)> {
    kana::groups()
        .iter()
        .flat_map(|g| g.kana.iter().map(move |&k| (g.name, k)))
        .collect()
}

fn clear_check_feedback(ui: &MainWindow) {
    ui.set_write_check_verdict(0);
    ui.set_write_check_message("".into());
    ui.set_write_check_score("".into());
}

fn show_write_target(ui: &MainWindow, list: &[(&str, Kana)], idx: usize, script: Script) {
    let (group_name, kana) = list[idx];
    let glyph = kana.glyph(script);
    ui.set_write_target_glyph(glyph.into());
    ui.set_write_target_romaji(kana.romaji.into());
    ui.set_write_target_meta(format!("{group_name} · {} / {}", idx + 1, list.len()).into());
    ui.set_write_target_is_combo(glyph.chars().count() > 1);
    clear_check_feedback(ui);
}

fn words_model(entries: Vec<WordEntry>) -> ModelRc<WordItem> {
    let items: Vec<WordItem> = entries
        .into_iter()
        .map(|w| {
            let mut parts = Vec::new();
            if w.jlpt > 0 {
                parts.push(format!("N{}", w.jlpt));
            }
            if !w.pos.is_empty() {
                parts.push(w.pos.clone());
            }
            if !w.topic.is_empty() {
                parts.push(w.topic.clone());
            }
            WordItem {
                jp: w.display_jp().into(),
                reading: w.reading.clone().into(),
                has_reading: w.has_distinct_reading(),
                romaji: w.romaji.into(),
                meaning: w.meaning.into(),
                meta: parts.join(" · ").into(),
            }
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn sentences_model(entries: Vec<SentenceEntry>) -> ModelRc<SentenceItem> {
    let items: Vec<SentenceItem> = entries
        .into_iter()
        .map(|s| {
            let mut parts = Vec::new();
            if s.jlpt > 0 {
                parts.push(format!("N{}", s.jlpt));
            }
            if !s.topic.is_empty() {
                parts.push(s.topic);
            }
            if !s.attribution.is_empty() {
                parts.push(s.attribution);
            }
            SentenceItem {
                japanese: s.japanese.into(),
                reading: s.reading.into(),
                romaji: s.romaji.into(),
                english: s.english.into(),
                meta: parts.join(" · ").into(),
            }
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn topics_model(mut list: Vec<String>) -> ModelRc<SharedString> {
    list.insert(0, "All".to_string());
    let items: Vec<SharedString> = list.into_iter().map(Into::into).collect();
    ModelRc::new(VecModel::from(items))
}

fn lessons_model() -> ModelRc<LessonItem> {
    let items: Vec<LessonItem> = lessons::load_lessons()
        .into_iter()
        .map(|l| {
            let examples: Vec<SharedString> = l.examples.into_iter().map(Into::into).collect();
            LessonItem {
                stage: l.stage.into(),
                title: l.title.into(),
                summary: l.summary.into(),
                body: l.body.trim().into(),
                examples: ModelRc::new(VecModel::from(examples)),
            }
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn model_items_model(options: &[ai::ModelOption]) -> ModelRc<ModelItem> {
    let items: Vec<ModelItem> = options
        .iter()
        .map(|o| ModelItem {
            label: o.label.clone().into(),
            path: o.path.clone().into(),
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn refresh_ai_runtime(ui: &MainWindow) {
    let st = ai::server_status();
    ui.set_ai_server_warm(st.running);
    let label = if st.running {
        format!("Warm in VRAM · {}", st.model_name)
    } else if ai::resolve_server_runner(ui.get_ai_runner_path().as_str()).is_some() {
        "Cold (keeps warm after 1st ask)".to_string()
    } else {
        "One-shot CLI (add llama-server for warm VRAM)".to_string()
    };
    ui.set_ai_server_label(label.into());
    ui.set_ai_cache_count(ai::cache_count() as i32);
}

fn kanji_model() -> ModelRc<KanjiItem> {
    let items: Vec<KanjiItem> = kanji::load_starter_kanji()
        .into_iter()
        .map(|k| {
            let meta = if k.jlpt > 0 {
                format!("JLPT N{} · {} strokes", k.jlpt, k.strokes)
            } else {
                format!("{} strokes", k.strokes)
            };
            KanjiItem {
                literal: k.literal.into(),
                meanings: k.meanings.into(),
                on_readings: k.on_readings.into(),
                kun_readings: k.kun_readings.into(),
                meta: meta.into(),
                examples: k.examples.into(),
            }
        })
        .collect();
    ModelRc::new(VecModel::from(items))
}

fn sync_tts_engine_ui(ui: &MainWindow, resolved_path: Option<&std::path::Path>) {
    let is_kokoro = resolved_path.is_some_and(tts::path_is_kokoro);
    ui.set_tts_is_kokoro(is_kokoro);
    let cur = ui.get_tts_voice().to_string();
    if is_kokoro && !cur.starts_with("jf_") {
        ui.set_tts_voice("jf_alpha".into());
    } else if !is_kokoro && cur.starts_with("jf_") {
        ui.set_tts_voice("maya".into());
    }
    let count = tts::default_cache_dir()
        .as_deref()
        .map(|d| tts::cache_stats(d).0)
        .unwrap_or(0) as i32;
    ui.set_tts_cache_count(count);
}

fn format_chat_transcript(
    history: &[ai::ChatTurn],
    live_user: Option<&str>,
    live_reply: &str,
) -> String {
    if history.is_empty() && live_user.is_none() {
        return live_reply.to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    for t in history {
        parts.push(format!("You: {}\n\nTutor: {}", t.user, t.assistant));
    }
    if let Some(u) = live_user {
        parts.push(format!("You: {u}\n\nTutor: {live_reply}"));
    }
    parts.join("\n\n---\n\n")
}

fn main() -> Result<(), slint::PlatformError> {
    let ui = MainWindow::new()?;
    let canvas = Rc::new(RefCell::new(Canvas::new(CANVAS_SIZE)));
    let started = Rc::new(RefCell::new(Instant::now()));
    let settings_path: Option<PathBuf> = Settings::default_path();

    // Apply saved settings.
    let settings = settings_path
        .as_deref()
        .map(Settings::load)
        .unwrap_or_default();
    {
        let theme = ui.global::<Theme>();
        theme.set_mode(settings.theme.to_index());
        if let Some((r, g, b)) = parse_hex(&settings.accent) {
            theme.set_accent_base(Color::from_rgb_u8(r, g, b));
        }
        theme.set_accent_hex(settings.accent.clone().into());
        theme.set_font_scale(settings.font_scale);
        theme.set_high_contrast(settings.high_contrast);
    }
    ui.set_brush_size(settings.brush_size);
    ui.set_stabilizer(settings.stabilizer);
    ui.set_show_guide(settings.show_guide);
    ui.set_show_reading(settings.show_reading);
    ui.set_show_romaji(settings.show_romaji);
    let onnx_rec: Rc<RefCell<Option<OnnxRecognizer>>> = Rc::new(RefCell::new(None));
    let tts_cancel = Arc::new(AtomicBool::new(false));
    let tts_prewarm_stop = Arc::new(AtomicBool::new(false));
    let tts_tx = Rc::new(spawn_tts_worker(
        ui.as_weak(),
        tts_cancel.clone(),
        tts_prewarm_stop.clone(),
    ));
    let default_settings = Settings::default();
    let initial_models_dir = if !settings.models_dir.trim().is_empty() {
        settings.models_dir.clone()
    } else {
        default_settings.models_dir.clone()
    };
    let initial_llama_dir = if !settings.llama_dir.trim().is_empty() {
        settings.llama_dir.clone()
    } else {
        default_settings.llama_dir.clone()
    };
    let initial_onnx_path = if !settings.ai_onnx_path.is_empty() {
        settings.ai_onnx_path.clone()
    } else {
        onnx_ocr::auto_detect_onnx().unwrap_or_default()
    };
    let initial_tts_path = if !settings.tts_model_path.is_empty() {
        settings.tts_model_path.clone()
    } else {
        tts::auto_detect_best_tts().unwrap_or_default()
    };
    let initial_voice = if settings.tts_voice.is_empty() {
        "maya".to_string()
    } else {
        settings.tts_voice.clone()
    };
    let initial_lang = if settings.tts_lang.is_empty() {
        "ja".to_string()
    } else {
        settings.tts_lang.clone()
    };

    ui.set_ai_models_dir(initial_models_dir.clone().into());
    ui.set_ai_llama_dir(initial_llama_dir.clone().into());
    ui.set_ai_model_path(settings.ai_model_path.clone().into());
    ui.set_ai_runner_path(settings.ai_runner_path.clone().into());
    ui.set_ai_mmproj_path(settings.ai_mmproj_path.clone().into());
    ui.set_ai_onnx_path(initial_onnx_path.clone().into());
    ui.set_tts_model_path(initial_tts_path.clone().into());
    ui.set_tts_voice(initial_voice.into());
    ui.set_tts_lang(initial_lang.into());
    ui.set_tts_speed(settings.tts_speed);
    ui.set_ai_auto_warm(settings.ai_auto_warm);
    ui.set_ai_fast_vulkan(settings.ai_fast_vulkan);

    let mut startup_status_parts: Vec<String> = Vec::new();
    if !initial_onnx_path.is_empty() {
        match OnnxRecognizer::load(std::path::Path::new(&initial_onnx_path)) {
            Ok(rec) => {
                let classes = rec.class_count();
                ui.set_ai_onnx_path(rec.model_path().display().to_string().into());
                ui.set_ai_onnx_ready(true);
                ui.set_write_ocr_badge(format!("OCR: ONNX ({classes} chars)").into());
                startup_status_parts.push(format!("ONNX OCR ready ({classes} chars, CPU)."));
                *onnx_rec.borrow_mut() = Some(rec);
            }
            Err(e) => {
                startup_status_parts.push(format!("ONNX OCR: {e}"));
            }
        }
    }
    if !initial_tts_path.is_empty() {
        match tts::validate_tts_path(std::path::Path::new(&initial_tts_path)) {
            Ok((resolved, label)) => {
                ui.set_tts_model_path(resolved.display().to_string().into());
                ui.set_tts_ready(true);
                sync_tts_engine_ui(&ui, Some(&resolved));
                let _ = tts_tx.send(TtsCmd::Load(Some(resolved)));
                startup_status_parts.push(format!("{label} ready."));
            }
            Err(e) => {
                sync_tts_engine_ui(&ui, None);
                startup_status_parts.push(format!("Voice TTS: {e}"));
            }
        }
    } else {
        sync_tts_engine_ui(&ui, None);
    }
    if !settings.ai_model_path.is_empty() {
        let (ready, vision_ready, status) =
            match ai::validate_gguf(std::path::Path::new(&settings.ai_model_path)) {
                Ok(bytes) => {
                    let vision_ok = !settings.ai_mmproj_path.is_empty()
                        && ai::validate_gguf(std::path::Path::new(&settings.ai_mmproj_path))
                            .is_ok();
                    let mode_tag = if vision_ok { "Vision + Text" } else { "Text" };
                    (
                        true,
                        vision_ok,
                        format!(
                            "{mode_tag} model ready ({:.2} GB).",
                            bytes as f64 / 1_073_741_824.0
                        ),
                    )
                }
                Err(e) => (false, false, e),
            };
        ui.set_ai_ready(ready);
        ui.set_ai_vision_ready(vision_ready);
        startup_status_parts.push(status);
    }
    if !startup_status_parts.is_empty() {
        ui.set_ai_status(startup_status_parts.join("  ·  ").into());
    }
    ui.set_app_version(env!("CARGO_PKG_VERSION").into());

    {
        let (r, g, b) = ink_color(ui.get_ink_style());
        canvas.borrow_mut().set_ink(r, g, b);
    }
    ui.set_canvas_image(to_image(&canvas.borrow()));

    // Save the current UI state to disk.
    let save: Rc<dyn Fn()> = {
        let ui_w = ui.as_weak();
        let path = settings_path.clone();
        Rc::new(move || {
            let Some(ui) = ui_w.upgrade() else { return };
            let theme = ui.global::<Theme>();
            let c = theme.get_accent_base();
            let accent = to_hex(c.red(), c.green(), c.blue());
            theme.set_accent_hex(accent.clone().into());
            let s = Settings {
                theme: ThemeMode::from_index(theme.get_mode()),
                accent,
                font_scale: theme.get_font_scale(),
                high_contrast: theme.get_high_contrast(),
                show_guide: ui.get_show_guide(),
                show_reading: ui.get_show_reading(),
                show_romaji: ui.get_show_romaji(),
                brush_size: ui.get_brush_size(),
                stabilizer: ui.get_stabilizer(),
                models_dir: ui.get_ai_models_dir().to_string(),
                llama_dir: ui.get_ai_llama_dir().to_string(),
                ai_model_path: ui.get_ai_model_path().to_string(),
                ai_runner_path: ui.get_ai_runner_path().to_string(),
                ai_mmproj_path: ui.get_ai_mmproj_path().to_string(),
                ai_onnx_path: ui.get_ai_onnx_path().to_string(),
                tts_model_path: ui.get_tts_model_path().to_string(),
                tts_voice: ui.get_tts_voice().to_string(),
                tts_lang: ui.get_tts_lang().to_string(),
                tts_speed: ui.get_tts_speed(),
                ai_auto_warm: ui.get_ai_auto_warm(),
                ai_fast_vulkan: ui.get_ai_fast_vulkan(),
            }
            .sanitized();
            if let Some(p) = &path {
                if let Err(e) = s.save(p) {
                    eprintln!("could not save settings: {e}");
                }
            }
        })
    };
    {
        let save = save.clone();
        ui.on_save_settings(move || save());
    }
    {
        let (ui_w, save) = (ui.as_weak(), save.clone());
        ui.on_accent_hex_entered(move |text| {
            if let Some((r, g, b)) = parse_hex(&text) {
                ui_w.unwrap()
                    .global::<Theme>()
                    .set_accent_base(Color::from_rgb_u8(r, g, b));
                save();
            }
        });
    }

    // Lessons & Kanji
    ui.set_lessons(lessons_model());
    ui.set_kanji_items(kanji_model());

    // Grammar & Local AI
    {
        let ui_w = ui.as_weak();
        ui.on_grammar_check(move |sentence| {
            let ui = ui_w.unwrap();
            let report = grammar::check(&sentence);
            let issues: Vec<GrammarIssueItem> = report
                .issues
                .into_iter()
                .map(|i| GrammarIssueItem {
                    is_error: i.severity == Severity::Error,
                    title: i.title.into(),
                    explanation: i.explanation.into(),
                    suggestion: i.suggestion.into(),
                })
                .collect();
            ui.set_grammar_checked(true);
            ui.set_grammar_register(report.register.into());
            ui.set_grammar_kana_preview(report.kana_preview.into());
            ui.set_grammar_issues(ModelRc::new(VecModel::from(issues)));
        });
    }
    let apply_ai_config: Rc<dyn Fn(String, String, String, String, String)> = {
        let (ui_w, save, onnx_rec, tts_tx) = (
            ui.as_weak(),
            save.clone(),
            onnx_rec.clone(),
            tts_tx.clone(),
        );
        Rc::new(
            move |model: String, runner: String, mmproj: String, onnx: String, tts_p: String| {
                let Some(ui) = ui_w.upgrade() else { return };
                let m = model.trim().to_string();
                let r = runner.trim().to_string();
                let v = mmproj.trim().to_string();
                let o = onnx.trim().to_string();
                let t = tts_p.trim().to_string();
                let llm_changed = m != ui.get_ai_model_path().as_str()
                    || r != ui.get_ai_runner_path().as_str()
                    || v != ui.get_ai_mmproj_path().as_str();
                if llm_changed {
                    ai::shutdown_server();
                }
                ui.set_ai_model_path(m.clone().into());
                ui.set_ai_runner_path(r.into());
                ui.set_ai_mmproj_path(v.clone().into());
                ui.set_ai_onnx_path(o.clone().into());
                ui.set_tts_model_path(t.clone().into());
                refresh_ai_runtime(&ui);

                let mut parts: Vec<String> = Vec::new();
                let (ready, vision_ready) = if m.is_empty() {
                    (false, false)
                } else {
                    match ai::validate_gguf(std::path::Path::new(&m)) {
                        Ok(bytes) => {
                            let gb = bytes as f64 / 1_073_741_824.0;
                            if v.is_empty() {
                                parts.push(format!("GGUF ready ({gb:.2} GB)."));
                                (true, false)
                            } else {
                                match ai::validate_gguf(std::path::Path::new(&v)) {
                                    Ok(_) => {
                                        parts.push(format!(
                                            "Vision + Text GGUF ready ({gb:.2} GB)."
                                        ));
                                        (true, true)
                                    }
                                    Err(ve) => {
                                        parts.push(format!(
                                            "GGUF ready ({gb:.2} GB), mmproj: {ve}"
                                        ));
                                        (true, false)
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            parts.push(format!("GGUF: {e}"));
                            (false, false)
                        }
                    }
                };

                let onnx_ready = if o.is_empty() {
                    *onnx_rec.borrow_mut() = None;
                    ui.set_write_ocr_badge("OCR: Built-in".into());
                    false
                } else {
                    match OnnxRecognizer::load(std::path::Path::new(&o)) {
                        Ok(rec) => {
                            let classes = rec.class_count();
                            ui.set_ai_onnx_path(rec.model_path().display().to_string().into());
                            ui.set_write_ocr_badge(format!("OCR: ONNX ({classes} chars)").into());
                            parts.push(format!("ONNX OCR ready ({classes} chars)."));
                            *onnx_rec.borrow_mut() = Some(rec);
                            true
                        }
                        Err(e) => {
                            *onnx_rec.borrow_mut() = None;
                            ui.set_write_ocr_badge("OCR: Built-in".into());
                            parts.push(format!("ONNX: {e}"));
                            false
                        }
                    }
                };

                let tts_ready = if t.is_empty() {
                    sync_tts_engine_ui(&ui, None);
                    let _ = tts_tx.send(TtsCmd::Load(None));
                    false
                } else {
                    match tts::validate_tts_path(std::path::Path::new(&t)) {
                        Ok((resolved, label)) => {
                            ui.set_tts_model_path(resolved.display().to_string().into());
                            sync_tts_engine_ui(&ui, Some(&resolved));
                            let _ = tts_tx.send(TtsCmd::Load(Some(resolved)));
                            parts.push(format!("{label} ready."));
                            true
                        }
                        Err(e) => {
                            let _ = tts_tx.send(TtsCmd::Load(None));
                            parts.push(format!("Voice TTS: {e}"));
                            false
                        }
                    }
                };

                if parts.is_empty() {
                    parts.push("Saved (no models configured).".into());
                }
                ui.set_ai_ready(ready);
                ui.set_ai_vision_ready(vision_ready);
                ui.set_ai_onnx_ready(onnx_ready);
                ui.set_tts_ready(tts_ready);
                ui.set_ai_status(parts.join("  ·  ").into());
                save();
            },
        )
    };
    let run_folder_scan: Rc<dyn Fn(String, String, bool)> = {
        let (ui_w, save) = (ui.as_weak(), save.clone());
        Rc::new(move |models_dir: String, llama_dir: String, persist: bool| {
            let Some(ui) = ui_w.upgrade() else { return };
            let mdir = models_dir.trim().to_string();
            let ldir = llama_dir.trim().to_string();
            ui.set_ai_models_dir(mdir.clone().into());
            ui.set_ai_llama_dir(ldir.clone().into());
            let scanned = ai::scan_local_models(
                std::path::Path::new(&mdir),
                std::path::Path::new(&ldir),
            );
            let summary = format!(
                "Found {} LLM · {} OCR · {} TTS · {} runner{}",
                scanned.llms.len(),
                scanned.ocr_models.len(),
                scanned.tts_models.len(),
                scanned.runners.len(),
                if scanned.mmprojs.is_empty() {
                    String::new()
                } else {
                    format!(" · {} mmproj", scanned.mmprojs.len())
                }
            );
            ui.set_ai_scanned_llms(model_items_model(&scanned.llms));
            ui.set_ai_scanned_mmprojs(model_items_model(&scanned.mmprojs));
            ui.set_ai_scanned_ocr(model_items_model(&scanned.ocr_models));
            ui.set_ai_scanned_tts(model_items_model(&scanned.tts_models));
            ui.set_ai_scanned_runners(model_items_model(&scanned.runners));
            ui.set_ai_scan_summary(summary.into());
            if persist {
                save();
            }
        })
    };
    run_folder_scan(initial_models_dir, initial_llama_dir, false);
    {
        let scan = run_folder_scan.clone();
        ui.on_ai_scan_folders(move |mdir, ldir| {
            scan(mdir.to_string(), ldir.to_string(), true);
        });
    }
    {
        let (ui_w, scan) = (ui.as_weak(), run_folder_scan.clone());
        ui.on_ai_browse_models_dir(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Select Local Models Folder (e.g. C:\\Models)")
                .pick_folder()
            {
                let ui = ui_w.unwrap();
                scan(
                    path.display().to_string(),
                    ui.get_ai_llama_dir().to_string(),
                    true,
                );
            }
        });
    }
    {
        let (ui_w, scan) = (ui.as_weak(), run_folder_scan.clone());
        ui.on_ai_browse_llama_dir(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Select llama.cpp Folder (e.g. C:\\Tools\\llama-cpp)")
                .pick_folder()
            {
                let ui = ui_w.unwrap();
                scan(
                    ui.get_ai_models_dir().to_string(),
                    path.display().to_string(),
                    true,
                );
            }
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_select_model(move |path| {
            let ui = ui_w.unwrap();
            apply(
                path.to_string(),
                ui.get_ai_runner_path().to_string(),
                ui.get_ai_mmproj_path().to_string(),
                ui.get_ai_onnx_path().to_string(),
                ui.get_tts_model_path().to_string(),
            );
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_select_runner(move |path| {
            let ui = ui_w.unwrap();
            apply(
                ui.get_ai_model_path().to_string(),
                path.to_string(),
                ui.get_ai_mmproj_path().to_string(),
                ui.get_ai_onnx_path().to_string(),
                ui.get_tts_model_path().to_string(),
            );
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_select_mmproj(move |path| {
            let ui = ui_w.unwrap();
            apply(
                ui.get_ai_model_path().to_string(),
                ui.get_ai_runner_path().to_string(),
                path.to_string(),
                ui.get_ai_onnx_path().to_string(),
                ui.get_tts_model_path().to_string(),
            );
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_select_ocr(move |path| {
            let ui = ui_w.unwrap();
            apply(
                ui.get_ai_model_path().to_string(),
                ui.get_ai_runner_path().to_string(),
                ui.get_ai_mmproj_path().to_string(),
                path.to_string(),
                ui.get_tts_model_path().to_string(),
            );
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_select_tts(move |path| {
            let ui = ui_w.unwrap();
            apply(
                ui.get_ai_model_path().to_string(),
                ui.get_ai_runner_path().to_string(),
                ui.get_ai_mmproj_path().to_string(),
                ui.get_ai_onnx_path().to_string(),
                path.to_string(),
            );
        });
    }

    {
        let apply = apply_ai_config.clone();
        ui.on_ai_save_config(move |model, runner, mmproj, onnx, tts_p| {
            apply(
                model.to_string(),
                runner.to_string(),
                mmproj.to_string(),
                onnx.to_string(),
                tts_p.to_string(),
            );
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_browse_model(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Select GGUF Model")
                .add_filter("GGUF Models", &["gguf"])
                .pick_file()
            {
                let ui = ui_w.unwrap();
                apply(
                    path.display().to_string(),
                    ui.get_ai_runner_path().to_string(),
                    ui.get_ai_mmproj_path().to_string(),
                    ui.get_ai_onnx_path().to_string(),
                    ui.get_tts_model_path().to_string(),
                );
            }
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_browse_runner(move || {
            #[allow(unused_mut)]
            let mut dialog =
                rfd::FileDialog::new().set_title("Select llama-server or llama-cli executable");
            #[cfg(windows)]
            {
                dialog = dialog.add_filter("Executable", &["exe"]);
            }
            if let Some(path) = dialog.pick_file() {
                let ui = ui_w.unwrap();
                apply(
                    ui.get_ai_model_path().to_string(),
                    path.display().to_string(),
                    ui.get_ai_mmproj_path().to_string(),
                    ui.get_ai_onnx_path().to_string(),
                    ui.get_tts_model_path().to_string(),
                );
            }
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_browse_mmproj(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Select Vision Projector (mmproj*.gguf)")
                .add_filter("GGUF Models", &["gguf"])
                .pick_file()
            {
                let ui = ui_w.unwrap();
                apply(
                    ui.get_ai_model_path().to_string(),
                    ui.get_ai_runner_path().to_string(),
                    path.display().to_string(),
                    ui.get_ai_onnx_path().to_string(),
                    ui.get_tts_model_path().to_string(),
                );
            }
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_browse_onnx(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Select Japanese Handwriting ONNX Model (model.fp16.onnx)")
                .add_filter("ONNX Models", &["onnx"])
                .pick_file()
            {
                let ui = ui_w.unwrap();
                apply(
                    ui.get_ai_model_path().to_string(),
                    ui.get_ai_runner_path().to_string(),
                    ui.get_ai_mmproj_path().to_string(),
                    path.display().to_string(),
                    ui.get_tts_model_path().to_string(),
                );
            }
        });
    }
    {
        let (ui_w, apply) = (ui.as_weak(), apply_ai_config.clone());
        ui.on_ai_browse_tts(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Select Libra-TTS Folder (e.g. C:\\Models\\libra-tts)")
                .pick_folder()
            {
                let ui = ui_w.unwrap();
                apply(
                    ui.get_ai_model_path().to_string(),
                    ui.get_ai_runner_path().to_string(),
                    ui.get_ai_mmproj_path().to_string(),
                    ui.get_ai_onnx_path().to_string(),
                    path.display().to_string(),
                );
            }
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel, save) = (
            ui.as_weak(),
            tts_tx.clone(),
            tts_cancel.clone(),
            save.clone(),
        );
        ui.on_tts_select_voice(move |voice| {
            let ui = ui_w.unwrap();
            ui.set_tts_voice(voice.clone());
            save();
            let lang = ui.get_tts_lang().to_string();
            let speed = ui.get_tts_speed();
            tts_cancel.store(true, Ordering::Relaxed);
            let _ = tts_tx.send(TtsCmd::Speak {
                text: libra_tts::sample_greeting(&lang).to_string(),
                voice: voice.to_string(),
                lang,
                speed,
            });
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel, save) = (
            ui.as_weak(),
            tts_tx.clone(),
            tts_cancel.clone(),
            save.clone(),
        );
        ui.on_tts_select_lang(move |lang| {
            let ui = ui_w.unwrap();
            ui.set_tts_lang(lang.clone());
            save();
            let voice = ui.get_tts_voice().to_string();
            let speed = ui.get_tts_speed();
            tts_cancel.store(true, Ordering::Relaxed);
            let _ = tts_tx.send(TtsCmd::Speak {
                text: libra_tts::sample_greeting(&lang).to_string(),
                voice,
                lang: lang.to_string(),
                speed,
            });
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel, save) = (
            ui.as_weak(),
            tts_tx.clone(),
            tts_cancel.clone(),
            save.clone(),
        );
        ui.on_tts_select_speed(move |speed| {
            let ui = ui_w.unwrap();
            ui.set_tts_speed(speed);
            save();
            let voice = ui.get_tts_voice().to_string();
            let lang = ui.get_tts_lang().to_string();
            tts_cancel.store(true, Ordering::Relaxed);
            let _ = tts_tx.send(TtsCmd::Speak {
                text: libra_tts::sample_greeting(&lang).to_string(),
                voice,
                lang,
                speed,
            });
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel, prewarm_stop) = (
            ui.as_weak(),
            tts_tx.clone(),
            tts_cancel.clone(),
            tts_prewarm_stop.clone(),
        );
        ui.on_tts_prewarm_kana(move || {
            let ui = ui_w.unwrap();
            if ui.get_tts_prewarming() {
                prewarm_stop.store(true, Ordering::Relaxed);
                tts_cancel.store(true, Ordering::Relaxed);
            } else {
                prewarm_stop.store(false, Ordering::Relaxed);
                let _ = tts_tx.send(TtsCmd::PrewarmKana {
                    voice: ui.get_tts_voice().to_string(),
                    lang: "ja".to_string(),
                });
            }
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel, prewarm_stop) = (
            ui.as_weak(),
            tts_tx.clone(),
            tts_cancel.clone(),
            tts_prewarm_stop.clone(),
        );
        ui.on_tts_clear_cache(move || {
            prewarm_stop.store(true, Ordering::Relaxed);
            tts_cancel.store(true, Ordering::Relaxed);
            let _ = tts_tx.send(TtsCmd::ClearCache);
            ui_w.unwrap()
                .set_tts_prewarm_status("Cleared disk audio cache.".into());
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel) = (ui.as_weak(), tts_tx.clone(), tts_cancel.clone());
        ui.on_tts_test_voice(move || {
            let ui = ui_w.unwrap();
            let voice = ui.get_tts_voice().to_string();
            let lang = ui.get_tts_lang().to_string();
            let speed = ui.get_tts_speed();
            tts_cancel.store(true, Ordering::Relaxed);
            let _ = tts_tx.send(TtsCmd::Speak {
                text: libra_tts::sample_greeting(&lang).to_string(),
                voice,
                lang,
                speed,
            });
        });
    }
    {
        let (ui_w, tts_tx, tts_cancel) = (ui.as_weak(), tts_tx.clone(), tts_cancel.clone());
        ui.on_speak_text(move |text| {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return;
            }
            let ui = ui_w.unwrap();
            let voice = ui.get_tts_voice().to_string();
            let lang = ui.get_tts_lang().to_string();
            let speed = ui.get_tts_speed();
            tts_cancel.store(true, Ordering::Relaxed);
            let _ = tts_tx.send(TtsCmd::Speak {
                text: trimmed.to_string(),
                voice,
                lang,
                speed,
            });
        });
    }
    {
        let (ui_w, apply, scan) = (
            ui.as_weak(),
            apply_ai_config.clone(),
            run_folder_scan.clone(),
        );
        ui.on_ai_auto_detect(move || {
            let ui = ui_w.unwrap();
            let mdir = ui.get_ai_models_dir().to_string();
            let ldir = ui.get_ai_llama_dir().to_string();
            scan(mdir.clone(), ldir.clone(), false);
            let scanned = ai::scan_local_models(
                std::path::Path::new(mdir.trim()),
                std::path::Path::new(ldir.trim()),
            );
            let (fallback_model, fallback_runner, fallback_mmproj) = ai::auto_detect_paths();
            let detected_model = scanned
                .llms
                .first()
                .map(|m| m.path.clone())
                .or(fallback_model);
            let detected_runner = scanned
                .runners
                .first()
                .map(|m| m.path.clone())
                .or(fallback_runner);
            let detected_mmproj = scanned
                .mmprojs
                .first()
                .map(|m| m.path.clone())
                .or(fallback_mmproj);
            let detected_onnx = scanned
                .ocr_models
                .first()
                .map(|m| m.path.clone())
                .or_else(onnx_ocr::auto_detect_onnx);
            let detected_tts = scanned
                .tts_models
                .first()
                .map(|m| m.path.clone())
                .or_else(tts::auto_detect_best_tts);
            let cur_model = ui.get_ai_model_path().to_string();
            let cur_runner = ui.get_ai_runner_path().to_string();
            let cur_mmproj = ui.get_ai_mmproj_path().to_string();
            let cur_onnx = ui.get_ai_onnx_path().to_string();
            let cur_tts = ui.get_tts_model_path().to_string();
            let new_model = detected_model.clone().unwrap_or(cur_model);
            let new_runner = detected_runner.clone().unwrap_or(cur_runner);
            let new_mmproj = detected_mmproj.clone().unwrap_or(cur_mmproj);
            let new_onnx = detected_onnx.clone().unwrap_or(cur_onnx);
            let new_tts = detected_tts.clone().unwrap_or(cur_tts);
            if detected_model.is_none()
                && detected_runner.is_none()
                && detected_mmproj.is_none()
                && detected_onnx.is_none()
                && detected_tts.is_none()
            {
                ui.set_ai_status(
                    format!("Nothing found in {mdir} or {ldir}. Use Browse... or see PC_SETUP.md.")
                        .into(),
                );
            } else {
                apply(new_model, new_runner, new_mmproj, new_onnx, new_tts);
            }
        });
    }
    let active_ai_cancel: Rc<RefCell<Arc<AtomicBool>>> =
        Rc::new(RefCell::new(Arc::new(AtomicBool::new(false))));
    let ai_req_seq = Arc::new(AtomicU64::new(0));
    let ai_history: Arc<Mutex<Vec<ai::ChatTurn>>> = Arc::new(Mutex::new(Vec::new()));
    let ai_last_req: Rc<RefCell<Option<(AiTask, String)>>> = Rc::new(RefCell::new(None));

    {
        let (ui_w, history, last_req) = (ui.as_weak(), ai_history.clone(), ai_last_req.clone());
        ui.on_ai_clear_reply(move || {
            let ui = ui_w.unwrap();
            if let Ok(mut h) = history.lock() {
                h.clear();
            }
            *last_req.borrow_mut() = None;
            ui.set_ai_reply("".into());
            ui.set_ai_reply_cached(false);
            ui.set_ai_chat_turns(0);
        });
    }
    {
        let (ui_w, active_cancel) = (ui.as_weak(), active_ai_cancel.clone());
        ui.on_ai_stop(move || {
            active_cancel.borrow().store(true, Ordering::Relaxed);
            if let Some(ui) = ui_w.upgrade() {
                ui.set_ai_status("Stopping generation...".into());
            }
        });
    }
    {
        let (ui_w, save) = (ui.as_weak(), save.clone());
        ui.on_ai_options_changed(move || {
            let ui = ui_w.unwrap();
            save();
            if ai::server_status().running {
                ai::shutdown_server();
                ui.set_ai_status(
                    "Saved AI options (VRAM server will apply on next prompt).".into(),
                );
                refresh_ai_runtime(&ui);
            }
        });
    }
    refresh_ai_runtime(&ui);

    // Optional startup auto-warm into GPU VRAM.
    if settings.ai_auto_warm && ui.get_ai_ready() {
        let model = ui.get_ai_model_path().to_string();
        let runner = ui.get_ai_runner_path().to_string();
        let mmproj = ui.get_ai_mmproj_path().to_string();
        let fast_vk = ui.get_ai_fast_vulkan();
        if ai::resolve_server_runner(&runner).is_some() {
            let ui_done = ui.as_weak();
            std::thread::spawn(move || {
                let res = ai::warm_up_server(&model, &runner, &mmproj, fast_vk);
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_done.upgrade() {
                        if let Ok(st) = res {
                            ui.set_ai_status(
                                format!("Auto-warmed {} in GPU VRAM.", st.model_name).into(),
                            );
                        }
                        refresh_ai_runtime(&ui);
                    }
                });
            });
        }
    }

    {
        let ui_w = ui.as_weak();
        ui.on_ai_warm_server(move || {
            let ui = ui_w.unwrap();
            let model = ui.get_ai_model_path().to_string();
            let runner = ui.get_ai_runner_path().to_string();
            let mmproj = ui.get_ai_mmproj_path().to_string();
            let fast_vk = ui.get_ai_fast_vulkan();
            ui.set_ai_busy(true);
            ui.set_ai_status("Loading model into GPU VRAM...".into());
            let ui_done = ui.as_weak();
            std::thread::spawn(move || {
                let res = ai::warm_up_server(&model, &runner, &mmproj, fast_vk);
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_done.upgrade() {
                        ui.set_ai_busy(false);
                        match res {
                            Ok(st) => {
                                ui.set_ai_status(
                                    format!(
                                        "Loaded {} into GPU VRAM (127.0.0.1:{}). Prompts will now stream fast.",
                                        st.model_name, st.port
                                    )
                                    .into(),
                                );
                            }
                            Err(e) => ui.set_ai_status(e.into()),
                        }
                        refresh_ai_runtime(&ui);
                    }
                });
            });
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_ai_stop_server(move || {
            let ui = ui_w.unwrap();
            ai::shutdown_server();
            ui.set_ai_status("Unloaded local AI model from GPU VRAM.".into());
            refresh_ai_runtime(&ui);
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_ai_clear_cache(move || {
            let ui = ui_w.unwrap();
            match ai::clear_cache() {
                Ok(()) => ui.set_ai_status("Cleared local AI reply cache.".into()),
                Err(e) => ui.set_ai_status(e.into()),
            }
            refresh_ai_runtime(&ui);
        });
    }

    let run_ai_ask: Rc<dyn Fn(AiTask, String, bool)> = {
        let (ui_w, active_cancel, req_seq, history, last_req) = (
            ui.as_weak(),
            active_ai_cancel.clone(),
            ai_req_seq.clone(),
            ai_history.clone(),
            ai_last_req.clone(),
        );
        Rc::new(move |task: AiTask, sentence: String, bypass_cache: bool| {
            let Some(ui) = ui_w.upgrade() else { return };
            let trimmed = sentence.trim().to_string();
            if trimmed.is_empty() {
                ui.set_ai_reply("Enter a Japanese sentence or question first.".into());
                return;
            }
            active_cancel.borrow().store(true, Ordering::Relaxed);
            let my_cancel = Arc::new(AtomicBool::new(false));
            *active_cancel.borrow_mut() = my_cancel.clone();
            let my_id = req_seq.fetch_add(1, Ordering::Relaxed) + 1;

            let hist_snapshot = {
                let mut h = history.lock().unwrap_or_else(|e| e.into_inner());
                let is_followup = task == AiTask::AskFree && !h.is_empty() && !bypass_cache;
                if !is_followup {
                    h.clear();
                    ui.set_ai_chat_turns(0);
                }
                h.clone()
            };
            *last_req.borrow_mut() = Some((task, trimmed.clone()));

            let model = ui.get_ai_model_path().to_string();
            let runner = ui.get_ai_runner_path().to_string();
            let mmproj = ui.get_ai_mmproj_path().to_string();
            let fast_vk = ui.get_ai_fast_vulkan();

            ui.set_ai_busy(true);
            ui.set_ai_reply_cached(false);
            let initial_msg = if bypass_cache {
                "Regenerating fresh reply...".to_string()
            } else {
                "Checking cache / local model...".to_string()
            };
            ui.set_ai_reply(
                if hist_snapshot.is_empty() {
                    initial_msg
                } else {
                    format_chat_transcript(&hist_snapshot, Some(&trimmed), &initial_msg)
                }
                .into(),
            );

            let ui_reply = ui.as_weak();
            let seq_chk = req_seq.clone();
            let hist_update = history.clone();
            let hist_for_thread = hist_snapshot.clone();
            let user_for_thread = trimmed.clone();
            std::thread::spawn(move || {
                let ui_stream = ui_reply.clone();
                let seq_stream = seq_chk.clone();
                let hist_stream = hist_for_thread.clone();
                let user_stream = user_for_thread.clone();
                let mut on_update = |partial: &str| {
                    if seq_stream.load(Ordering::Relaxed) != my_id {
                        return;
                    }
                    let formatted = if hist_stream.is_empty() {
                        partial.to_string()
                    } else {
                        format_chat_transcript(&hist_stream, Some(&user_stream), partial)
                    };
                    let w = ui_stream.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = w.upgrade() {
                            ui.set_ai_reply(formatted.into());
                        }
                    });
                };
                let res = ai::run_local_ai_request(
                    &ai::AiRequest {
                        model_path: &model,
                        runner_path: &runner,
                        mmproj_path: &mmproj,
                        task,
                        sentence: &user_for_thread,
                        image_path: None,
                        history: &hist_for_thread,
                        bypass_cache,
                        fast_vulkan: fast_vk,
                        cancel: Some(&my_cancel),
                    },
                    &mut on_update,
                );
                let _ = slint::invoke_from_event_loop(move || {
                    if seq_chk.load(Ordering::Relaxed) != my_id {
                        return;
                    }
                    if let Some(ui) = ui_reply.upgrade() {
                        ui.set_ai_busy(false);
                        match res {
                            Ok(ans) => {
                                if ans.cancelled {
                                    let shown = if ans.text.is_empty() {
                                        "Stopped.".to_string()
                                    } else {
                                        format!("{} [Stopped]", ans.text)
                                    };
                                    let formatted = if hist_for_thread.is_empty() {
                                        shown
                                    } else {
                                        format_chat_transcript(
                                            &hist_for_thread,
                                            Some(&user_for_thread),
                                            &shown,
                                        )
                                    };
                                    ui.set_ai_reply_cached(false);
                                    ui.set_ai_reply(formatted.into());
                                } else {
                                    let (turns, display) = {
                                        let mut h = hist_update
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner());
                                        h.push(ai::ChatTurn {
                                            user: user_for_thread.clone(),
                                            assistant: ans.text.clone(),
                                        });
                                        while h.len() > 6 {
                                            h.remove(0);
                                        }
                                        let turns = h.len() as i32;
                                        let display = if turns > 1 {
                                            format_chat_transcript(&h, None, "")
                                        } else {
                                            ans.text.clone()
                                        };
                                        (turns, display)
                                    };
                                    ui.set_ai_chat_turns(turns);
                                    ui.set_ai_reply_cached(ans.from_cache);
                                    ui.set_ai_reply(display.into());
                                    if task == AiTask::AskFree {
                                        ui.set_ai_prompt("".into());
                                    }
                                }
                            }
                            Err(e) => {
                                ui.set_ai_reply_cached(false);
                                ui.set_ai_reply(e.into());
                            }
                        }
                        refresh_ai_runtime(&ui);
                    }
                });
            });
        })
    };
    {
        let run = run_ai_ask.clone();
        ui.on_ai_ask(move |task_idx, sentence| {
            let task = match task_idx {
                1 => AiTask::FixMistakes,
                2 => AiTask::MakePolite,
                3 => AiTask::AskFree,
                4 => AiTask::ExplainWord,
                _ => AiTask::Explain,
            };
            run(task, sentence.to_string(), false);
        });
    }
    {
        let (run, last_req) = (run_ai_ask.clone(), ai_last_req.clone());
        ui.on_ai_regenerate(move || {
            let prev = last_req.borrow().clone();
            if let Some((task, prompt)) = prev {
                run(task, prompt, true);
            }
        });
    }

    // Kana chart
    ui.set_kana_rows(kana_rows(Script::Hiragana));
    {
        let ui_w = ui.as_weak();
        ui.on_kana_script_changed(move |i| {
            ui_w.unwrap().set_kana_rows(kana_rows(script_from(i)));
        });
    }

    // Dictionary, Common words & Everyday sentences
    let dictionary = Rc::new(
        Dictionary::open_or_starter(Dictionary::default_path().as_deref())
            .expect("could not open dictionary"),
    );
    let source_note = if dictionary.is_starter() {
        format!(
            "Built-in starter pack ({} words, {} sentences). Drop a full dictionary.db in the data folder later.",
            dictionary.word_count().unwrap_or(0),
            dictionary.sentence_count().unwrap_or(0)
        )
    } else {
        format!(
            "Offline database ({} words, {} sentences).",
            dictionary.word_count().unwrap_or(0),
            dictionary.sentence_count().unwrap_or(0)
        )
    };
    ui.set_dict_source_note(source_note.into());
    ui.set_word_topics(topics_model(dictionary.word_topics().unwrap_or_default()));
    ui.set_word_items(words_model(dictionary.common_words(None, 200).unwrap_or_default()));
    ui.set_sentence_topics(topics_model(dictionary.sentence_topics().unwrap_or_default()));
    ui.set_sentence_items(sentences_model(dictionary.sentences(None, 200).unwrap_or_default()));
    ui.set_dict_results(words_model(dictionary.common_words(None, 50).unwrap_or_default()));

    {
        let (ui_w, dictionary) = (ui.as_weak(), dictionary.clone());
        ui.on_words_topic_selected(move |topic| {
            let filter = if topic == "All" { None } else { Some(topic.as_str()) };
            let list = dictionary.common_words(filter, 200).unwrap_or_default();
            ui_w.unwrap().set_word_items(words_model(list));
        });
    }
    {
        let (ui_w, dictionary) = (ui.as_weak(), dictionary.clone());
        ui.on_sentences_topic_selected(move |topic| {
            let filter = if topic == "All" { None } else { Some(topic.as_str()) };
            let list = dictionary.sentences(filter, 200).unwrap_or_default();
            ui_w.unwrap().set_sentence_items(sentences_model(list));
        });
    }
    let dict_timer = Rc::new(Timer::default());
    let dict_pending = Rc::new(RefCell::new(String::new()));
    {
        let (ui_w, dictionary, dict_timer, dict_pending) = (
            ui.as_weak(),
            dictionary.clone(),
            dict_timer.clone(),
            dict_pending.clone(),
        );
        ui.on_dict_search(move |query| {
            *dict_pending.borrow_mut() = query.to_string();
            let (ui_w, dictionary, dict_pending) =
                (ui_w.clone(), dictionary.clone(), dict_pending.clone());
            dict_timer.start(TimerMode::SingleShot, Duration::from_millis(100), move || {
                let Some(ui) = ui_w.upgrade() else { return };
                let q = dict_pending.borrow().clone();
                let list = dictionary.search_words(&q, 80).unwrap_or_default();
                ui.set_dict_results(words_model(list));
            });
        });
    }

    // Practice & Progress
    let progress = Rc::new(RefCell::new(
        Progress::default_path()
            .and_then(|p| Progress::open(&p).ok())
            .or_else(|| Progress::open_in_memory().ok())
            .expect("could not open the progress database"),
    ));
    let backup_path = Progress::default_backup_path();
    ui.set_backup_path(
        backup_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(unavailable)".to_string())
            .into(),
    );
    update_summary(&ui, &progress.borrow());
    ui.set_quiz_groups_sel(ui.get_hira_unlocked() as f32);

    {
        let (ui_w, progress) = (ui.as_weak(), progress.clone());
        ui.on_refresh_summary(move || {
            update_summary(&ui_w.unwrap(), &progress.borrow());
        });
    }
    {
        let (ui_w, progress, path) = (ui.as_weak(), progress.clone(), backup_path.clone());
        ui.on_export_backup(move || {
            let ui = ui_w.unwrap();
            let msg = match &path {
                Some(p) => match progress.borrow().export_to_file(p) {
                    Ok(()) => "Backup saved.".to_string(),
                    Err(e) => format!("Export failed: {e}"),
                },
                None => "Could not determine backup directory.".to_string(),
            };
            ui.set_backup_status(msg.into());
        });
    }
    {
        let (ui_w, progress, path) = (ui.as_weak(), progress.clone(), backup_path.clone());
        ui.on_import_backup(move || {
            let ui = ui_w.unwrap();
            let msg = match &path {
                Some(p) => match progress.borrow_mut().import_from_file(p) {
                    Ok(()) => {
                        update_summary(&ui, &progress.borrow());
                        ui.set_quiz_groups_sel(ui.get_hira_unlocked() as f32);
                        "Progress restored from backup.".to_string()
                    }
                    Err(e) => format!("Import failed: {e}"),
                },
                None => "Could not determine backup directory.".to_string(),
            };
            ui.set_backup_status(msg.into());
        });
    }

    let session: Rc<RefCell<Option<Session>>> = Rc::new(RefCell::new(None));
    {
        let (ui_w, session) = (ui.as_weak(), session.clone());
        ui.on_quiz_start(move |script, groups, count, typed| {
            let ui = ui_w.unwrap();
            let s = Session::new(
                script_from(script),
                groups.max(1) as usize,
                count.max(1) as usize,
                typed,
                seed(),
            );
            ui.set_quiz_typed_text("".into());
            ui.set_quiz_result_note("".into());
            show_question(&ui, &s);
            *session.borrow_mut() = Some(s);
            ui.set_quiz_state(1);
        });
    }
    {
        let (ui_w, session, progress) = (ui.as_weak(), session.clone(), progress.clone());
        ui.on_quiz_start_review(move |typed| {
            let ui = ui_w.unwrap();
            let due = progress.borrow().due_items(now_secs()).unwrap_or_default();
            if let Some(s) = Session::from_due_ids(&due, typed, 25, seed()) {
                ui.set_quiz_typed_text("".into());
                ui.set_quiz_result_note("".into());
                show_question(&ui, &s);
                *session.borrow_mut() = Some(s);
                ui.set_quiz_state(1);
            } else {
                update_summary(&ui, &progress.borrow());
                ui.set_quiz_state(0);
            }
        });
    }
    {
        let (ui_w, session, progress) = (ui.as_weak(), session.clone(), progress.clone());
        ui.on_quiz_choose(move |i| {
            let ui = ui_w.unwrap();
            if let Some(s) = session.borrow_mut().as_mut() {
                if let Some(ok) = s.submit_choice(i.max(0) as usize) {
                    show_answer(&ui, s, &progress.borrow(), ok, i);
                }
            }
        });
    }
    {
        let (ui_w, session, progress) = (ui.as_weak(), session.clone(), progress.clone());
        ui.on_quiz_submit_text(move |text| {
            let ui = ui_w.unwrap();
            if let Some(s) = session.borrow_mut().as_mut() {
                if text.trim().is_empty() {
                    return;
                }
                if let Some(ok) = s.submit_text(&text) {
                    show_answer(&ui, s, &progress.borrow(), ok, -1);
                }
            }
        });
    }
    {
        let (ui_w, session, progress) = (ui.as_weak(), session.clone(), progress.clone());
        ui.on_quiz_next(move || {
            let ui = ui_w.unwrap();
            if let Some(s) = session.borrow_mut().as_mut() {
                if s.advance() {
                    show_question(&ui, s);
                } else {
                    let note = match s.kind() {
                        SessionKind::Practice { script, groups } => {
                            let p = progress.borrow();
                            match p.try_unlock_next(script, groups, s.score(), s.total()) {
                                Ok(Some(new_row)) => {
                                    let row_name = kana::groups()
                                        .get(new_row - 1)
                                        .map(|g| g.name)
                                        .unwrap_or("");
                                    ui.set_quiz_groups_sel(new_row as f32);
                                    format!("Unlocked row {new_row}: {row_name}!")
                                }
                                _ => String::new(),
                            }
                        }
                        SessionKind::Review => "Review schedule updated.".to_string(),
                    };
                    update_summary(&ui, &progress.borrow());
                    ui.set_quiz_result(format!("{} / {}", s.score(), s.total()).into());
                    ui.set_quiz_result_note(note.into());
                    ui.set_quiz_state(2);
                }
            }
        });
    }
    {
        let (ui_w, session, progress) = (ui.as_weak(), session.clone(), progress.clone());
        ui.on_quiz_quit(move || {
            let ui = ui_w.unwrap();
            *session.borrow_mut() = None;
            update_summary(&ui, &progress.borrow());
            ui.set_quiz_state(0);
        });
    }

    let write_items = Rc::new(write_list());
    let write_idx = Rc::new(RefCell::new(0usize));
    let write_script = Rc::new(RefCell::new(Script::Hiragana));
    let write_mode = Rc::new(Cell::new(0i32));
    let write_words = Rc::new(dictionary.common_words(None, 200).unwrap_or_default());
    let write_word_idx = Rc::new(Cell::new(0usize));
    let write_sentences = Rc::new(dictionary.sentences(None, 100).unwrap_or_default());
    let write_sentence_idx = Rc::new(Cell::new(0usize));
    let sheet_filter = Rc::new(Cell::new(2i32));
    let sheet_specs: Rc<RefCell<Vec<SheetCellSpec>>> = Rc::new(RefCell::new(Vec::new()));
    let sheet_row_count = Rc::new(Cell::new(20usize));

    let checker = Rc::new(
        HandwritingChecker::from_font_bytes(FONT_BYTES).expect("valid bundled Japanese font"),
    );
    show_write_target(&ui, &write_items, 0, Script::Hiragana);

    // Initialize Word/Sentence target and All-Kana Sheet grid
    if let Some(w) = write_words.first() {
        let jp = w.display_jp();
        ui.set_write_word_target(jp.into());
        ui.set_write_word_reading(w.reading.clone().into());
        ui.set_write_word_meaning(w.meaning.clone().into());
        ui.set_write_word_slots(word_slots_model(jp));
    } else {
        ui.set_write_word_slots(word_slots_model("こんにちは"));
    }
    {
        let (specs, rows_model, rc) = build_sheet(2, None);
        *sheet_specs.borrow_mut() = specs;
        sheet_row_count.set(rc);
        ui.set_write_sheet_rows(rows_model);
        ui.set_write_sheet_row_count(rc as i32);
    }

    let configure_canvas_for_mode: Rc<dyn Fn(i32)> = {
        let (ui_w, canvas, write_mode, sheet_row_count) = (
            ui.as_weak(),
            canvas.clone(),
            write_mode.clone(),
            sheet_row_count.clone(),
        );
        Rc::new(move |mode: i32| {
            let Some(ui) = ui_w.upgrade() else { return };
            write_mode.set(mode);
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            let mut c = canvas.borrow_mut();
            match mode {
                1 => c.resize(WORD_CANVAS_W, WORD_CANVAS_H),
                2 => c.resize(
                    SHEET_COLS as u32 * SHEET_CELL_PX,
                    (sheet_row_count.get() as u32 * SHEET_CELL_PX).max(SHEET_CELL_PX),
                ),
                _ => c.resize(CANVAS_SIZE, CANVAS_SIZE),
            }
            ui.set_canvas_image(to_image(&c));
        })
    };

    {
        let cfg = configure_canvas_for_mode.clone();
        ui.on_write_mode_changed(move |mode| {
            cfg(mode);
        });
    }
    {
        let (ui_w, cfg) = (ui.as_weak(), configure_canvas_for_mode.clone());
        ui.on_open_write_text(move |text| {
            let ui = ui_w.unwrap();
            let t = text.trim().to_string();
            ui.set_write_word_target(t.clone().into());
            ui.set_write_word_reading("".into());
            ui.set_write_word_meaning("Practice writing this item, then click Check or AI Check.".into());
            ui.set_write_word_slots(word_slots_model(&t));
            ui.set_write_mode(1);
            cfg(1);
            ui.set_page(9);
        });
    }
    {
        let (ui_w, canvas, write_words, write_word_idx) = (
            ui.as_weak(),
            canvas.clone(),
            write_words.clone(),
            write_word_idx.clone(),
        );
        ui.on_write_word_prev(move || {
            if write_words.is_empty() {
                return;
            }
            let cur = write_word_idx.get();
            let next = if cur == 0 { write_words.len() - 1 } else { cur - 1 };
            write_word_idx.set(next);
            let w = &write_words[next];
            let jp = w.display_jp();
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            ui.set_write_word_target(jp.into());
            ui.set_write_word_reading(w.reading.clone().into());
            ui.set_write_word_meaning(w.meaning.clone().into());
            ui.set_write_word_slots(word_slots_model(jp));
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas, write_words, write_word_idx) = (
            ui.as_weak(),
            canvas.clone(),
            write_words.clone(),
            write_word_idx.clone(),
        );
        ui.on_write_word_next(move || {
            if write_words.is_empty() {
                return;
            }
            let next = (write_word_idx.get() + 1) % write_words.len();
            write_word_idx.set(next);
            let w = &write_words[next];
            let jp = w.display_jp();
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            ui.set_write_word_target(jp.into());
            ui.set_write_word_reading(w.reading.clone().into());
            ui.set_write_word_meaning(w.meaning.clone().into());
            ui.set_write_word_slots(word_slots_model(jp));
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas, write_sentences, write_sentence_idx) = (
            ui.as_weak(),
            canvas.clone(),
            write_sentences.clone(),
            write_sentence_idx.clone(),
        );
        ui.on_write_sentence_next(move || {
            if write_sentences.is_empty() {
                return;
            }
            let idx = write_sentence_idx.get() % write_sentences.len();
            write_sentence_idx.set((idx + 1) % write_sentences.len());
            let s = &write_sentences[idx];
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            ui.set_write_word_target(s.japanese.clone().into());
            ui.set_write_word_reading(s.reading.clone().into());
            ui.set_write_word_meaning(s.english.clone().into());
            ui.set_write_word_slots(word_slots_model(&s.japanese));
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_write_word_freehand(move || {
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            ui.set_write_word_target("".into());
            ui.set_write_word_reading("".into());
            ui.set_write_word_meaning(
                "Freehand mode: write any Japanese word or sentence, then press Check or AI Check."
                    .into(),
            );
            ui.set_write_word_slots(word_slots_model(""));
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_write_word_edited(move |text| {
            let ui = ui_w.unwrap();
            ui.set_write_word_slots(word_slots_model(&text));
            if text.trim().is_empty() {
                ui.set_write_word_reading("".into());
                ui.set_write_word_meaning("Freehand mode.".into());
            } else {
                ui.set_write_word_reading("".into());
                ui.set_write_word_meaning("Custom target — write across the boxes, then press Check or AI Check.".into());
            }
        });
    }
    {
        let (ui_w, canvas, sheet_filter, sheet_specs, sheet_row_count) = (
            ui.as_weak(),
            canvas.clone(),
            sheet_filter.clone(),
            sheet_specs.clone(),
            sheet_row_count.clone(),
        );
        ui.on_write_sheet_filter_changed(move |filter| {
            sheet_filter.set(filter);
            let (specs, rows_model, rc) = build_sheet(filter, None);
            *sheet_specs.borrow_mut() = specs;
            sheet_row_count.set(rc);
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            ui.set_write_sheet_rows(rows_model);
            ui.set_write_sheet_row_count(rc as i32);
            let mut c = canvas.borrow_mut();
            c.resize(
                SHEET_COLS as u32 * SHEET_CELL_PX,
                (rc as u32 * SHEET_CELL_PX).max(SHEET_CELL_PX),
            );
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_write_clear_ai(move || {
            ui_w.unwrap().set_write_ai_reply("".into());
        });
    }

    let last_upload = Rc::new(Cell::new(Instant::now()));
    let canvas_dirty = Rc::new(Cell::new(false));
    let canvas_flush_timer = Rc::new(Timer::default());

    {
        let (ui_w, canvas, started, last_upload, canvas_dirty, write_mode) = (
            ui.as_weak(),
            canvas.clone(),
            started.clone(),
            last_upload.clone(),
            canvas_dirty.clone(),
            write_mode.clone(),
        );
        ui.on_pen_down(move |x, y| {
            let ui = ui_w.unwrap();
            if write_mode.get() == 0 {
                clear_check_feedback(&ui);
            }
            let now = Instant::now();
            *started.borrow_mut() = now;
            last_upload.set(now);
            canvas_dirty.set(false);
            let mut c = canvas.borrow_mut();
            let cw = c.width() as f32;
            let ch = c.height() as f32;
            let mode = write_mode.get();
            let brush = brush_for_mode(ui.get_brush_size(), mode);
            c.begin_with_max_rope(
                x * cw,
                y * ch,
                0,
                brush,
                ui.get_stabilizer(),
                rope_for_mode(mode),
            );
            upload_active_overlay(&ui, &c);
        });
    }
    {
        let (ui_w, canvas, started, last_upload, canvas_dirty, flush_timer) = (
            ui.as_weak(),
            canvas.clone(),
            started.clone(),
            last_upload.clone(),
            canvas_dirty.clone(),
            canvas_flush_timer.clone(),
        );
        ui.on_pen_move(move |x, y| {
            let t = started.borrow().elapsed().as_millis() as u32;
            let mut c = canvas.borrow_mut();
            let cw = c.width() as f32;
            let ch = c.height() as f32;
            if !c.extend(x * cw, y * ch, t) {
                return;
            }
            let now = Instant::now();
            if now.duration_since(last_upload.get()) >= Duration::from_millis(4) {
                last_upload.set(now);
                canvas_dirty.set(false);
                upload_active_overlay(&ui_w.unwrap(), &c);
            } else if !canvas_dirty.get() {
                canvas_dirty.set(true);
                let (ui_w, canvas, last_upload, canvas_dirty) = (
                    ui_w.clone(),
                    canvas.clone(),
                    last_upload.clone(),
                    canvas_dirty.clone(),
                );
                flush_timer.start(TimerMode::SingleShot, Duration::from_millis(4), move || {
                    if !canvas_dirty.replace(false) {
                        return;
                    }
                    if let Some(ui) = ui_w.upgrade() {
                        last_upload.set(Instant::now());
                        upload_active_overlay(&ui, &canvas.borrow());
                    }
                });
            }
        });
    }
    {
        let (ui_w, canvas, canvas_dirty) = (ui.as_weak(), canvas.clone(), canvas_dirty.clone());
        ui.on_pen_up(move || {
            canvas_dirty.set(false);
            let ui = ui_w.unwrap();
            let mut c = canvas.borrow_mut();
            c.end();
            clear_active_overlay(&ui);
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_undo(move || {
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            let mut c = canvas.borrow_mut();
            c.undo();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas, write_mode, sheet_filter, sheet_specs) = (
            ui.as_weak(),
            canvas.clone(),
            write_mode.clone(),
            sheet_filter.clone(),
            sheet_specs.clone(),
        );
        ui.on_clear(move || {
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            clear_active_overlay(&ui);
            ui.set_write_ai_reply("".into());
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
            if write_mode.get() == 2 {
                let (specs, rows_model, _) = build_sheet(sheet_filter.get(), None);
                *sheet_specs.borrow_mut() = specs;
                ui.set_write_sheet_rows(rows_model);
            }
        });
    }

    // Shared offline check helper (uses ONNX OCR when loaded, Chamfer fallback otherwise,
    // and returns rich top-3 ONNX diagnostics for the Qwen Local AI review).
    let run_offline_write_check: Rc<dyn Fn() -> (bool, String)> = {
        let (
            ui_w,
            canvas,
            checker,
            onnx_rec,
            write_mode,
            write_items,
            write_idx,
            write_script,
            sheet_filter,
            sheet_specs,
            sheet_row_count,
        ) = (
            ui.as_weak(),
            canvas.clone(),
            checker.clone(),
            onnx_rec.clone(),
            write_mode.clone(),
            write_items.clone(),
            write_idx.clone(),
            write_script.clone(),
            sheet_filter.clone(),
            sheet_specs.clone(),
            sheet_row_count.clone(),
        );
        Rc::new(move || {
            let Some(ui) = ui_w.upgrade() else {
                return (false, String::new());
            };
            let c = canvas.borrow();
            let mut rec_guard = onnx_rec.borrow_mut();
            match write_mode.get() {
                0 => {
                    let (_, target) = write_items[*write_idx.borrow()];
                    let script = *write_script.borrow();
                    let glyph = target.glyph(script);
                    // ONNX handles all single-character kana & kanji; 2-char combos fall back to Chamfer.
                    let (res, extra_ocr) = if glyph.chars().count() == 1 {
                        if let Some(rec) = rec_guard.as_mut() {
                            match rec.check_single(glyph, target.romaji, c.strokes()) {
                                Ok((r, Some(pred))) => {
                                    (r, format!("ONNX top-3 candidates: [{}]", pred.format_top3()))
                                }
                                Ok((r, None)) => (r, String::new()),
                                Err(_) => (checker.check(script, &target, c.strokes()), String::new()),
                            }
                        } else {
                            (checker.check(script, &target, c.strokes()), String::new())
                        }
                    } else {
                        (checker.check(script, &target, c.strokes()), String::new())
                    };
                    let code = match res.verdict {
                        Verdict::Pass => 1,
                        Verdict::Close => 2,
                        Verdict::Wrong | Verdict::Empty => 3,
                    };
                    ui.set_write_check_verdict(code);
                    ui.set_write_check_message(res.message.clone().into());
                    let score_txt = if res.verdict == Verdict::Empty {
                        String::new()
                    } else {
                        format!("{}%", res.score)
                    };
                    ui.set_write_check_score(score_txt.into());
                    let ctx = format!(
                        "Mode: Single Character\nTarget: {glyph} ({})\nReadability score: {}%\nNote: {}\n{extra_ocr}",
                        target.romaji,
                        res.score,
                        res.message
                    );
                    (!c.strokes().is_empty(), ctx)
                }
                1 => {
                    let target = ui.get_write_word_target().to_string();
                    let meaning = ui.get_write_word_meaning().to_string();
                    let (res, ocr_detail) = if let Some(rec) = rec_guard.as_mut() {
                        match rec.check_word(&target, c.strokes(), c.width() as f32) {
                            Ok(pair) => pair,
                            Err(_) => (
                                checker.check_word(&target, c.strokes(), c.width() as f32),
                                String::new(),
                            ),
                        }
                    } else {
                        (
                            checker.check_word(&target, c.strokes(), c.width() as f32),
                            String::new(),
                        )
                    };
                    let code = match res.verdict {
                        Verdict::Pass => 1,
                        Verdict::Close => 2,
                        Verdict::Wrong | Verdict::Empty => 3,
                    };
                    ui.set_write_check_verdict(code);
                    ui.set_write_check_message(res.summary.clone().into());
                    ui.set_write_check_score(if res.drawn_count == 0 {
                        "".into()
                    } else {
                        format!("{}%", res.avg_score).into()
                    });
                    let ctx = format!(
                        "Mode: Word/Sentence Writing\nTarget text: {}\nKnown meaning hint: {}\nRecognized text: {}\nSummary: {}\nPer-character OCR details:\n{}",
                        if target.trim().is_empty() { "(freehand)" } else { target.trim() },
                        meaning,
                        res.recognized_text,
                        res.summary,
                        ocr_detail
                    );
                    (!c.strokes().is_empty(), ctx)
                }
                _ => {
                    let specs = sheet_specs.borrow().clone();
                    let rows = sheet_row_count.get();
                    let (res, ai_weak_notes) = if let Some(rec) = rec_guard.as_mut() {
                        match rec.check_sheet(
                            &specs,
                            SHEET_COLS,
                            rows,
                            c.width() as f32,
                            c.height() as f32,
                            c.strokes(),
                        ) {
                            Ok(pair) => pair,
                            Err(_) => (
                                checker.check_sheet(
                                    &specs,
                                    SHEET_COLS,
                                    rows,
                                    c.width() as f32,
                                    c.height() as f32,
                                    c.strokes(),
                                ),
                                String::new(),
                            ),
                        }
                    } else {
                        (
                            checker.check_sheet(
                                &specs,
                                SHEET_COLS,
                                rows,
                                c.width() as f32,
                                c.height() as f32,
                                c.strokes(),
                            ),
                            String::new(),
                        )
                    };
                    let (_, rows_model, _) = build_sheet(sheet_filter.get(), Some(&res.cells));
                    ui.set_write_sheet_rows(rows_model);
                    let code = if res.drawn_count == 0 {
                        3
                    } else if res.wrong_count == 0 && res.close_count == 0 {
                        1
                    } else {
                        2
                    };
                    ui.set_write_check_verdict(code);
                    ui.set_write_check_message(res.summary.clone().into());
                    ui.set_write_check_score(format!("{}%", res.avg_score).into());
                    let detail: Vec<String> = res
                        .cells
                        .iter()
                        .filter(|g| g.verdict != Verdict::Empty)
                        .map(|g| format!("{} {}%", g.glyph, g.score))
                        .collect();
                    let ctx = format!(
                        "Mode: All-Kana Practice Sheet\nSummary: {}\nAll drawn characters & scores: {}\nWeak character ONNX top-3 details:\n{}",
                        res.summary,
                        detail.join(", "),
                        ai_weak_notes
                    );
                    (!c.strokes().is_empty(), ctx)
                }
            }
        })
    };

    {
        let check = run_offline_write_check.clone();
        ui.on_write_check(move || {
            let _ = check();
        });
    }
    {
        let (ui_w, canvas, check, active_cancel, req_seq) = (
            ui.as_weak(),
            canvas.clone(),
            run_offline_write_check.clone(),
            active_ai_cancel.clone(),
            ai_req_seq.clone(),
        );
        ui.on_write_ai_check(move || {
            let ui = ui_w.unwrap();
            let (has_ink, context) = check();
            if !has_ink && ui.get_write_word_target().trim().is_empty() {
                ui.set_write_ai_reply("Draw on the canvas first, then click AI Check.".into());
                return;
            }
            active_cancel.borrow().store(true, Ordering::Relaxed);
            let my_cancel = Arc::new(AtomicBool::new(false));
            *active_cancel.borrow_mut() = my_cancel.clone();
            let my_id = req_seq.fetch_add(1, Ordering::Relaxed) + 1;

            let model = ui.get_ai_model_path().to_string();
            let runner = ui.get_ai_runner_path().to_string();
            let mmproj = ui.get_ai_mmproj_path().to_string();
            let fast_vk = ui.get_ai_fast_vulkan();

            // Export white-paper PNG when Vision mmproj is configured.
            let png_path: Option<PathBuf> = if !mmproj.trim().is_empty() && has_ink {
                match canvas.borrow().encode_png_on_white() {
                    Ok(bytes) => {
                        let p = std::env::temp_dir().join(format!(
                            "learnkana-write-{}.png",
                            std::process::id()
                        ));
                        std::fs::write(&p, bytes).ok().map(|()| p)
                    }
                    Err(_) => None,
                }
            } else {
                None
            };

            ui.set_write_ai_busy(true);
            ui.set_write_ai_reply(if png_path.is_some() {
                "Sending canvas image to local Vision AI...".into()
            } else {
                "Asking local AI to review meaning & handwriting...".into()
            });

            let ui_reply = ui.as_weak();
            let seq_chk = req_seq.clone();
            std::thread::spawn(move || {
                let ui_stream = ui_reply.clone();
                let seq_stream = seq_chk.clone();
                let mut on_update = |partial: &str| {
                    if seq_stream.load(Ordering::Relaxed) != my_id {
                        return;
                    }
                    let text = partial.to_string();
                    let w = ui_stream.clone();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(ui) = w.upgrade() {
                            ui.set_write_ai_reply(text.into());
                        }
                    });
                };
                let res = ai::run_local_ai_request(
                    &ai::AiRequest {
                        model_path: &model,
                        runner_path: &runner,
                        mmproj_path: &mmproj,
                        task: AiTask::ReviewWriting,
                        sentence: &context,
                        image_path: png_path.as_deref(),
                        history: &[],
                        bypass_cache: false,
                        fast_vulkan: fast_vk,
                        cancel: Some(&my_cancel),
                    },
                    &mut on_update,
                );
                if let Some(p) = &png_path {
                    let _ = std::fs::remove_file(p);
                }
                let text = match res {
                    Ok(ans) if ans.cancelled => {
                        if ans.text.is_empty() {
                            "Stopped.".to_string()
                        } else {
                            format!("{} [Stopped]", ans.text)
                        }
                    }
                    Ok(ans) => ans.text,
                    Err(e) => e,
                };
                let _ = slint::invoke_from_event_loop(move || {
                    if seq_chk.load(Ordering::Relaxed) != my_id {
                        return;
                    }
                    if let Some(ui) = ui_reply.upgrade() {
                        ui.set_write_ai_busy(false);
                        ui.set_write_ai_reply(text.into());
                        refresh_ai_runtime(&ui);
                    }
                });
            });
        });
    }
    {
        let (ui_w, canvas, write_items, write_idx, write_script) = (
            ui.as_weak(),
            canvas.clone(),
            write_items.clone(),
            write_idx.clone(),
            write_script.clone(),
        );
        ui.on_write_prev(move || {
            let ui = ui_w.unwrap();
            let mut idx = write_idx.borrow_mut();
            *idx = if *idx == 0 { write_items.len() - 1 } else { *idx - 1 };
            clear_active_overlay(&ui);
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
            show_write_target(&ui, &write_items, *idx, *write_script.borrow());
        });
    }
    {
        let (ui_w, canvas, write_items, write_idx, write_script) = (
            ui.as_weak(),
            canvas.clone(),
            write_items.clone(),
            write_idx.clone(),
            write_script.clone(),
        );
        ui.on_write_next(move || {
            let ui = ui_w.unwrap();
            let mut idx = write_idx.borrow_mut();
            *idx = (*idx + 1) % write_items.len();
            clear_active_overlay(&ui);
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
            show_write_target(&ui, &write_items, *idx, *write_script.borrow());
        });
    }
    {
        let (ui_w, canvas, write_items, write_idx, write_script) = (
            ui.as_weak(),
            canvas.clone(),
            write_items.clone(),
            write_idx.clone(),
            write_script.clone(),
        );
        ui.on_write_script_changed(move |i| {
            let ui = ui_w.unwrap();
            let script = script_from(i);
            *write_script.borrow_mut() = script;
            clear_active_overlay(&ui);
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
            show_write_target(&ui, &write_items, *write_idx.borrow(), script);
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_ink_changed(move |style| {
            let (r, g, b) = ink_color(style);
            let mut c = canvas.borrow_mut();
            c.set_ink(r, g, b);
            ui_w.unwrap().set_canvas_image(to_image(&c));
        });
    }

    let res = ui.run();
    tts_prewarm_stop.store(true, Ordering::Relaxed);
    tts_cancel.store(true, Ordering::Relaxed);
    ai::shutdown_server();
    res
}
