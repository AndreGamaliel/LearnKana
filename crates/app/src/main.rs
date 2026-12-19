slint::include_modules!();

use learnkana_core::{
    ai::{self, AiTask},
    canvas::Canvas,
    checker::{HandwritingChecker, Verdict},
    dictionary::{Dictionary, SentenceEntry, WordEntry},
    grammar::{self, Severity},
    kana::{self, Kana, Script},
    kanji, lessons,
    progress::Progress,
    session::{Session, SessionKind},
    settings::{parse_hex, to_hex, Settings, ThemeMode},
};
use slint::{
    Color, ComponentHandle, Image, ModelRc, Rgba8Pixel, SharedPixelBuffer, SharedString, VecModel,
};
use std::{
    cell::RefCell,
    path::PathBuf,
    rc::Rc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// Fixed canvas resolution (square). The UI scales it to the available space.
const CANVAS_SIZE: u32 = 800;

/// Bundled Japanese font used by the handwriting checker.
const FONT_BYTES: &[u8] = include_bytes!("../ui/fonts/MPLUSRounded1c-Regular.ttf");

fn to_image(canvas: &Canvas) -> Image {
    let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(canvas.size(), canvas.size());
    buf.make_mut_bytes().copy_from_slice(canvas.rgba());
    Image::from_rgba8_premultiplied(buf)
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
    ui.set_ai_model_path(settings.ai_model_path.clone().into());
    ui.set_ai_runner_path(settings.ai_runner_path.clone().into());
    if !settings.ai_model_path.is_empty() {
        let status = match ai::validate_gguf(std::path::Path::new(&settings.ai_model_path)) {
            Ok(bytes) => format!("Model ready ({:.2} GB).", bytes as f64 / 1_073_741_824.0),
            Err(e) => e,
        };
        ui.set_ai_status(status.into());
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
                ai_model_path: ui.get_ai_model_path().to_string(),
                ai_runner_path: ui.get_ai_runner_path().to_string(),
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
    {
        let (ui_w, save) = (ui.as_weak(), save.clone());
        ui.on_ai_save_config(move |model, runner| {
            let ui = ui_w.unwrap();
            let m = model.trim().to_string();
            let r = runner.trim().to_string();
            ui.set_ai_model_path(m.clone().into());
            ui.set_ai_runner_path(r.into());
            let status = if m.is_empty() {
                "Cleared model path.".to_string()
            } else {
                match ai::validate_gguf(std::path::Path::new(&m)) {
                    Ok(bytes) => {
                        format!("Saved! Valid GGUF model ({:.2} GB).", bytes as f64 / 1_073_741_824.0)
                    }
                    Err(e) => format!("Saved path, but: {e}"),
                }
            };
            ui.set_ai_status(status.into());
            save();
        });
    }
    {
        let ui_w = ui.as_weak();
        ui.on_ai_ask(move |task_idx, sentence| {
            let ui = ui_w.unwrap();
            let model = ui.get_ai_model_path().to_string();
            let runner = ui.get_ai_runner_path().to_string();
            let task = match task_idx {
                1 => AiTask::FixMistakes,
                2 => AiTask::MakePolite,
                _ => AiTask::Explain,
            };
            ui.set_ai_busy(true);
            ui.set_ai_reply("Running local model...".into());
            let ui_reply = ui.as_weak();
            let sentence = sentence.to_string();
            std::thread::spawn(move || {
                let res = ai::run_local_ai(&model, &runner, task, &sentence);
                let text = match res {
                    Ok(ans) => ans,
                    Err(e) => e,
                };
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(ui) = ui_reply.upgrade() {
                        ui.set_ai_busy(false);
                        ui.set_ai_reply(text.into());
                    }
                });
            });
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
    {
        let (ui_w, dictionary) = (ui.as_weak(), dictionary.clone());
        ui.on_dict_search(move |query| {
            let list = dictionary.search_words(&query, 80).unwrap_or_default();
            ui_w.unwrap().set_dict_results(words_model(list));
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

    let s = CANVAS_SIZE as f32;
    let write_items = Rc::new(write_list());
    let write_idx = Rc::new(RefCell::new(0usize));
    let write_script = Rc::new(RefCell::new(Script::Hiragana));
    let checker = Rc::new(
        HandwritingChecker::from_font_bytes(FONT_BYTES).expect("valid bundled Japanese font"),
    );
    show_write_target(&ui, &write_items, 0, Script::Hiragana);

    {
        let (ui_w, canvas, started) = (ui.as_weak(), canvas.clone(), started.clone());
        ui.on_pen_down(move |x, y| {
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            *started.borrow_mut() = Instant::now();
            let mut c = canvas.borrow_mut();
            c.begin(x * s, y * s, 0, ui.get_brush_size(), ui.get_stabilizer());
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas, started) = (ui.as_weak(), canvas.clone(), started.clone());
        ui.on_pen_move(move |x, y| {
            let t = started.borrow().elapsed().as_millis() as u32;
            let mut c = canvas.borrow_mut();
            c.extend(x * s, y * s, t);
            ui_w.unwrap().set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_pen_up(move || {
            let mut c = canvas.borrow_mut();
            c.end();
            ui_w.unwrap().set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_undo(move || {
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            let mut c = canvas.borrow_mut();
            c.undo();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_clear(move || {
            let ui = ui_w.unwrap();
            clear_check_feedback(&ui);
            let mut c = canvas.borrow_mut();
            c.clear();
            ui.set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas, checker, write_items, write_idx, write_script) = (
            ui.as_weak(),
            canvas.clone(),
            checker.clone(),
            write_items.clone(),
            write_idx.clone(),
            write_script.clone(),
        );
        ui.on_write_check(move || {
            let ui = ui_w.unwrap();
            let (_, target) = write_items[*write_idx.borrow()];
            let script = *write_script.borrow();
            let res = checker.check(script, &target, canvas.borrow().strokes());
            let code = match res.verdict {
                Verdict::Pass => 1,
                Verdict::Close => 2,
                Verdict::Wrong | Verdict::Empty => 3,
            };
            ui.set_write_check_verdict(code);
            ui.set_write_check_message(res.message.into());
            let score_txt = if res.verdict == Verdict::Empty {
                String::new()
            } else {
                format!("{}%", res.score)
            };
            ui.set_write_check_score(score_txt.into());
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

    ui.run()
}
