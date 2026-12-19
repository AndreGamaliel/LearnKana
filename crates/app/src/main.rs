slint::include_modules!();

use learnkana_core::{
    canvas::Canvas,
    settings::{parse_hex, to_hex, Settings, ThemeMode},
};
use slint::{Color, ComponentHandle, Image, Rgba8Pixel, SharedPixelBuffer};
use std::{cell::RefCell, path::PathBuf, rc::Rc, time::Instant};

/// Fixed canvas resolution (square). The UI scales it to the available space.
const CANVAS_SIZE: u32 = 800;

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
                brush_size: ui.get_brush_size(),
                stabilizer: ui.get_stabilizer(),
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

    let s = CANVAS_SIZE as f32;

    {
        let (ui_w, canvas, started) = (ui.as_weak(), canvas.clone(), started.clone());
        ui.on_pen_down(move |x, y| {
            let ui = ui_w.unwrap();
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
            let mut c = canvas.borrow_mut();
            c.undo();
            ui_w.unwrap().set_canvas_image(to_image(&c));
        });
    }
    {
        let (ui_w, canvas) = (ui.as_weak(), canvas.clone());
        ui.on_clear(move || {
            let mut c = canvas.borrow_mut();
            c.clear();
            ui_w.unwrap().set_canvas_image(to_image(&c));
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
