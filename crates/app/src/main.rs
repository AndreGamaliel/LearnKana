slint::include_modules!();

use learnkana_core::canvas::Canvas;
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};
use std::{cell::RefCell, rc::Rc, time::Instant};

/// Fixed canvas resolution (square). The UI scales it to the available space.
const CANVAS_SIZE: u32 = 800;

fn to_image(canvas: &Canvas) -> Image {
    let mut buf = SharedPixelBuffer::<Rgba8Pixel>::new(canvas.size(), canvas.size());
    buf.make_mut_bytes().copy_from_slice(canvas.rgba());
    Image::from_rgba8_premultiplied(buf)
}

fn main() -> Result<(), slint::PlatformError> {
    let ui = MainWindow::new()?;
    let canvas = Rc::new(RefCell::new(Canvas::new(CANVAS_SIZE)));
    let started = Rc::new(RefCell::new(Instant::now()));
    ui.set_canvas_image(to_image(&canvas.borrow()));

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
        ui.on_theme_changed(move |dark| {
            let mut c = canvas.borrow_mut();
            if dark {
                c.set_ink(232, 230, 225);
            } else {
                c.set_ink(38, 50, 56);
            }
            ui_w.unwrap().set_canvas_image(to_image(&c));
        });
    }

    ui.run()
}
