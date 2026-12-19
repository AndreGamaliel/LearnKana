//! Drawing canvas model and software rasterizer (tiny-skia).

use crate::stroke::{Point, Stroke, StrokeBuilder};
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke as SkStroke, Transform,
};

pub struct Canvas {
    size: u32,
    strokes: Vec<Stroke>,
    active: Option<StrokeBuilder>,
    pixmap: Pixmap,
    paper: Color,
    ink: Color,
}

impl Canvas {
    /// Square canvas of `size` x `size` pixels.
    pub fn new(size: u32) -> Self {
        let mut c = Self {
            size,
            strokes: Vec::new(),
            active: None,
            pixmap: Pixmap::new(size, size).expect("valid canvas size"),
            paper: Color::from_rgba8(255, 255, 255, 0),
            ink: Color::from_rgba8(38, 50, 56, 255),
        };
        c.render();
        c
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    /// Ink color (RGB). Paper stays transparent so the UI background shows through.
    pub fn set_ink(&mut self, r: u8, g: u8, b: u8) {
        self.ink = Color::from_rgba8(r, g, b, 255);
        self.render();
    }

    pub fn begin(&mut self, x: f32, y: f32, t_ms: u32, width: f32, stabilizer: f32) {
        self.active = Some(StrokeBuilder::new(Point::new(x, y, t_ms), width, stabilizer));
        self.render();
    }

    pub fn extend(&mut self, x: f32, y: f32, t_ms: u32) {
        if let Some(b) = self.active.as_mut() {
            b.add(Point::new(x, y, t_ms));
            self.render();
        }
    }

    pub fn end(&mut self) {
        if let Some(b) = self.active.take() {
            self.strokes.push(b.finish());
            self.render();
        }
    }

    pub fn undo(&mut self) {
        self.active = None;
        self.strokes.pop();
        self.render();
    }

    pub fn clear(&mut self) {
        self.active = None;
        self.strokes.clear();
        self.render();
    }

    pub fn strokes(&self) -> &[Stroke] {
        &self.strokes
    }

    /// Premultiplied RGBA8 pixels, row major.
    pub fn rgba(&self) -> &[u8] {
        self.pixmap.data()
    }

    fn render(&mut self) {
        self.pixmap.fill(self.paper);
        let mut paint = Paint::default();
        paint.set_color(self.ink);
        paint.anti_alias = true;

        for s in &self.strokes {
            draw_stroke(&mut self.pixmap, &paint, s);
        }
        if let Some(b) = &self.active {
            draw_stroke(&mut self.pixmap, &paint, b.stroke());
        }
    }
}

fn draw_stroke(pixmap: &mut Pixmap, paint: &Paint, s: &Stroke) {
    let pts = dedupe(&s.path);
    if pts.is_empty() {
        return;
    }
    if pts.len() == 1 {
        // A tap: draw a dot.
        let mut pb = PathBuilder::new();
        pb.push_circle(pts[0].0, pts[0].1, s.width / 2.0);
        if let Some(path) = pb.finish() {
            pixmap.fill_path(&path, paint, FillRule::Winding, Transform::identity(), None);
        }
        return;
    }

    let mut pb = PathBuilder::new();
    pb.move_to(pts[0].0, pts[0].1);
    // Catmull-Rom spline converted to cubic beziers.
    for i in 0..pts.len() - 1 {
        let p0 = if i == 0 { pts[0] } else { pts[i - 1] };
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p3 = if i + 2 < pts.len() { pts[i + 2] } else { pts[i + 1] };
        let c1 = (p1.0 + (p2.0 - p0.0) / 6.0, p1.1 + (p2.1 - p0.1) / 6.0);
        let c2 = (p2.0 - (p3.0 - p1.0) / 6.0, p2.1 - (p3.1 - p1.1) / 6.0);
        pb.cubic_to(c1.0, c1.1, c2.0, c2.1, p2.0, p2.1);
    }
    if let Some(path) = pb.finish() {
        let stroke = SkStroke {
            width: s.width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..SkStroke::default()
        };
        pixmap.stroke_path(&path, paint, &stroke, Transform::identity(), None);
    }
}

/// Drop points closer than ~0.75px to the previous one.
fn dedupe(path: &[Point]) -> Vec<(f32, f32)> {
    let mut out: Vec<(f32, f32)> = Vec::with_capacity(path.len());
    for p in path {
        match out.last() {
            Some(l) if (l.0 - p.x).hypot(l.1 - p.y) < 0.75 => {}
            _ => out.push((p.x, p.y)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_and_undoes() {
        let mut c = Canvas::new(64);
        c.begin(10.0, 10.0, 0, 6.0, 0.0);
        c.extend(50.0, 50.0, 10);
        c.end();
        assert_eq!(c.strokes().len(), 1);
        assert!(c.rgba().iter().any(|&b| b != 0));
        c.undo();
        assert!(c.rgba().iter().all(|&b| b == 0));
    }

    #[test]
    fn tap_makes_a_dot() {
        let mut c = Canvas::new(64);
        c.begin(32.0, 32.0, 0, 10.0, 0.5);
        c.end();
        assert!(c.rgba().iter().any(|&b| b != 0));
    }
}
