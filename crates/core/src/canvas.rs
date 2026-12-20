//! Drawing canvas model and software rasterizer (tiny-skia).

use crate::stroke::{Point, Stroke, StrokeBuilder};
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke as SkStroke, Transform,
};

pub struct Canvas {
    width: u32,
    height: u32,
    strokes: Vec<Stroke>,
    active: Option<StrokeBuilder>,
    /// Cached raster of all committed (`self.strokes`) strokes.
    committed: Pixmap,
    /// Dedicated transparent layer for ONLY the currently in-progress stroke.
    active_layer: Pixmap,
    /// Tight pixel bounding box `(x, y, w, h)` of the ink currently drawn on `active_layer`.
    active_rect: Option<(u32, u32, u32, u32)>,
    paper: Color,
    ink: Color,
}

impl Canvas {
    /// Square canvas of `size` x `size` pixels.
    pub fn new(size: u32) -> Self {
        Self::with_dims(size, size)
    }

    /// Rectangular canvas of `width` x `height` pixels.
    pub fn with_dims(width: u32, height: u32) -> Self {
        let mut c = Self {
            width,
            height,
            strokes: Vec::new(),
            active: None,
            committed: Pixmap::new(width, height).expect("valid canvas dimensions"),
            active_layer: Pixmap::new(width, height).expect("valid canvas dimensions"),
            active_rect: None,
            paper: Color::from_rgba8(255, 255, 255, 0),
            ink: Color::from_rgba8(38, 50, 56, 255),
        };
        c.rebuild_committed();
        c
    }

    pub fn size(&self) -> u32 {
        self.width
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Resize and clear the canvas (used when switching between Single / Word / Sheet modes).
    pub fn resize(&mut self, width: u32, height: u32) {
        self.active = None;
        self.active_rect = None;
        self.strokes.clear();
        if self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.committed = Pixmap::new(width, height).expect("valid canvas dimensions");
            self.active_layer = Pixmap::new(width, height).expect("valid canvas dimensions");
        } else {
            self.committed.fill(self.paper);
            self.active_layer.fill(self.paper);
        }
    }

    /// Export the current ink strokes as dark ink on solid white paper (PNG bytes) for Vision AI.
    pub fn encode_png_on_white(&self) -> Result<Vec<u8>, String> {
        let mut out = Pixmap::new(self.width, self.height)
            .ok_or_else(|| "invalid canvas dimensions".to_string())?;
        out.fill(Color::WHITE);
        let paint = make_paint(Color::from_rgba8(24, 30, 36, 255));
        for s in &self.strokes {
            draw_stroke(&mut out, &paint, s);
        }
        if let Some(b) = &self.active {
            draw_stroke(&mut out, &paint, b.stroke());
        }
        out.encode_png()
            .map_err(|e| format!("failed to encode canvas PNG: {e}"))
    }

    /// Ink color (RGB). Paper stays transparent so the UI background shows through.
    pub fn set_ink(&mut self, r: u8, g: u8, b: u8) {
        self.ink = Color::from_rgba8(r, g, b, 255);
        self.rebuild_committed();
    }

    pub fn begin(&mut self, x: f32, y: f32, t_ms: u32, width: f32, stabilizer: f32) {
        self.begin_with_max_rope(x, y, t_ms, width, stabilizer, crate::stroke::MAX_ROPE);
    }

    pub fn begin_with_max_rope(
        &mut self,
        x: f32,
        y: f32,
        t_ms: u32,
        width: f32,
        stabilizer: f32,
        max_rope: f32,
    ) {
        self.clear_active_layer_rect();
        let b = StrokeBuilder::with_max_rope(Point::new(x, y, t_ms), width, stabilizer, max_rope);
        let paint = make_paint(self.ink);
        draw_dot(&mut self.active_layer, &paint, x, y, width);
        self.expand_active_rect(x, y, width);
        self.active = Some(b);
    }

    /// Returns `true` if the visible active stroke changed (false when stabilized or sub-pixel).
    pub fn extend(&mut self, x: f32, y: f32, t_ms: u32) -> bool {
        let Some(b) = self.active.as_mut() else {
            return false;
        };
        if !b.add(Point::new(x, y, t_ms)) {
            return false;
        }
        let stroke = b.stroke();
        let paint = make_paint(self.ink);
        draw_latest_segment(&mut self.active_layer, &paint, stroke);
        let w = stroke.width;
        let last = *stroke.path.last().unwrap();
        let prev = stroke.path.get(stroke.path.len().saturating_sub(2)).copied().unwrap_or(last);
        self.expand_active_rect(prev.x, prev.y, w);
        self.expand_active_rect(last.x, last.y, w);
        true
    }

    pub fn end(&mut self) {
        self.clear_active_layer_rect();
        if let Some(b) = self.active.take() {
            let finished = b.finish();
            let paint = make_paint(self.ink);
            draw_stroke(&mut self.committed, &paint, &finished);
            self.strokes.push(finished);
        }
    }

    pub fn undo(&mut self) {
        self.clear_active_layer_rect();
        self.active = None;
        self.strokes.pop();
        self.rebuild_committed();
    }

    pub fn clear(&mut self) {
        self.clear_active_layer_rect();
        self.active = None;
        self.strokes.clear();
        self.committed.fill(self.paper);
    }

    pub fn strokes(&self) -> &[Stroke] {
        &self.strokes
    }

    /// Premultiplied RGBA8 pixels of the committed layer, row major.
    pub fn rgba(&self) -> &[u8] {
        self.committed.data()
    }

    /// Tightly cropped premultiplied RGBA8 pixels `(x, y, w, h, bytes)` for ONLY the in-progress stroke.
    /// Typically 10–100× smaller than the full canvas, eliminating full-texture uploads while dragging.
    pub fn active_crop_rgba(&self) -> Option<(u32, u32, u32, u32, Vec<u8>)> {
        let (rx, ry, rw, rh) = self.active_rect?;
        if rw == 0 || rh == 0 {
            return None;
        }
        let stride = self.width as usize * 4;
        let row_bytes = rw as usize * 4;
        let src = self.active_layer.data();
        let mut out = vec![0u8; row_bytes * rh as usize];
        for row in 0..rh as usize {
            let s_off = (ry as usize + row) * stride + rx as usize * 4;
            let d_off = row * row_bytes;
            out[d_off..d_off + row_bytes].copy_from_slice(&src[s_off..s_off + row_bytes]);
        }
        Some((rx, ry, rw, rh, out))
    }

    fn clear_active_layer_rect(&mut self) {
        if let Some((rx, ry, rw, rh)) = self.active_rect.take() {
            let stride = self.width as usize * 4;
            let row_bytes = rw as usize * 4;
            let data = self.active_layer.data_mut();
            for row in 0..rh as usize {
                let off = (ry as usize + row) * stride + rx as usize * 4;
                data[off..off + row_bytes].fill(0);
            }
        }
    }

    fn expand_active_rect(&mut self, x: f32, y: f32, width: f32) {
        // Extra margin covers Catmull-Rom overshoot + round cap + anti-aliasing.
        let pad = (width * 0.75 + 6.0).ceil();
        let x0 = (x - pad).floor().max(0.0).min(self.width as f32) as u32;
        let y0 = (y - pad).floor().max(0.0).min(self.height as f32) as u32;
        let x1 = (x + pad).ceil().max(0.0).min(self.width as f32) as u32;
        let y1 = (y + pad).ceil().max(0.0).min(self.height as f32) as u32;
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        self.active_rect = Some(match self.active_rect {
            Some((ax, ay, aw, ah)) => {
                let nx0 = ax.min(x0);
                let ny0 = ay.min(y0);
                let nx1 = (ax + aw).max(x1);
                let ny1 = (ay + ah).max(y1);
                (nx0, ny0, nx1 - nx0, ny1 - ny0)
            }
            None => (x0, y0, x1 - x0, y1 - y0),
        });
    }

    fn rebuild_committed(&mut self) {
        self.committed.fill(self.paper);
        let paint = make_paint(self.ink);
        for s in &self.strokes {
            draw_stroke(&mut self.committed, &paint, s);
        }
        if self.active.is_some() {
            self.clear_active_layer_rect();
            let active = self.active.as_ref().unwrap();
            let stroke = active.stroke();
            draw_stroke(&mut self.active_layer, &paint, stroke);
            let w = stroke.width;
            let pts: Vec<(f32, f32)> = stroke.path.iter().map(|p| (p.x, p.y)).collect();
            for (x, y) in pts {
                self.expand_active_rect(x, y, w);
            }
        }
    }
}

fn make_paint(color: Color) -> Paint<'static> {
    let mut paint = Paint::default();
    paint.set_color(color);
    paint.anti_alias = true;
    paint
}

fn draw_dot(pixmap: &mut Pixmap, paint: &Paint, x: f32, y: f32, width: f32) {
    let mut pb = PathBuilder::new();
    pb.push_circle(x, y, width / 2.0);
    if let Some(path) = pb.finish() {
        pixmap.fill_path(&path, paint, FillRule::Winding, Transform::identity(), None);
    }
}

fn draw_latest_segment(pixmap: &mut Pixmap, paint: &Paint, s: &Stroke) {
    let n = s.path.len();
    if n < 2 {
        return;
    }
    let i = n - 2;
    let p0 = if i == 0 { s.path[0] } else { s.path[i - 1] };
    let p1 = s.path[i];
    let p2 = s.path[i + 1];
    let p3 = p2;
    let c1 = (p1.x + (p2.x - p0.x) / 6.0, p1.y + (p2.y - p0.y) / 6.0);
    let c2 = (p2.x - (p3.x - p1.x) / 6.0, p2.y - (p3.y - p1.y) / 6.0);
    let mut pb = PathBuilder::new();
    pb.move_to(p1.x, p1.y);
    pb.cubic_to(c1.0, c1.1, c2.0, c2.1, p2.x, p2.y);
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

    #[test]
    fn extend_skips_noop_movement_inside_stabilizer_rope() {
        let mut c = Canvas::new(256);
        c.begin(64.0, 64.0, 0, 8.0, 1.0);
        assert!(!c.extend(66.0, 65.0, 5));
        assert!(c.extend(200.0, 64.0, 10));
        c.end();
        assert_eq!(c.strokes().len(), 1);
    }

    #[test]
    fn rectangular_canvas_and_png_export() {
        let mut c = Canvas::with_dims(300, 120);
        assert_eq!((c.width(), c.height()), (300, 120));
        c.begin(20.0, 60.0, 0, 10.0, 0.0);
        c.extend(260.0, 60.0, 10);
        c.end();
        let png = c.encode_png_on_white().unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        c.resize(128, 128);
        assert_eq!((c.width(), c.height()), (128, 128));
        assert!(c.strokes().is_empty());
    }
}
