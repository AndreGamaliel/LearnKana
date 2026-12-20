//! Stroke data and the "lazy brush" stabilizer.
//!
//! Coordinates are in canvas pixels. Samples keep a timestamp so that
//! pressure (or velocity based features) can be added later.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    /// Milliseconds since the stroke started.
    pub t_ms: u32,
}

impl Point {
    pub fn new(x: f32, y: f32, t_ms: u32) -> Self {
        Self { x, y, t_ms }
    }

    fn dist(&self, other: &Point) -> f32 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }
}

/// A finished or in-progress stroke.
#[derive(Clone, Debug)]
pub struct Stroke {
    /// Raw pointer samples (kept for future checker tuning).
    pub raw: Vec<Point>,
    /// Stabilized brush positions, used for drawing.
    pub path: Vec<Point>,
    /// Brush width in canvas pixels.
    pub width: f32,
}

/// Maximum rope length (canvas pixels) at stabilizer strength 1.0.
pub const MAX_ROPE: f32 = 90.0;

/// Builds a [`Stroke`] from pointer samples using a lazy-brush "rope":
/// the brush only moves when the pointer is further away than the rope length,
/// which removes hand jitter. Strength 0.0 disables stabilization.
pub struct StrokeBuilder {
    stroke: Stroke,
    rope: f32,
    brush: Point,
}

impl StrokeBuilder {
    pub fn new(start: Point, width: f32, strength: f32) -> Self {
        Self::with_max_rope(start, width, strength, MAX_ROPE)
    }

    pub fn with_max_rope(start: Point, width: f32, strength: f32, max_rope: f32) -> Self {
        let rope = strength.clamp(0.0, 1.0) * max_rope.max(0.0);
        Self {
            stroke: Stroke {
                raw: vec![start],
                path: vec![start],
                width,
            },
            rope,
            brush: start,
        }
    }

    pub fn stroke(&self) -> &Stroke {
        &self.stroke
    }

    /// Feed a new pointer sample. Returns `true` if the brush moved enough to add a visible point.
    pub fn add(&mut self, p: Point) -> bool {
        self.stroke.raw.push(p);
        let d = self.brush.dist(&p);
        if d <= self.rope || d < 0.01 {
            return false;
        }
        // Move the brush towards the pointer so the rope is taut.
        let k = (d - self.rope) / d;
        let next = Point::new(
            self.brush.x + (p.x - self.brush.x) * k,
            self.brush.y + (p.y - self.brush.y) * k,
            p.t_ms,
        );
        if self.brush.dist(&next) < 0.75 {
            return false;
        }
        self.brush = next;
        self.stroke.path.push(self.brush);
        true
    }

    /// Finish the stroke. The line is extended to the real pen position so a
    /// stabilized stroke never ends short.
    pub fn finish(mut self) -> Stroke {
        if let Some(last) = self.stroke.raw.last().copied() {
            if self.brush.dist(&last) > 0.5 {
                // Interpolate so the smoothing curve stays rounded.
                let steps = ((self.brush.dist(&last) / 6.0).ceil() as usize).max(1);
                let from = self.brush;
                for i in 1..=steps {
                    let f = i as f32 / steps as f32;
                    self.stroke.path.push(Point::new(
                        from.x + (last.x - from.x) * f,
                        from.y + (last.y - from.y) * f,
                        last.t_ms,
                    ));
                }
            }
        }
        self.stroke
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f32, y: f32) -> Point {
        Point::new(x, y, 0)
    }

    #[test]
    fn no_stabilizer_follows_pointer() {
        let mut b = StrokeBuilder::new(p(0.0, 0.0), 8.0, 0.0);
        b.add(p(10.0, 0.0));
        b.add(p(20.0, 5.0));
        let s = b.finish();
        assert_eq!(s.path.last().unwrap().x, 20.0);
        assert_eq!(s.path.last().unwrap().y, 5.0);
    }

    #[test]
    fn stabilizer_ignores_small_jitter() {
        let mut b = StrokeBuilder::new(p(0.0, 0.0), 8.0, 1.0);
        b.add(p(3.0, 2.0));
        b.add(p(-2.0, 4.0));
        assert_eq!(b.stroke().path.len(), 1);
    }

    #[test]
    fn finish_reaches_real_pen_position() {
        let mut b = StrokeBuilder::new(p(0.0, 0.0), 8.0, 1.0);
        b.add(p(200.0, 0.0));
        let s = b.finish();
        let last = s.path.last().unwrap();
        assert!((last.x - 200.0).abs() < 0.01);
    }
}
