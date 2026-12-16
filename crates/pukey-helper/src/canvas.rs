#![forbid(unsafe_code)]
#[derive(Clone, Copy)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub fn from_colorref(c: u32, a: u8) -> Self {
        let [r, g, b, _] = c.to_le_bytes();
        Self { r, g, b, a }
    }

    fn premultiply(self) -> [u8; 4] {
        [
            mul(self.b, self.a),
            mul(self.g, self.a),
            mul(self.r, self.a),
            self.a,
        ]
    }
}

fn mul(x: u8, y: u8) -> u8 {
    ((x as u16 * y as u16 + 127) / 255) as u8
}

pub struct Canvas<'a> {
    pixels: &'a mut [u32],
    width: i32,
    height: i32,
}
/// Half-open bounds in client pixels.
pub type Bounds = [i32; 4];
impl<'a> Canvas<'a> {
    pub fn new(pixels: &'a mut [u32], width: i32, height: i32) -> Self {
        assert!(
            width >= 0
                && height >= 0
                && (width as usize).checked_mul(height as usize) == Some(pixels.len())
        );
        Self {
            pixels,
            width,
            height,
        }
    }

    pub fn clear(&mut self) {
        self.pixels.fill(0)
    }

    fn blend_pixel(&mut self, x: i32, y: i32, b: u8, g: u8, r: u8, a: u8) {
        let dst = &mut self.pixels[y as usize * self.width as usize + x as usize];
        let [db, dg, dr, da] = dst.to_le_bytes().map(|v| mul(v, 255 - a));
        *dst = u32::from_le_bytes([b + db, g + dg, r + dr, a + da]);
    }

    pub fn fill_rect(&mut self, b: Bounds, c: Color) {
        self.fill_rounded_rect(b, 0, c)
    }

    pub fn stroke_rect(&mut self, b: Bounds, t: i32, c: Color) {
        self.stroke_rounded_rect(b, 0, t, c)
    }

    pub fn fill_rounded_rect(&mut self, b: Bounds, r: i32, c: Color) {
        self.draw(b, r, None, c)
    }

    pub fn stroke_rounded_rect(&mut self, b: Bounds, r: i32, t: i32, c: Color) {
        if t > 0 {
            self.draw(b, r, Some(t), c)
        }
    }

    fn draw(&mut self, bounds: Bounds, radius: i32, stroke: Option<i32>, color: Color) {
        let [l, t, r, b] = bounds;
        let w = r.saturating_sub(l);
        let h = b.saturating_sub(t);
        if w <= 0 || h <= 0 {
            return;
        }
        let radius = radius.clamp(0, w.min(h) / 2);
        let [blue, green, red, a] = color.premultiply();
        for y in t.max(0)..b.min(self.height) {
            for x in l.max(0)..r.min(self.width) {
                // Distance from the nearest horizontal and vertical edges, in pixels.
                let dx = x.saturating_sub(l).min((r - 1) - x);
                let dy = y.saturating_sub(t).min((b - 1) - y);
                let inside = |inset: i32| {
                    if dx < inset || dy < inset {
                        return false;
                    }
                    if dx >= radius || dy >= radius {
                        return true;
                    }
                    let d = |v| (radius - v) as f64 - 0.5;
                    d(dx) * d(dx) + d(dy) * d(dy) <= ((radius - inset) as f64).powi(2)
                };
                if inside(0) && !stroke.is_some_and(inside) {
                    self.blend_pixel(x, y, blue, green, red, a)
                }
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn composite_alpha_mask(
        &mut self,
        dst_x: i32,
        dst_y: i32,
        mask_bgra: &[u32],
        mask_stride: i32,
        mask_w: i32,
        mask_h: i32,
        color: Color,
    ) {
        if mask_stride < mask_w || mask_w <= 0 || mask_h <= 0 {
            return;
        }
        for y in dst_y.max(0)..dst_y.saturating_add(mask_h).min(self.height) {
            for x in dst_x.max(0)..dst_x.saturating_add(mask_w).min(self.width) {
                let i = (y - dst_y) as u64 * mask_stride as u64 + (x - dst_x) as u64;
                let Some(&px) = usize::try_from(i).ok().and_then(|i| mask_bgra.get(i)) else {
                    return;
                };
                let [b, g, r, a] = Color {
                    a: mul(px as u8, color.a),
                    ..color
                }
                .premultiply();
                self.blend_pixel(x, y, b, g, r, a)
            }
        }
    }
}

#[test]
fn source_over_and_mask() {
    let mut pixels = [0; 2];
    let mut c = Canvas::new(&mut pixels, 2, 1);
    c.fill_rect([-1, -1, 3, 2], Color::from_colorref(0xff0000, 128));
    c.composite_alpha_mask(-1, 0, &[0, 128], 2, 2, 1, Color::from_colorref(255, 255));
    assert_eq!(pixels, [0xc0800040, 0x80000080])
}

#[test]
fn rounded_ring() {
    let mut pixels = [0; 25];
    let mut c = Canvas::new(&mut pixels, 5, 5);
    c.stroke_rounded_rect([0, 0, 5, 5], 2, 1, Color::from_colorref(0, 255));
    assert_eq!((pixels[0], pixels[2], pixels[12]), (0, 0xff000000, 0))
}
