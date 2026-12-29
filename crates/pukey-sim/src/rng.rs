/// Fast deterministic SplitMix64 PRNG for simulation and belief rollouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Use top 24 bits to produce uniform [0.0, 1.0).
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        if upper <= 1 {
            return 0;
        }
        ((self.next_u64() as u128 * upper as u128) >> 64) as usize
    }

    #[inline]
    pub fn chance_percent(&mut self, percent: i32) -> bool {
        if percent <= 0 {
            return false;
        }
        if percent >= 100 {
            return true;
        }
        self.gen_range(100) < percent as usize
    }

    #[inline]
    pub fn chance_f64(&mut self, prob: f64) -> bool {
        if prob.is_nan() || prob <= 0.0 {
            return false;
        }
        if prob >= 1.0 {
            return true;
        }
        f64::from(self.next_f32()) < prob
    }

    #[inline]
    pub fn chance_f32(&mut self, prob: f32) -> bool {
        self.chance_f64(f64::from(prob))
    }

    /// Picks an index from positive finite `f64` weights using `max_w` rescaling to prevent
    /// underflow/overflow; falls back to uniform `gen_range(len)` if no weight is positive finite.
    pub fn weighted_index<F>(&mut self, len: usize, mut weight_at: F) -> usize
    where
        F: FnMut(usize) -> f64,
    {
        if len <= 1 {
            return 0;
        }
        let mut max_w = 0.0f64;
        for i in 0..len {
            let w = weight_at(i);
            if w.is_finite() && w > max_w {
                max_w = w;
            }
        }
        if max_w <= 0.0 {
            return self.gen_range(len);
        }
        let mut total = 0.0f64;
        for i in 0..len {
            let w = weight_at(i);
            if w.is_finite() && w > 0.0 {
                total += w / max_w;
            }
        }
        if !total.is_finite() || total <= 0.0 {
            return self.gen_range(len);
        }
        let mut r = f64::from(self.next_f32()) * total;
        let mut last_pos = 0;
        for i in 0..len {
            let w = weight_at(i);
            if w.is_finite() && w > 0.0 {
                let s = w / max_w;
                if s > 0.0 {
                    last_pos = i;
                    if r < s {
                        return i;
                    }
                    r -= s;
                }
            }
        }
        last_pos
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}
