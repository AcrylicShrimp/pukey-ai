use crate::data::NUM_DRINKS;

pub const PERMS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Debug, Clone, Copy)]
pub struct WeightedWorlds {
    pub entries: [([u8; 3], f32); 6],
    pub len: usize,
}

impl WeightedWorlds {
    #[inline]
    pub fn as_slice(&self) -> &[([u8; 3], f32)] {
        &self.entries[..self.len]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Tracks the exact belief state over the 6 shuffle permutations of the 3 dealt glasses,
/// plus any slot overrides applied by Heaven or Hell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self")]
pub struct BoardBelief {
    /// Sorted multiset of the 3 canonical drink indices dealt before shuffling.
    pub multiset_drinks: [u8; 3],
    /// Bitmask over `PERMS[0..6]`: bit `p` is 1 iff permutation `p` matches all observations.
    pub valid_mask: u8,
    /// Slot drink override set by Heaven or Hell (replaces slot without revealing old identity).
    pub overridden: [Option<u8>; 3],
}

impl serde::Serialize for BoardBelief {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Self::serialize(self, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for BoardBelief {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let belief = Self::deserialize(deserializer)?;
        belief.validate().map_err(serde::de::Error::custom)?;
        Ok(belief)
    }
}

impl BoardBelief {
    pub fn validate(&self) -> Result<(), String> {
        if self.valid_mask == 0 || self.valid_mask > 0b0011_1111 {
            return Err(format!(
                "invalid BoardBelief valid_mask {} (expected 1..=63)",
                self.valid_mask
            ));
        }
        for (slot, &d) in self.multiset_drinks.iter().enumerate() {
            if (d as usize) >= NUM_DRINKS {
                return Err(format!(
                    "invalid BoardBelief multiset_drinks[{slot}] = {d} (expected < {NUM_DRINKS})"
                ));
            }
        }
        for (slot, &ov) in self.overridden.iter().enumerate() {
            if let Some(d) = ov
                && (d as usize) >= NUM_DRINKS
            {
                return Err(format!(
                    "invalid BoardBelief overridden[{slot}] = {d} (expected < {NUM_DRINKS})"
                ));
            }
        }
        Ok(())
    }

    /// Verifies that at least one surviving world matches `glass_drinks` after overrides,
    /// that every opened glass agrees with all surviving worlds, and that overridden slots are opened.
    pub fn validate_against_board(
        &self,
        glass_drinks: &[u8; 3],
        glass_opened: &[bool; 3],
    ) -> Result<(), String> {
        let mut matches_board = false;
        for (p, perm) in PERMS.iter().enumerate() {
            if (self.valid_mask & (1 << p)) == 0 {
                continue;
            }
            let mut world_matches_all = true;
            for slot in 0..3 {
                let expected = self.overridden[slot].unwrap_or(self.multiset_drinks[perm[slot]]);
                if expected != glass_drinks[slot] {
                    world_matches_all = false;
                }
                if glass_opened[slot] && expected != glass_drinks[slot] {
                    return Err(format!(
                        "opened glass[{slot}] = {} contradicts surviving belief world perm[{p}] (expected {expected})",
                        glass_drinks[slot]
                    ));
                }
            }
            if world_matches_all {
                matches_board = true;
            }
        }
        if !matches_board {
            return Err(format!(
                "BoardBelief has no surviving world matching glass_drinks {glass_drinks:?}"
            ));
        }
        for slot in 0..3 {
            if self.overridden[slot].is_some() && !glass_opened[slot] {
                return Err(format!(
                    "overridden glass[{slot}] must be marked glass_opened"
                ));
            }
        }
        Ok(())
    }

    pub fn from_dealt(mut drinks: [u8; 3]) -> Self {
        drinks.sort_unstable();
        Self {
            multiset_drinks: drinks,
            valid_mask: 0b0011_1111,
            overridden: [None; 3],
        }
    }

    /// Returns true if conditioning `slot` to `drink_idx` matches at least one consistent world.
    #[inline]
    pub fn can_observe_original_slot(&self, slot: usize, drink_idx: u8) -> bool {
        PERMS.iter().enumerate().any(|(p, perm)| {
            (self.valid_mask & (1 << p)) != 0 && self.multiset_drinks[perm[slot]] == drink_idx
        })
    }

    /// Conditions the belief state on discovering the original pre-override drink at `slot`.
    pub fn observe_original_slot(&mut self, slot: usize, drink_idx: u8) {
        let mut next_mask = 0u8;
        for (p, perm) in PERMS.iter().enumerate() {
            if (self.valid_mask & (1 << p)) != 0 && self.multiset_drinks[perm[slot]] == drink_idx {
                next_mask |= 1 << p;
            }
        }
        debug_assert!(next_mask != 0, "impossible observation for belief state");
        if next_mask != 0 {
            self.valid_mask = next_mask;
        }
    }

    /// Records a Heaven or Hell replacement at `slot`, preserving uncertainty over remaining slots.
    pub fn set_override(&mut self, slot: usize, drink_idx: u8) {
        self.overridden[slot] = Some(drink_idx);
    }

    /// Returns deduplicated `([slot0_drink, slot1_drink, slot2_drink], multiplicity)` outcomes
    /// on the stack, where `multiplicity` is the exact count of consistent permutations in `1..=6`.
    pub fn consistent_world_counts(&self) -> ([([u8; 3], u8); 6], usize) {
        let mut entries = [([0u8; 3], 0u8); 6];
        let mut len = 0usize;
        for (p, perm) in PERMS.iter().enumerate() {
            if (self.valid_mask & (1 << p)) != 0 {
                let mut drinks = [
                    self.multiset_drinks[perm[0]],
                    self.multiset_drinks[perm[1]],
                    self.multiset_drinks[perm[2]],
                ];
                for (drink, &ov) in drinks.iter_mut().zip(self.overridden.iter()) {
                    if let Some(ov) = ov {
                        *drink = ov;
                    }
                }
                if let Some(entry) = entries[..len].iter_mut().find(|e| e.0 == drinks) {
                    entry.1 += 1;
                } else {
                    entries[len] = (drinks, 1);
                    len += 1;
                }
            }
        }
        (entries, len)
    }

    /// Returns deduplicated `([slot0_drink, slot1_drink, slot2_drink], probability)` outcomes
    /// on the stack for every consistent world.
    pub fn consistent_worlds(&self) -> WeightedWorlds {
        let (counts, len) = self.consistent_world_counts();
        let total: u32 = counts[..len].iter().map(|&(_, m)| u32::from(m)).sum();
        let mut out = WeightedWorlds {
            entries: [([0u8; 3], 0.0); 6],
            len,
        };
        if total == 0 {
            out.len = 0;
            return out;
        }
        let inv = 1.0 / (total as f32);
        for i in 0..len {
            let (drinks, mult) = counts[i];
            out.entries[i] = (drinks, (mult as f32) * inv);
        }
        out
    }

    /// Returns the exact posterior distribution over canonical drink indices `0..NUM_DRINKS` at `slot`.
    pub fn slot_drink_distribution(&self, slot: usize) -> [f32; NUM_DRINKS] {
        let mut dist = [0.0f32; NUM_DRINKS];
        if let Some(ov) = self.overridden[slot] {
            dist[ov as usize] = 1.0;
            return dist;
        }
        let count = self.valid_mask.count_ones();
        if count == 0 {
            return dist;
        }
        let inv = 1.0 / (count as f32);
        for (p, perm) in PERMS.iter().enumerate() {
            if (self.valid_mask & (1 << p)) != 0 {
                let d = self.multiset_drinks[perm[slot]] as usize;
                dist[d] += inv;
            }
        }
        dist
    }

    /// True if all consistent worlds agree on the current drink in `slot`.
    pub fn is_slot_certain(&self, slot: usize) -> bool {
        if self.overridden[slot].is_some() {
            return true;
        }
        let mut expected = None;
        for (p, perm) in PERMS.iter().enumerate() {
            if (self.valid_mask & (1 << p)) != 0 {
                let d = self.multiset_drinks[perm[slot]];
                match expected {
                    None => expected = Some(d),
                    Some(prev) if prev != d => return false,
                    Some(_) => {}
                }
            }
        }
        expected.is_some()
    }
}
