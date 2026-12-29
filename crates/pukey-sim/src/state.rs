use crate::action::{Action, CardKind, NUM_ACTIONS};
use crate::belief::BoardBelief;
use crate::data::{
    GameData, NUM_ACTIVE_TRICKS, NUM_DRINKS, NUM_FAM_SKILLS, SoulAppearOn, SoulCategory,
    SoulTechTree, WeightScaling,
};
use crate::rng::Rng;
use std::ops::{Index, IndexMut};

pub const MAX_SNAPSHOT_JSON_BYTES: usize = 256 * 1024;
pub const FEMME_BLESSING_MAX_PENALTY: i32 = 10;

const HAND_INLINE_CAP: usize = 16;
const EMPTY_HAND_CARD: HandCard = HandCard {
    kind: CardKind::Active(0),
    remain_turns: -1,
    sealed: false,
};

pub const FAM_DOUBLE: usize = 0;
pub const FAM_TRIPLE: usize = 1;
pub const FAM_WATER_CHASER: usize = 2;
pub const FAM_HELLSPIRYTUS: usize = 3;
const FAM_INFERNO_SEVEN: usize = 4;
pub const FAM_ASTAQUILA: usize = 5;
pub const FAM_CHAOS_TRICK: usize = 6;
pub const FAM_SUDDEN_DEATH: usize = 7;
pub const FAM_BRAIN_FOG: usize = 8;
pub const FAM_ARMAGEDDON: usize = 10;
pub const FAM_LIMIT: usize = 11;
pub const FAM_DEMONS_DECREE: usize = 12;
pub const FAM_LAST_CALL: usize = 13;
pub const FAM_HANGOVER: usize = 14;
const FAM_BLIND_SHUFFLE: usize = 15;
pub const FAM_FEMMES_BLESSING: usize = 16;
pub const FAM_PROHIBITION: usize = 17;
pub const FAM_TRICK_TAX: usize = 18;

#[inline]
pub fn fam_rule_conflict_mask(rule_idx: usize) -> u8 {
    match rule_idx {
        FAM_WATER_CHASER | FAM_HELLSPIRYTUS | FAM_INFERNO_SEVEN | FAM_ASTAQUILA
        | FAM_SUDDEN_DEATH | FAM_ARMAGEDDON => 1,
        FAM_BRAIN_FOG | FAM_TRICK_TAX => 1 << 1,
        FAM_DOUBLE | FAM_TRIPLE => 1 << 2,
        FAM_LIMIT | FAM_PROHIBITION => 1 << 3,
        FAM_BLIND_SHUFFLE => 1 << 4,
        FAM_CHAOS_TRICK | FAM_HANGOVER => 1 << 5,
        _ => 0,
    }
}

#[inline]
pub fn fam_rules_compatible(a: usize, b: usize) -> bool {
    a != b && fam_rule_conflict_mask(a) & fam_rule_conflict_mask(b) == 0
}

#[inline]
fn fam_random_pair_cost(ca: i32, cb: i32, pct: i32) -> i32 {
    let sum = i128::from(ca) + i128::from(cb);
    let scaled = sum * i128::from(pct) / 100;
    scaled.clamp(0, i128::from(i32::MAX)) as i32
}

fn sample_fam_pair(
    rng: &mut Rng,
    singles: &[(usize, i32, f64)],
    pct: i32,
) -> Option<([usize; 2], i32)> {
    if singles.len() < 2 {
        return None;
    }
    for _ in 0..32 {
        let mut draw = || singles[rng.weighted_index(singles.len(), |i| singles[i].2)];
        let (a, ca, _) = draw();
        let (b, cb, _) = draw();
        if fam_rules_compatible(a, b) {
            return Some(([a, b], fam_random_pair_cost(ca, cb, pct)));
        }
    }
    None
}

pub const TRICK_CHECK: usize = 0;
pub const TRICK_DOUBLE_FIST: usize = 1;
pub const TRICK_COOL_OFF: usize = 2;
pub const TRICK_DEMONS_BLESSING: usize = 3;
pub const TRICK_BELL_OF_CONFUSION: usize = 4;
pub const TRICK_BREAKTHROUGH: usize = 5;
pub const TRICK_DOPING: usize = 6;
pub const TRICK_HEAVEN_OR_HELL: usize = 7;
pub const TRICK_PUKEY_KISS: usize = 8;
pub const TRICK_RESETTING_SHOT: usize = 9;

const MAX_HAND_LIMIT: i32 = 7;
const MAX_PENDING_DRAW_CHECKS: i32 = 2;
const MAX_PUKEY_KISS_KEEP_CHECKS: i32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Phase {
    BoardReroll,
    TrickPhase,
    SelectGlass,
    DiscardExcess,
    FamRuleSuggest,
    SoulShop,
    Terminal { cleared: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HandCard {
    pub kind: CardKind,
    pub remain_turns: i8,
    pub sealed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepResult {
    pub reward: f32,
    pub done: bool,
    pub cleared: bool,
    pub round_reached: usize,
    pub round_advanced: bool,
    pub round_cleared: bool,
    pub player_busted: bool,
}

/// Inline small-buffer hand container avoiding heap allocations up to 16 cards.
#[derive(Debug, Clone)]
pub struct HandBuf {
    inline: [HandCard; HAND_INLINE_CAP],
    inline_len: u8,
    overflow: Vec<HandCard>,
}

impl Default for HandBuf {
    fn default() -> Self {
        Self::new()
    }
}

impl HandBuf {
    #[inline]
    pub fn new() -> Self {
        Self {
            inline: [EMPTY_HAND_CARD; HAND_INLINE_CAP],
            inline_len: 0,
            overflow: Vec::new(),
        }
    }

    pub fn from_slice(cards: &[HandCard]) -> Self {
        let mut buf = Self::new();
        for &c in cards {
            buf.push(c);
        }
        buf
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len as usize + self.overflow.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.inline_len = 0;
        if !self.overflow.is_empty() {
            self.overflow = Vec::new();
        }
    }

    #[inline]
    pub fn push(&mut self, card: HandCard) {
        let il = self.inline_len as usize;
        if il < HAND_INLINE_CAP {
            self.inline[il] = card;
            self.inline_len += 1;
        } else {
            self.overflow.push(card);
        }
    }

    pub fn remove(&mut self, index: usize) -> HandCard {
        let il = self.inline_len as usize;
        debug_assert!(self.overflow.is_empty() || il == HAND_INLINE_CAP);
        if index < il {
            let removed = self.inline[index];
            for i in index..(il - 1) {
                self.inline[i] = self.inline[i + 1];
            }
            if !self.overflow.is_empty() {
                self.inline[il - 1] = self.overflow.remove(0);
                if self.overflow.is_empty() {
                    self.overflow = Vec::new();
                }
            } else {
                self.inline_len -= 1;
            }
            removed
        } else {
            let removed = self.overflow.remove(index - il);
            if self.overflow.is_empty() {
                self.overflow = Vec::new();
            }
            removed
        }
    }

    pub fn retain_mut<F>(&mut self, mut f: F)
    where
        F: FnMut(&mut HandCard) -> bool,
    {
        let mut write = 0usize;
        let il = self.inline_len as usize;
        for read in 0..il {
            let mut card = self.inline[read];
            if f(&mut card) {
                self.inline[write] = card;
                write += 1;
            }
        }
        self.inline_len = write as u8;
        if !self.overflow.is_empty() {
            let mut i = 0usize;
            while i < self.overflow.len() {
                if f(&mut self.overflow[i]) {
                    let il_cur = self.inline_len as usize;
                    if il_cur < HAND_INLINE_CAP {
                        let c = self.overflow.remove(i);
                        self.inline[il_cur] = c;
                        self.inline_len += 1;
                        continue;
                    }
                    i += 1;
                } else {
                    self.overflow.remove(i);
                }
            }
            if self.overflow.is_empty() {
                self.overflow = Vec::new();
            }
        }
    }

    #[inline]
    pub fn iter(
        &self,
    ) -> std::iter::Chain<std::slice::Iter<'_, HandCard>, std::slice::Iter<'_, HandCard>> {
        self.inline[..self.inline_len as usize]
            .iter()
            .chain(self.overflow.iter())
    }

    #[inline]
    pub fn iter_mut(
        &mut self,
    ) -> std::iter::Chain<std::slice::IterMut<'_, HandCard>, std::slice::IterMut<'_, HandCard>>
    {
        self.inline[..self.inline_len as usize]
            .iter_mut()
            .chain(self.overflow.iter_mut())
    }
}

impl Index<usize> for HandBuf {
    type Output = HandCard;

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        let il = self.inline_len as usize;
        if idx < il {
            &self.inline[idx]
        } else {
            &self.overflow[idx - il]
        }
    }
}

impl IndexMut<usize> for HandBuf {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        let il = self.inline_len as usize;
        if idx < il {
            &mut self.inline[idx]
        } else {
            &mut self.overflow[idx - il]
        }
    }
}

impl<'a> IntoIterator for &'a HandBuf {
    type Item = &'a HandCard;
    type IntoIter =
        std::iter::Chain<std::slice::Iter<'a, HandCard>, std::slice::Iter<'a, HandCard>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut HandBuf {
    type Item = &'a mut HandCard;
    type IntoIter =
        std::iter::Chain<std::slice::IterMut<'a, HandCard>, std::slice::IterMut<'a, HandCard>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl From<Vec<HandCard>> for HandBuf {
    fn from(v: Vec<HandCard>) -> Self {
        Self::from_slice(&v)
    }
}

impl PartialEq for HandBuf {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

impl Eq for HandBuf {}

impl serde::Serialize for HandBuf {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.collect_seq(self.iter())
    }
}

impl<'de> serde::Deserialize<'de> for HandBuf {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let cards = Vec::<HandCard>::deserialize(deserializer)?;
        Ok(Self::from(cards))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CrnClock {
    seed: u64,
    rematch_seq: u32,
}

impl CrnClock {
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            rematch_seq: 0,
        }
    }

    pub const fn seed(self) -> u64 {
        self.seed
    }

    pub const fn rematch_seq(self) -> u32 {
        self.rematch_seq
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn crn_subseed(
    seed: u64,
    round: usize,
    total_busts: u16,
    rematch_seq: u32,
    turn: u16,
    tag: u8,
    sub: u64,
) -> u64 {
    let mut z = splitmix64(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
    z = splitmix64(z.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ (round as u64));
    z = splitmix64(z.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ (total_busts as u64));
    z = splitmix64(z.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ (rematch_seq as u64));
    z = splitmix64(z.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ (turn as u64));
    z = splitmix64(z.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ (tag as u64));
    splitmix64(z.wrapping_add(0x9e37_79b9_7f4a_7c15) ^ sub) ^ 0x517c_c1b7_2722_0a95
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(remote = "Self")]
pub struct ChallengeState {
    pub rng: Rng,
    pub player_level: usize,
    pub phase: Phase,

    /// Current Challenge round (1..=99).
    pub round: usize,
    pub turn_in_round: u16,
    /// Monotonic elapsed turns within the current round attempt (never rewound on Draw rematches).
    #[serde(default)]
    pub round_elapsed_turns: u16,
    /// Set when a Level-4 milestone round ends (loss or win) so loss retries drop to the normal
    /// `fam_table_level` while draw rematches retain Level 4 (Ver.1.0.2 `bChallengeBattleUsesLevel4`).
    #[serde(default)]
    pub milestone_retry_cleared: bool,

    // Player persistent stats across the Challenge run
    pub total_battle_xp: i32,
    pub run_alcohol_consumed: i32,
    pub passive_alcohol_max_bonus: i32,
    pub persistent_alcohol_max_bonus: i32,
    pub passive_hand_limit_bonus: i32,
    pub base_player_alcohol_max: i32,
    pub player_alcohol_max: i32,
    pub player_alcohol: i32,
    pub hand_limit: i32,
    pub max_lp: i32,
    pub lp: i32,
    pub total_busts: u16,
    pub coins: i32,
    pub unlocked_drinks: u16,
    pub skill_ranks: [u8; NUM_ACTIVE_TRICKS],
    pub owned_unique_souls: u64,
    pub passive_free_change_bonus: i32,

    // Next-round buffs bought from Common Souls
    pub next_round_alc_bonus: i32,
    pub next_round_req_offset: i32,
    pub next_round_coin_mult: f32,
    pub next_round_free_change: i32,
    pub next_round_draw_soul: Option<u8>,
    pub next_round_draw_count: usize,
    pub next_round_drink_boosts: [f32; NUM_DRINKS],

    // Active round buffs copied from next_round at start of round
    pub round_alc_bonus: i32,
    pub round_femme_penalty: i32,
    pub round_free_change_bonus: i32,
    pub round_req_alcohol_offset: i32,
    pub round_coin_multiplier: f32,
    pub round_drink_boosts: [f32; NUM_DRINKS],

    // Fam opponent state
    pub fam_alcohol_max: i32,
    pub fam_alcohol: i32,
    pub fam_rule_gauge: i32,
    pub active_fam_rules: u32,

    // Hand and turn state
    pub hand: HandBuf,
    pub reroll_count: i32,
    pub free_changes_left: i32,

    // Board & belief state
    pub glass_drinks: [u8; 3],
    pub glass_intact: [bool; 3],
    pub glass_opened: [bool; 3],
    pub glass_mult: [i32; 3],
    pub belief: BoardBelief,

    // Turn-local active trick modifiers
    pub double_fist_remaining: u8,
    pub double_fist_proc_pct: u8,
    pub first_player_pick: Option<usize>,
    pub bell_of_confusion_active: bool,
    pub bell_proc_pct: u8,
    pub skip_player_pick: bool,
    pub pukey_kiss_active: bool,
    pub pukey_kiss_keep_checks: i32,
    pub pending_draw_checks: i32,
    pub pending_doping_casts: [u8; 4],
    pub locked_trick_type: Option<u8>,
    pub req_alcohol_addition: i32,
    pub trick_coin_cost: i32,

    // Pending Fam rule suggest state
    pub pending_fam_rules: [u8; 2],
    pub pending_fam_rules_len: u8,
    pub pending_fam_base_cost: i32,
    pub fam_change_count: u8,

    // Pending Soul shop state
    pub shop_searches_left: i32,
    pub shop_is_lose: bool,
    pub shop_offers: [Option<usize>; 3],
    pub trip_death_pending: bool,
}

impl serde::Serialize for ChallengeState {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Self::serialize(self, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for ChallengeState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let state = Self::deserialize(deserializer)?;
        state
            .validate_structural()
            .map_err(serde::de::Error::custom)?;
        Ok(state)
    }
}

impl ChallengeState {
    pub fn from_json_bounded(bytes: &[u8], data: &GameData) -> anyhow::Result<Self> {
        if bytes.len() > MAX_SNAPSHOT_JSON_BYTES {
            anyhow::bail!(
                "snapshot JSON exceeds maximum size ({} > {} bytes)",
                bytes.len(),
                MAX_SNAPSHOT_JSON_BYTES
            );
        }
        let state: Self = serde_json::from_slice(bytes)?;
        state.validate(data)?;
        Ok(state)
    }

    fn validate_structural(&self) -> Result<(), String> {
        self.belief.validate()?;
        if self.player_level < 1 {
            return Err(format!(
                "invalid player_level {} (expected >= 1)",
                self.player_level
            ));
        }
        if self.round < 1 {
            return Err(format!("invalid round {} (expected >= 1)", self.round));
        }
        if self.base_player_alcohol_max < 0
            || self.player_alcohol_max < 0
            || self.player_alcohol < 0
        {
            return Err(format!(
                "invalid player alcohol bounds: alcohol={}, max={}, base_max={}",
                self.player_alcohol, self.player_alcohol_max, self.base_player_alcohol_max
            ));
        }
        if self.hand_limit < 1 || self.hand_limit > MAX_HAND_LIMIT {
            return Err(format!(
                "invalid hand_limit {} (expected 1..={MAX_HAND_LIMIT})",
                self.hand_limit
            ));
        }
        if self.total_battle_xp < 0
            || self.run_alcohol_consumed < 0
            || self.fam_rule_gauge < 0
            || self.round_femme_penalty < 0
            || self.reroll_count < 0
            || self.free_changes_left < 0
        {
            return Err("negative run/round counter".into());
        }
        if self.max_lp < 0 || self.max_lp > 5 || self.lp < 0 || self.lp > self.max_lp {
            return Err(format!(
                "invalid LP bounds: lp={}, max_lp={}",
                self.lp, self.max_lp
            ));
        }
        if self.coins < 0 {
            return Err(format!("invalid coins {} (expected >= 0)", self.coins));
        }
        if (self.unlocked_drinks & !((1u16 << NUM_DRINKS) - 1)) != 0 {
            return Err(format!(
                "invalid unlocked_drinks bitmask {:#x}",
                self.unlocked_drinks
            ));
        }
        if let Some((sk, &rank)) = self.skill_ranks.iter().enumerate().find(|(_, r)| **r > 3) {
            return Err(format!(
                "invalid skill_ranks[{sk}] = {rank} (expected 0..=3)"
            ));
        }
        for (i, card) in self.hand.iter().enumerate() {
            card.kind
                .validate()
                .map_err(|e| format!("invalid hand[{i}].kind: {e}"))?;
        }
        if !self.next_round_coin_mult.is_finite() || self.next_round_coin_mult < 0.0 {
            return Err(format!(
                "invalid next_round_coin_mult {}",
                self.next_round_coin_mult
            ));
        }
        if !self.round_coin_multiplier.is_finite() || self.round_coin_multiplier < 0.0 {
            return Err(format!(
                "invalid round_coin_multiplier {}",
                self.round_coin_multiplier
            ));
        }
        for (i, &boost) in self.next_round_drink_boosts.iter().enumerate() {
            if !boost.is_finite() || boost < 0.0 {
                return Err(format!("invalid next_round_drink_boosts[{i}] = {boost}"));
            }
        }
        for (i, &boost) in self.round_drink_boosts.iter().enumerate() {
            if !boost.is_finite() || boost < 0.0 {
                return Err(format!("invalid round_drink_boosts[{i}] = {boost}"));
            }
        }
        if self.fam_alcohol_max < 1 || self.fam_alcohol < 0 {
            return Err(format!(
                "invalid fam alcohol bounds: fam_alcohol={}, fam_alcohol_max={}",
                self.fam_alcohol, self.fam_alcohol_max
            ));
        }
        if (self.active_fam_rules & !((1u32 << NUM_FAM_SKILLS) - 1)) != 0 {
            return Err(format!(
                "invalid active_fam_rules bitmask {:#x}",
                self.active_fam_rules
            ));
        }
        for (slot, &d) in self.glass_drinks.iter().enumerate() {
            if (d as usize) >= NUM_DRINKS {
                return Err(format!(
                    "invalid glass_drinks[{slot}] = {d} (expected < {NUM_DRINKS})"
                ));
            }
        }
        for (slot, &mult) in self.glass_mult.iter().enumerate() {
            if mult < 1 {
                return Err(format!(
                    "invalid glass_mult[{slot}] = {mult} (expected >= 1)"
                ));
            }
        }
        if self.double_fist_remaining > 2 {
            return Err(format!(
                "invalid double_fist_remaining {} (expected 0..=2)",
                self.double_fist_remaining
            ));
        }
        if self.double_fist_proc_pct > 100 || self.bell_proc_pct > 100 {
            return Err(format!(
                "invalid proc pct: double_fist={}, bell={}",
                self.double_fist_proc_pct, self.bell_proc_pct
            ));
        }
        if let Some(slot) = self.first_player_pick
            && slot >= 3
        {
            return Err(format!("invalid first_player_pick {slot} (expected < 3)"));
        }
        if let Some(sk) = self.locked_trick_type
            && (sk as usize) >= NUM_ACTIVE_TRICKS
        {
            return Err(format!(
                "invalid locked_trick_type {sk} (expected < {NUM_ACTIVE_TRICKS})"
            ));
        }
        if self.pending_fam_rules_len > 2 {
            return Err(format!(
                "invalid pending_fam_rules_len {} (expected <= 2)",
                self.pending_fam_rules_len
            ));
        }
        for (i, &rule) in self.pending_fam_rules[..self.pending_fam_rules_len as usize]
            .iter()
            .enumerate()
        {
            if (rule as usize) >= NUM_FAM_SKILLS {
                return Err(format!(
                    "invalid pending_fam_rules[{i}] = {rule} (expected < {NUM_FAM_SKILLS})"
                ));
            }
        }
        if self.pending_draw_checks < 0 || self.pending_draw_checks > MAX_PENDING_DRAW_CHECKS {
            return Err(format!(
                "invalid pending_draw_checks {} (expected 0..={MAX_PENDING_DRAW_CHECKS})",
                self.pending_draw_checks
            ));
        }
        if self.pending_draw_checks > 0
            && !matches!(self.phase, Phase::TrickPhase | Phase::SelectGlass)
        {
            return Err(format!(
                "non-zero pending_draw_checks {} outside TrickPhase/SelectGlass",
                self.pending_draw_checks
            ));
        }
        if self.pukey_kiss_keep_checks < 0
            || self.pukey_kiss_keep_checks > MAX_PUKEY_KISS_KEEP_CHECKS
        {
            return Err(format!(
                "invalid pukey_kiss_keep_checks {} (expected 0..={MAX_PUKEY_KISS_KEEP_CHECKS})",
                self.pukey_kiss_keep_checks
            ));
        }
        if self.pukey_kiss_active && self.phase != Phase::SelectGlass {
            return Err("pukey_kiss_active outside SelectGlass".into());
        }
        if !self.pukey_kiss_active && self.pukey_kiss_keep_checks != 0 {
            return Err(format!(
                "non-zero pukey_kiss_keep_checks {} while pukey_kiss_active is false",
                self.pukey_kiss_keep_checks
            ));
        }
        if self.next_round_draw_count > 0 && self.next_round_draw_soul.is_none() {
            return Err(format!(
                "next_round_draw_count {} requires next_round_draw_soul",
                self.next_round_draw_count
            ));
        }
        if self.next_round_draw_count > self.hand_limit as usize {
            return Err(format!(
                "next_round_draw_count {} exceeds hand_limit {}",
                self.next_round_draw_count, self.hand_limit
            ));
        }
        if (self.next_round_draw_count > 0 || self.next_round_draw_soul.is_some())
            && self.phase != Phase::SoulShop
        {
            return Err("next_round_draw state set outside SoulShop".into());
        }
        if self.trip_death_pending && !(self.phase == Phase::SoulShop && self.shop_is_lose) {
            return Err("trip_death_pending set outside Lose SoulShop".into());
        }
        if self.pending_fam_base_cost < 0 {
            return Err(format!(
                "invalid pending_fam_base_cost {} (expected >= 0)",
                self.pending_fam_base_cost
            ));
        }
        if self.shop_searches_left < 0 {
            return Err(format!(
                "invalid shop_searches_left {} (expected >= 0)",
                self.shop_searches_left
            ));
        }
        if self.is_board_phase() {
            self.belief
                .validate_against_board(&self.glass_drinks, &self.glass_opened)?;
        }

        match self.phase {
            Phase::BoardReroll | Phase::TrickPhase => {
                if self.first_player_pick.is_some() || self.double_fist_remaining != 0 {
                    return Err(
                        "invalid double-fist / first_player_pick outside SelectGlass".into(),
                    );
                }
                if !self.glass_intact.iter().any(|&intact| intact) {
                    return Err("no intact glasses in board phase".into());
                }
            }
            Phase::SelectGlass => {
                let selectable =
                    (0..3).any(|s| self.glass_intact[s] && self.first_player_pick != Some(s));
                if !selectable {
                    return Err("no selectable glass in SelectGlass phase".into());
                }
                if let Some(first) = self.first_player_pick
                    && (self.double_fist_remaining != 1 || !self.glass_intact[first])
                {
                    return Err("invalid first_player_pick state in SelectGlass phase".into());
                }
                if self.double_fist_remaining == 2 {
                    if self.first_player_pick.is_some() {
                        return Err(
                            "first_player_pick must be None when double_fist_remaining == 2".into(),
                        );
                    }
                    let intact_cnt = self.glass_intact.iter().filter(|&&ok| ok).count();
                    if intact_cnt < 2 {
                        return Err(format!(
                            "double_fist_remaining == 2 requires at least 2 intact glasses (got {intact_cnt})"
                        ));
                    }
                }
            }
            Phase::DiscardExcess => {
                if self.hand.len() <= self.hand_limit as usize {
                    return Err(format!(
                        "DiscardExcess phase requires hand.len() ({}) > hand_limit ({})",
                        self.hand.len(),
                        self.hand_limit
                    ));
                }
            }
            Phase::FamRuleSuggest => {
                if !(1..=2).contains(&self.pending_fam_rules_len) {
                    return Err(format!(
                        "FamRuleSuggest phase requires 1..=2 pending rules, got {}",
                        self.pending_fam_rules_len
                    ));
                }
                if self.pending_fam_rules_len == 2
                    && self.pending_fam_rules[0] == self.pending_fam_rules[1]
                {
                    return Err("duplicate pending Fam rule pair".into());
                }
            }
            Phase::SoulShop => {
                if self.shop_searches_left < 1 {
                    return Err(format!(
                        "SoulShop phase requires shop_searches_left >= 1, got {}",
                        self.shop_searches_left
                    ));
                }
            }
            Phase::Terminal { .. } => {}
        }

        if self.phase != Phase::FamRuleSuggest
            && (self.pending_fam_rules_len != 0
                || self.pending_fam_base_cost != 0
                || self.fam_change_count != 0)
        {
            return Err("non-empty pending Fam rule state outside FamRuleSuggest".into());
        }
        if self.phase != Phase::SoulShop
            && (self.shop_searches_left != 0
                || self.shop_is_lose
                || self.shop_offers.iter().any(Option::is_some))
        {
            return Err("non-empty shop state outside SoulShop".into());
        }

        Ok(())
    }

    pub fn validate(&self, data: &GameData) -> anyhow::Result<()> {
        self.validate_structural().map_err(anyhow::Error::msg)?;
        if self.player_level > data.player_levels.len() {
            anyhow::bail!(
                "invalid player_level {} (expected 1..={})",
                self.player_level,
                data.player_levels.len()
            );
        }
        if self.round > data.challenge.rounds.len() {
            anyhow::bail!(
                "invalid round {} (expected 1..={})",
                self.round,
                data.challenge.rounds.len()
            );
        }
        if self.coins > data.max_coins {
            anyhow::bail!(
                "coins {} exceeds data.max_coins {}",
                self.coins,
                data.max_coins
            );
        }
        if self.base_player_alcohol_max > data.max_alcohol_max
            || self.player_alcohol_max > data.max_alcohol_max
        {
            anyhow::bail!(
                "player alcohol max ({}, {}) exceeds data.max_alcohol_max {}",
                self.base_player_alcohol_max,
                self.player_alcohol_max,
                data.max_alcohol_max
            );
        }
        let lvl = data.player_level(self.player_level);
        let expected_max_lp = lvl.lp.clamp(0, 5);
        if self.max_lp != expected_max_lp {
            anyhow::bail!(
                "invalid max_lp {} for player_level {} (expected {expected_max_lp})",
                self.max_lp,
                self.player_level
            );
        }
        let max_draw_checks = data.active_tricks[TRICK_BREAKTHROUGH]
            .secondary_value
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0);
        if self.pending_draw_checks > max_draw_checks {
            anyhow::bail!(
                "pending_draw_checks {} exceeds Breakthrough limit {max_draw_checks}",
                self.pending_draw_checks
            );
        }
        let max_kiss_checks = data.active_tricks[TRICK_PUKEY_KISS]
            .secondary_value
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(0);
        if self.pukey_kiss_keep_checks > max_kiss_checks {
            anyhow::bail!(
                "pukey_kiss_keep_checks {} exceeds Pukey Kiss limit {max_kiss_checks}",
                self.pukey_kiss_keep_checks
            );
        }
        let mut owned_lose_count = 0usize;
        for i in 0..64 {
            if self.owns_soul(i) {
                if i >= data.souls.len() {
                    anyhow::bail!(
                        "owned_unique_souls bit {i} out of range (souls.len() = {})",
                        data.souls.len()
                    );
                }
                let soul = &data.souls[i];
                if soul.category != SoulCategory::Unique
                    || !soul.is_enabled
                    || soul.has_grant_key_items
                {
                    anyhow::bail!(
                        "owned_unique_souls bit {i} references non-ownable soul {}",
                        soul.soul_id
                    );
                }
                for &req in &soul.required_souls {
                    if !self.owns_soul(req) {
                        anyhow::bail!(
                            "owned unique soul {} requires unowned prerequisite {}",
                            soul.soul_id,
                            data.souls[req].soul_id
                        );
                    }
                }
                if soul.appear_on == SoulAppearOn::Lose {
                    owned_lose_count += 1;
                }
            }
        }
        let loss_budget = (self.max_lp - self.lp).max(0) as usize;
        if owned_lose_count > loss_budget {
            anyhow::bail!(
                "owned Lose soul count {owned_lose_count} exceeds loss budget {loss_budget} (max_lp={}, lp={})",
                self.max_lp,
                self.lp
            );
        }
        if let Some(s_idx) = self.next_round_draw_soul {
            let idx = s_idx as usize;
            if idx >= data.souls.len() {
                anyhow::bail!(
                    "next_round_draw_soul {s_idx} out of range (souls.len() = {})",
                    data.souls.len()
                );
            }
            let soul = &data.souls[idx];
            if soul.next_draw_candidates.is_empty() || soul.next_draw_count == 0 {
                anyhow::bail!(
                    "next_round_draw_soul {} cannot grant extra draws",
                    soul.soul_id
                );
            }
        }
        let init_count = lvl.trick_count.clamp(0, 5).min(self.hand_limit) as usize;
        let max_extra = (self.hand_limit as usize).saturating_sub(init_count);
        let max_soul_draw = data
            .souls
            .iter()
            .map(|s| s.next_draw_count)
            .max()
            .unwrap_or(0);
        let max_shop_draws = (data.max_search_count.max(0) as usize).saturating_mul(max_soul_draw);
        let draw_cap = max_extra.min(max_shop_draws);
        if self.next_round_draw_count > draw_cap {
            anyhow::bail!(
                "next_round_draw_count {} exceeds remaining round-start draw capacity {draw_cap}",
                self.next_round_draw_count
            );
        }
        for (i, card) in self.hand.iter().enumerate() {
            if let CardKind::Active(sk) = card.kind
                && (sk as usize) >= data.active_tricks.len()
            {
                anyhow::bail!("hand[{i}] active trick index {sk} out of range");
            }
        }
        if let Some(sk) = self.locked_trick_type
            && (sk as usize) >= data.active_tricks.len()
        {
            anyhow::bail!("locked_trick_type {sk} out of range");
        }
        for (slot, &d) in self.glass_drinks.iter().enumerate() {
            if (d as usize) >= data.drinks.len() {
                anyhow::bail!("glass_drinks[{slot}] = {d} out of range");
            }
        }
        for (i, &rule) in self.pending_fam_rules[..self.pending_fam_rules_len as usize]
            .iter()
            .enumerate()
        {
            if (rule as usize) >= data.fam_skills.len() {
                anyhow::bail!("pending_fam_rules[{i}] = {rule} out of range");
            }
        }
        let mut seen_offers = [usize::MAX; 3];
        let mut seen_len = 0usize;
        for (slot, &offer) in self.shop_offers.iter().enumerate() {
            let Some(s_idx) = offer else {
                continue;
            };
            if s_idx >= data.souls.len() {
                anyhow::bail!(
                    "shop_offers[{slot}] = {s_idx} out of range (souls.len() = {})",
                    data.souls.len()
                );
            }
            if seen_offers[..seen_len].contains(&s_idx) {
                anyhow::bail!("duplicate soul offer index {s_idx} in shop_offers");
            }
            seen_offers[seen_len] = s_idx;
            seen_len += 1;

            if !self.soul_eligible(data, s_idx, self.shop_is_lose) {
                anyhow::bail!(
                    "ineligible soul {} in shop_offers[{slot}] (shop_is_lose={})",
                    data.souls[s_idx].soul_id,
                    self.shop_is_lose
                );
            }
        }
        if self.phase == Phase::SoulShop {
            if self.shop_is_lose {
                if self.shop_searches_left != 1 {
                    anyhow::bail!(
                        "Lose SoulShop requires shop_searches_left == 1, got {}",
                        self.shop_searches_left
                    );
                }
                if loss_budget == 0 {
                    anyhow::bail!(
                        "Lose SoulShop requires LP deficit (lp={} == max_lp={})",
                        self.lp,
                        self.max_lp
                    );
                }
                let offered_lose_count = self
                    .shop_offers
                    .iter()
                    .flatten()
                    .filter(|&&s_idx| data.souls[s_idx].appear_on == SoulAppearOn::Lose)
                    .count();
                if owned_lose_count + offered_lose_count > loss_budget {
                    anyhow::bail!(
                        "Lose SoulShop owned ({owned_lose_count}) + offered ({offered_lose_count}) exceeds loss budget {loss_budget}"
                    );
                }
            } else {
                if self.shop_searches_left > data.max_search_count {
                    anyhow::bail!(
                        "Win SoulShop shop_searches_left {} exceeds data.max_search_count {}",
                        self.shop_searches_left,
                        data.max_search_count
                    );
                }
                if self.round >= data.challenge.rounds.len() {
                    anyhow::bail!("Win SoulShop cannot open on final round {}", self.round);
                }
            }
        }
        Ok(())
    }

    pub fn new(data: &GameData, seed: u64) -> Self {
        let lvl = data.player_level(1);
        let max_lp = lvl.lp.clamp(0, 5);
        let mut unlocked_drinks = 0u16;
        for &d_idx in &data.initial_unlocked_drinks {
            debug_assert!(d_idx < NUM_DRINKS);
            unlocked_drinks |= 1u16 << d_idx;
        }
        let mut state = Self {
            rng: Rng::new(seed),
            player_level: lvl.level as usize,
            phase: Phase::BoardReroll,
            round: 1,
            turn_in_round: 0,
            round_elapsed_turns: 0,
            milestone_retry_cleared: false,
            total_battle_xp: 0,
            run_alcohol_consumed: 0,
            passive_alcohol_max_bonus: 0,
            persistent_alcohol_max_bonus: 0,
            passive_hand_limit_bonus: 0,
            base_player_alcohol_max: lvl.alcohol_max.clamp(1, data.max_alcohol_max),
            player_alcohol_max: lvl.alcohol_max.clamp(1, data.max_alcohol_max),
            player_alcohol: 0,
            hand_limit: lvl.hand_limit,
            max_lp,
            lp: max_lp,
            total_busts: 0,
            coins: data.challenge_initial_coins.clamp(0, data.max_coins),
            unlocked_drinks,
            skill_ranks: [0; NUM_ACTIVE_TRICKS],
            owned_unique_souls: 0,
            passive_free_change_bonus: 0,
            next_round_alc_bonus: 0,
            next_round_req_offset: 0,
            next_round_coin_mult: 1.0,
            next_round_free_change: 0,
            next_round_draw_soul: None,
            next_round_draw_count: 0,
            next_round_drink_boosts: [1.0; NUM_DRINKS],
            round_alc_bonus: 0,
            round_femme_penalty: 0,
            round_free_change_bonus: 0,
            round_req_alcohol_offset: 0,
            round_coin_multiplier: 1.0,
            round_drink_boosts: [1.0; NUM_DRINKS],
            fam_alcohol_max: data.challenge_fam_alcohol_max(1),
            fam_alcohol: 0,
            fam_rule_gauge: 0,
            active_fam_rules: 0,
            hand: HandBuf::new(),
            reroll_count: 0,
            free_changes_left: 0,
            glass_drinks: [0; 3],
            glass_intact: [true; 3],
            glass_opened: [false; 3],
            glass_mult: [1; 3],
            belief: BoardBelief::from_dealt([0; 3]),
            double_fist_remaining: 0,
            double_fist_proc_pct: 0,
            first_player_pick: None,
            bell_of_confusion_active: false,
            bell_proc_pct: 0,
            skip_player_pick: false,
            pukey_kiss_active: false,
            pukey_kiss_keep_checks: 0,
            pending_draw_checks: 0,
            pending_doping_casts: [0; 4],
            locked_trick_type: None,
            req_alcohol_addition: 0,
            trick_coin_cost: 0,
            pending_fam_rules: [0; 2],
            pending_fam_rules_len: 0,
            pending_fam_base_cost: 0,
            fam_change_count: 0,
            shop_searches_left: 0,
            shop_is_lose: false,
            shop_offers: [None; 3],
            trip_death_pending: false,
        };
        state.start_new_round(data, 1, None);
        state
    }

    #[inline]
    pub fn is_drink_unlocked(&self, idx: usize) -> bool {
        idx < NUM_DRINKS && (self.unlocked_drinks & (1u16 << idx)) != 0
    }

    #[inline]
    pub fn set_drink_unlocked(&mut self, idx: usize) {
        if idx < NUM_DRINKS {
            self.unlocked_drinks |= 1u16 << idx;
        }
    }

    pub fn unlocked_drinks_array(&self) -> [bool; NUM_DRINKS] {
        let mut out = [false; NUM_DRINKS];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.is_drink_unlocked(i);
        }
        out
    }

    #[inline]
    pub fn owns_soul(&self, idx: usize) -> bool {
        idx < 64 && (self.owned_unique_souls & (1u64 << idx)) != 0
    }

    #[inline]
    pub fn insert_owned_soul(&mut self, idx: usize) {
        debug_assert!(idx < 64);
        if idx < 64 {
            self.owned_unique_souls |= 1u64 << idx;
        }
    }

    #[inline]
    pub fn owned_unique_soul_count(&self) -> usize {
        self.owned_unique_souls.count_ones() as usize
    }

    #[inline]
    pub fn has_active_fam_rule(&self, rule_idx: usize) -> bool {
        rule_idx < NUM_FAM_SKILLS && (self.active_fam_rules & (1u32 << rule_idx)) != 0
    }

    #[inline]
    pub fn add_active_fam_rule(&mut self, rule_idx: usize) {
        if rule_idx < NUM_FAM_SKILLS {
            self.active_fam_rules |= 1u32 << rule_idx;
        }
    }

    #[inline]
    pub fn clear_active_fam_rules(&mut self) {
        self.active_fam_rules = 0;
    }

    pub fn active_fam_rules_vec(&self) -> Vec<usize> {
        (0..NUM_FAM_SKILLS)
            .filter(|&r| self.has_active_fam_rule(r))
            .collect()
    }

    #[inline]
    pub fn pending_fam_rules_slice(&self) -> &[u8] {
        &self.pending_fam_rules[..self.pending_fam_rules_len as usize]
    }

    pub fn set_pending_fam_rules(&mut self, rules: &[usize]) {
        let n = rules.len().min(2);
        for (dst, &rule) in self.pending_fam_rules.iter_mut().zip(rules.iter().take(n)) {
            *dst = rule as u8;
        }
        self.pending_fam_rules_len = n as u8;
    }

    #[inline]
    pub fn clear_pending_fam_rules(&mut self) {
        self.pending_fam_rules_len = 0;
    }

    #[inline]
    pub fn is_board_phase(&self) -> bool {
        matches!(
            self.phase,
            Phase::BoardReroll | Phase::TrickPhase | Phase::SelectGlass
        )
    }

    #[inline]
    pub fn is_terminal(&self) -> bool {
        matches!(self.phase, Phase::Terminal { .. })
    }

    /// Challenge Mode triggers Level-4 milestone bosses on the first attempt whenever
    /// `InternalLevel` steps up (`{9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99}`).
    /// Non-draw battle ends clear this flag so loss retries fall back to the normal table.
    pub fn is_level4_milestone(&self, data: &GameData) -> bool {
        if self.milestone_retry_cleared
            || self.round < 2
            || self.round > data.challenge.rounds.len()
        {
            return false;
        }
        let cur = &data.challenge.rounds[self.round - 1];
        let prev = &data.challenge.rounds[self.round - 2];
        cur.internal_level > prev.internal_level
    }

    pub fn next_round_is_level4_milestone(&self, data: &GameData) -> bool {
        if self.round >= data.challenge.rounds.len() {
            return false;
        }
        let nxt = &data.challenge.rounds[self.round];
        let cur = &data.challenge.rounds[self.round - 1];
        nxt.internal_level > cur.internal_level
    }

    pub fn effective_fam_table_level(&self, data: &GameData) -> usize {
        if self.is_level4_milestone(data) {
            return 4;
        }
        let r = &data.challenge.rounds[(self.round - 1).min(data.challenge.rounds.len() - 1)];
        (r.fam_table_level as usize).clamp(1, 4)
    }

    pub fn next_round_fam_table_level(&self, data: &GameData) -> usize {
        if self.round >= data.challenge.rounds.len() {
            return 0;
        }
        if self.next_round_is_level4_milestone(data) {
            return 4;
        }
        (data.challenge.rounds[self.round].fam_table_level as usize).clamp(1, 4)
    }

    #[inline]
    pub fn unlocked_special_drink_count(&self, data: &GameData) -> i32 {
        (self.unlocked_drinks & data.special_drink_mask).count_ones() as i32
    }

    pub fn next_paid_board_reroll_cost(&self, data: &GameData) -> i32 {
        let r = &data.challenge.rounds[(self.round - 1).min(data.challenge.rounds.len() - 1)];
        let base = if r.reroll_cost_override > 0 {
            r.reroll_cost_override
        } else {
            data.challenge.reroll_cost_base
        };
        let paid_step = (i64::from(self.reroll_count) + 1).max(1);
        let mult = f64::from(self.coin_cost_rule_mult());
        let raw = ((paid_step.saturating_mul(i64::from(base)) as f64) * mult).floor();
        raw.clamp(0.0, i32::MAX as f64) as i32
    }

    pub fn current_board_reroll_cost(&self, data: &GameData) -> i32 {
        if self.free_changes_left > 0 {
            return 0;
        }
        self.next_paid_board_reroll_cost(data)
    }

    #[inline]
    pub fn cool_off_would_self_destruct(&self, data: &GameData) -> bool {
        let eff_rank = self.effective_rank(data, TRICK_COOL_OFF) as usize;
        let max_delta = data.active_tricks[TRICK_COOL_OFF].secondary_value[eff_rank];
        let lvl_max = data.player_level(self.player_level).alcohol_max;
        let pre_femme = (lvl_max
            + self.passive_alcohol_max_bonus
            + self.persistent_alcohol_max_bonus
            + max_delta
            + self.round_alc_bonus)
            .clamp(0, data.max_alcohol_max);
        (pre_femme - self.round_femme_penalty) <= 0
    }

    pub fn recompute_player_alcohol_max(&mut self, data: &GameData) {
        let lvl_max = data.player_level(self.player_level).alcohol_max;
        self.base_player_alcohol_max =
            (lvl_max + self.passive_alcohol_max_bonus + self.persistent_alcohol_max_bonus)
                .clamp(0, data.max_alcohol_max);
        let pre_femme = (lvl_max
            + self.passive_alcohol_max_bonus
            + self.persistent_alcohol_max_bonus
            + self.round_alc_bonus)
            .clamp(0, data.max_alcohol_max);
        self.player_alcohol_max =
            (pre_femme - self.round_femme_penalty).clamp(0, data.max_alcohol_max);
    }

    pub fn current_fam_change_cost(&self) -> i32 {
        let mult = self.coin_cost_rule_mult();
        ((self.pending_fam_base_cost as f32 * mult).floor() as i32).max(0)
    }

    fn coin_cost_rule_mult(&self) -> f32 {
        if self.has_active_fam_rule(FAM_TRIPLE) {
            3.0
        } else if self.has_active_fam_rule(FAM_DOUBLE) {
            2.0
        } else {
            1.0
        }
    }

    pub fn glass_alcohol_rule_mult(&self) -> i32 {
        if self.has_active_fam_rule(FAM_TRIPLE) {
            3
        } else if self.has_active_fam_rule(FAM_DOUBLE) {
            2
        } else {
            1
        }
    }

    pub fn hand_alcohol_offset(&self) -> i32 {
        self.hand.iter().map(|c| c.kind.alcohol_offset()).sum()
    }

    pub fn effective_threshold(&self, data: &GameData, trick_idx: usize, rank: u8) -> i32 {
        let def = &data.active_tricks[trick_idx];
        let base_val = def.rank_required_alcohol[rank as usize];
        // Ver.1.0.2 (`0x4dce9d0`): Blessed Soul (`round_req_alcohol_offset`) applies only to
        // `Fixed` thresholds; `OffsetFromAlcoholMax` (Pukey Kiss) ignores it.
        let req = match def.rank_mode {
            crate::data::RankReqMode::Fixed => {
                base_val + self.req_alcohol_addition + self.round_req_alcohol_offset
            }
            crate::data::RankReqMode::OffsetFromAlcoholMax => {
                (self.player_alcohol_max + base_val).max(0) + self.req_alcohol_addition
            }
        };
        req.max(0)
    }

    pub fn effective_rank(&self, data: &GameData, trick_idx: usize) -> u8 {
        let mut rank = self.skill_ranks[trick_idx].min(3);
        while rank > 0 && self.player_alcohol < self.effective_threshold(data, trick_idx, rank) {
            rank -= 1;
        }
        rank
    }

    pub fn has_usable_active_trick(&self, data: &GameData, trick_idx: usize) -> bool {
        if !data.active_tricks[trick_idx].is_enabled {
            return false;
        }
        if let Some(locked) = self.locked_trick_type
            && locked as usize != trick_idx
        {
            return false;
        }
        if self.coins < self.trick_coin_cost {
            return false;
        }
        if self.player_alcohol < self.effective_threshold(data, trick_idx, 0) {
            return false;
        }

        let target_kind = CardKind::Active(trick_idx as u8);
        let has_unsealed = self.hand.iter().any(|c| c.kind == target_kind && !c.sealed);
        if !has_unsealed {
            return false;
        }
        if data.active_tricks[trick_idx].requires_unopened_glass
            && !(0..3).any(|s| self.glass_intact[s] && !self.glass_opened[s])
        {
            return false;
        }
        if trick_idx == TRICK_DOUBLE_FIST && self.glass_intact.iter().filter(|&&x| x).count() < 2 {
            return false;
        }
        if matches!(
            trick_idx,
            TRICK_DEMONS_BLESSING | TRICK_BREAKTHROUGH | TRICK_HEAVEN_OR_HELL
        ) && !self.glass_intact.iter().any(|&x| x)
        {
            return false;
        }
        true
    }

    pub fn legal_action_mask(&self, data: &GameData, out: &mut [bool]) {
        assert_eq!(out.len(), NUM_ACTIONS);
        out.fill(false);
        match self.phase {
            Phase::BoardReroll => {
                out[0] = true;
                if self.coins >= self.current_board_reroll_cost(data) {
                    out[1] = true;
                }
            }
            Phase::TrickPhase => {
                out[2] = true;
                let can_act = |idx: usize| self.has_usable_active_trick(data, idx);
                if can_act(TRICK_DOUBLE_FIST) {
                    out[Action::UseDoubleFist.to_index()] = true;
                }
                if can_act(TRICK_COOL_OFF) {
                    out[Action::UseCoolOff.to_index()] = true;
                }
                if can_act(TRICK_BELL_OF_CONFUSION) {
                    out[Action::UseBellOfConfusion.to_index()] = true;
                }
                if can_act(TRICK_DOPING) {
                    out[Action::UseDoping.to_index()] = true;
                }
                if can_act(TRICK_PUKEY_KISS) {
                    out[Action::UsePukeyKiss.to_index()] = true;
                }
                if can_act(TRICK_RESETTING_SHOT) {
                    out[Action::UseResettingShot.to_index()] = true;
                }
                if can_act(TRICK_CHECK) {
                    for s in 0..3 {
                        if self.glass_intact[s] && !self.glass_opened[s] {
                            out[Action::UseCheck(s).to_index()] = true;
                        }
                    }
                }
                if can_act(TRICK_DEMONS_BLESSING) {
                    for s in 0..3 {
                        if self.glass_intact[s] {
                            out[Action::UseDemonsBlessing(s).to_index()] = true;
                        }
                    }
                }
                if can_act(TRICK_BREAKTHROUGH) {
                    for s in 0..3 {
                        if self.glass_intact[s] {
                            out[Action::UseBreakthrough(s).to_index()] = true;
                        }
                    }
                }
                if can_act(TRICK_HEAVEN_OR_HELL) {
                    let allow_hell = self.effective_rank(data, TRICK_HEAVEN_OR_HELL) >= 1;
                    for s in 0..3 {
                        if self.glass_intact[s] {
                            out[Action::UseHeavenOrHell {
                                slot: s,
                                want_hell: false,
                            }
                            .to_index()] = true;
                            if allow_hell {
                                out[Action::UseHeavenOrHell {
                                    slot: s,
                                    want_hell: true,
                                }
                                .to_index()] = true;
                            }
                        }
                    }
                }
            }
            Phase::SelectGlass => {
                for s in 0..3 {
                    if self.glass_intact[s] && self.first_player_pick != Some(s) {
                        out[Action::SelectGlass(s).to_index()] = true;
                    }
                }
            }
            Phase::DiscardExcess => {
                for card in &self.hand {
                    out[Action::DiscardCardType(card.kind).to_index()] = true;
                }
            }
            Phase::FamRuleSuggest => {
                out[Action::AcceptFamRule.to_index()] = true;
                if self.coins >= self.current_fam_change_cost() {
                    out[Action::ChangeFamRule.to_index()] = true;
                }
            }
            Phase::SoulShop => {
                out[Action::LeaveSoulShop.to_index()] = true;
                if self.shop_searches_left > 0 {
                    for (k, offer) in self.shop_offers.iter().enumerate() {
                        if let Some(s_idx) = offer
                            && self.coins >= data.souls[*s_idx].required_coin
                        {
                            out[Action::BuySoulOffer(k).to_index()] = true;
                        }
                    }
                }
            }
            Phase::Terminal { .. } => {}
        }
    }

    #[inline]
    pub fn slot_rule_mult(&self, slot: usize) -> i32 {
        if self.belief.overridden[slot].is_some() {
            1
        } else {
            self.glass_alcohol_rule_mult()
        }
    }

    #[inline]
    pub fn apply_player_per_glass_effects(
        &self,
        drink: &crate::data::DrinkDef,
        glass_alc: i32,
    ) -> i32 {
        let mut val = glass_alc.clamp(-99, 99);
        if drink.ignore_per_glass_effects {
            for card in &self.hand {
                let offset = card.kind.alcohol_offset();
                if offset != 0 {
                    let cur = val.clamp(-99, 99);
                    let next = cur + offset;
                    if next > cur {
                        val = next;
                    }
                }
            }
            val.clamp(-99, 99)
        } else {
            let mut has_effect = false;
            for card in &self.hand {
                let offset = card.kind.alcohol_offset();
                if offset != 0 {
                    has_effect = true;
                    val = val.clamp(-99, 99) + offset;
                }
            }
            if has_effect && val < 0 {
                val = 0;
            }
            val.clamp(-99, 99)
        }
    }

    #[inline]
    pub fn preview_fam_drink_delta_at(
        &self,
        drink: &crate::data::DrinkDef,
        rule_mult: i32,
        glass_mult: i32,
        current_fam_alcohol: i32,
    ) -> i32 {
        let base_alc = if drink.alcohol_follows_bartender {
            current_fam_alcohol
        } else {
            drink.alcohol
        };
        base_alc
            .saturating_mul(rule_mult)
            .clamp(-99, 99)
            .saturating_mul(glass_mult)
            .clamp(-99, 99)
    }

    #[inline]
    pub fn preview_fam_drink_delta(
        &self,
        drink: &crate::data::DrinkDef,
        rule_mult: i32,
        glass_mult: i32,
    ) -> i32 {
        self.preview_fam_drink_delta_at(drink, rule_mult, glass_mult, self.fam_alcohol)
    }

    #[inline]
    pub fn preview_fam_drink_effective_delta_opt(
        &self,
        data: &GameData,
        current_fam: i32,
        raw_delta: i32,
        apply_last_call: bool,
    ) -> i32 {
        let mut delta = raw_delta;
        if self.has_active_fam_rule(FAM_DEMONS_DECREE) {
            if delta > 0 {
                delta = -delta.min(current_fam.max(0));
            } else if delta < 0 {
                delta = (-delta).clamp(-99, 99);
            }
        }
        let next = (current_fam + delta).max(0);
        if apply_last_call
            && self.has_active_fam_rule(FAM_LAST_CALL)
            && next >= self.fam_alcohol_max
            && next < self.fam_alcohol_max + data.overkill_alcohol_margin.max(1)
        {
            return (self.fam_alcohol_max - 6).max(0) - current_fam;
        }
        delta
    }

    #[inline]
    pub fn preview_fam_drink_effective_delta(
        &self,
        data: &GameData,
        current_fam: i32,
        raw_delta: i32,
    ) -> i32 {
        self.preview_fam_drink_effective_delta_opt(data, current_fam, raw_delta, true)
    }

    #[inline]
    pub fn preview_fam_after_drink_from(
        &self,
        data: &GameData,
        current_fam: i32,
        delta: i32,
    ) -> i32 {
        let eff_delta = self.preview_fam_drink_effective_delta(data, current_fam, delta);
        (current_fam + eff_delta).max(0)
    }

    fn clear_turn_local_state(&mut self) {
        self.double_fist_remaining = 0;
        self.double_fist_proc_pct = 0;
        self.first_player_pick = None;
        self.bell_of_confusion_active = false;
        self.bell_proc_pct = 0;
        self.skip_player_pick = false;
        self.pukey_kiss_active = false;
        self.pukey_kiss_keep_checks = 0;
        self.pending_draw_checks = 0;
        self.pending_doping_casts = [0; 4];
        self.locked_trick_type = None;
        self.req_alcohol_addition = 0;
        self.trick_coin_cost = 0;
    }

    fn start_new_round(&mut self, data: &GameData, round: usize, mut crn: Option<&mut CrnClock>) {
        if round != self.round {
            self.milestone_retry_cleared = false;
        }
        self.round = round;
        self.turn_in_round = 0;
        self.round_elapsed_turns = 0;
        if let Some(clock) = crn.as_deref_mut() {
            clock.rematch_seq = 0;
            self.rng = Rng::new(crn_subseed(
                clock.seed,
                self.round,
                self.total_busts,
                clock.rematch_seq,
                0,
                0,
                0,
            ));
        }
        self.fam_alcohol_max = data.challenge_fam_alcohol_max(round);

        self.fam_alcohol = 0;
        self.fam_rule_gauge = 0;
        self.clear_active_fam_rules();

        self.player_alcohol = 0;
        self.round_alc_bonus = self.next_round_alc_bonus;
        self.round_femme_penalty = 0;
        self.round_free_change_bonus = self.next_round_free_change;
        self.round_req_alcohol_offset = self.next_round_req_offset;
        self.round_coin_multiplier = self.next_round_coin_mult;
        self.round_drink_boosts = self.next_round_drink_boosts;
        self.next_round_drink_boosts = [1.0; NUM_DRINKS];

        let draw_soul = self.next_round_draw_soul.take();
        let draw_count = self.next_round_draw_count;

        self.next_round_alc_bonus = 0;
        self.next_round_req_offset = 0;
        self.next_round_coin_mult = 1.0;
        self.next_round_free_change = 0;
        self.next_round_draw_count = 0;

        self.recompute_player_alcohol_max(data);
        self.reroll_count = 0;
        self.hand.clear();

        // Initial starting tricks from DT_PlayerLevelStatus::TrickCount
        let lvl = data.player_level(self.player_level);
        let init_count = lvl.trick_count.clamp(0, 5).min(self.hand_limit) as usize;
        for _ in 0..init_count {
            if let Some(trick_idx) = self.draw_random_trick_from_unlocked_base(data) {
                self.hand.push(HandCard {
                    kind: CardKind::Active(trick_idx as u8),
                    remain_turns: -1,
                    sealed: false,
                });
            }
        }
        // Common Blessed Soul extra starting trick(s)
        if let Some(s_idx) = draw_soul {
            let cands = &data.souls[s_idx as usize].next_draw_candidates;
            if !cands.is_empty() {
                for _ in 0..draw_count {
                    if (self.hand.len() as i32) >= self.hand_limit {
                        break;
                    }
                    let w_idx = self.rng.weighted_index(cands.len(), |i| cands[i].1 as f64);
                    self.hand.push(HandCard {
                        kind: CardKind::Active(cands[w_idx].0 as u8),
                        remain_turns: -1,
                        sealed: false,
                    });
                }
            }
        }

        self.setup_turn_board(data, crn);
    }

    fn setup_turn_board(&mut self, data: &GameData, crn: Option<&mut CrnClock>) {
        self.round_elapsed_turns = self
            .round_elapsed_turns
            .max(self.turn_in_round)
            .saturating_add(1);
        self.turn_in_round = self.turn_in_round.saturating_add(1);
        if let Some(clock) = crn {
            self.rng = Rng::new(crn_subseed(
                clock.seed,
                self.round,
                self.total_busts,
                clock.rematch_seq,
                self.turn_in_round,
                2,
                0,
            ));
        }
        let lock = self
            .locked_trick_type
            .filter(|_| self.has_active_fam_rule(FAM_LIMIT));
        self.clear_turn_local_state();
        self.locked_trick_type = lock;
        self.compute_turn_trick_restrictions();
        self.reroll_count = 0;
        let fam_rule_extra_free = i32::from(self.active_fam_rules != 0);
        self.free_changes_left =
            1 + fam_rule_extra_free + self.passive_free_change_bonus + self.round_free_change_bonus;
        self.deal_board(data);
        self.phase = Phase::BoardReroll;
    }

    fn compute_turn_trick_restrictions(&mut self) {
        self.req_alcohol_addition = if self.has_active_fam_rule(FAM_BRAIN_FOG) {
            20
        } else {
            0
        };
        self.trick_coin_cost = if self.has_active_fam_rule(FAM_TRICK_TAX) {
            (100.0 * self.coin_cost_rule_mult()).floor() as i32
        } else {
            0
        };
    }

    fn deal_board(&mut self, data: &GameData) {
        let pat_idx = self.rng.weighted_index(data.deck_patterns.len(), |i| {
            f64::from(data.deck_patterns[i].weight)
        });
        self.deal_board_for_pattern(data, pat_idx);
    }

    fn deal_board_for_pattern(&mut self, data: &GameData, pat_idx: usize) {
        let mut dealt = self.sample_three_drinks_for_pattern(data, pat_idx);
        for d in &mut dealt {
            *d = self.apply_drink_transforms(data, *d);
        }
        self.belief = BoardBelief::from_dealt(dealt);
        self.rng.shuffle(&mut dealt);
        self.glass_drinks = dealt;
        self.glass_intact = [true; 3];
        self.glass_opened = [false; 3];
        self.glass_mult = [1; 3];
    }

    fn sample_three_drinks_for_pattern(&mut self, data: &GameData, pat_idx: usize) -> [u8; 3] {
        let sudden_death = self.has_active_fam_rule(FAM_SUDDEN_DEATH);
        let armageddon = self.has_active_fam_rule(FAM_ARMAGEDDON);
        let pat = &data.deck_patterns[pat_idx];
        let mut out = [0u8; 3];
        let mut k = 0usize;
        for _ in 0..pat.strong_count {
            if k < 3 {
                out[k] = self.sample_single_drink(data, true, sudden_death, armageddon);
                k += 1;
            }
        }
        for _ in 0..pat.weak_count {
            if k < 3 {
                out[k] = if sudden_death {
                    self.sample_single_drink(data, true, true, armageddon)
                } else {
                    self.sample_single_drink(data, false, false, armageddon)
                };
                k += 1;
            }
        }
        while k < 3 {
            let is_strong = sudden_death || self.rng.gen_range(2) == 0;
            out[k] = self.sample_single_drink(data, is_strong, sudden_death, armageddon);
            k += 1;
        }
        out
    }

    fn sample_single_drink(
        &mut self,
        data: &GameData,
        is_strong: bool,
        sudden_death: bool,
        armageddon: bool,
    ) -> u8 {
        if armageddon {
            return if is_strong {
                data.hellspirytus_idx as u8
            } else {
                data.water_idx as u8
            };
        }

        let water_chaser = self.has_active_fam_rule(FAM_WATER_CHASER);
        let mut base_candidates = [0u8; 4];
        let mut base_len = 0usize;
        let mut special_candidates = [(0u8, 0.0f64); 8];
        let mut special_len = 0usize;
        for (idx, d) in data.drinks.iter().enumerate() {
            if !d.is_enabled {
                continue;
            }
            let temp_drawable = (sudden_death && idx == data.hellspirytus_idx)
                || (water_chaser && idx == data.water_idx);
            if !temp_drawable && (d.draw_only_by_transform || !self.is_drink_unlocked(idx)) {
                continue;
            }
            if sudden_death {
                if !matches!(d.alcohol, 5 | 9) {
                    continue;
                }
            } else if d.is_strong() != is_strong {
                continue;
            }
            if d.is_special {
                let boost = f64::from(self.round_drink_boosts[idx]);
                let tier_weight = f64::from(if is_strong {
                    data.strong_special_drink_weight
                } else {
                    data.weak_special_drink_weight
                });
                if special_len < special_candidates.len() {
                    special_candidates[special_len] = (idx as u8, tier_weight * boost);
                    special_len += 1;
                }
            } else if base_len < base_candidates.len() {
                base_candidates[base_len] = idx as u8;
                base_len += 1;
            }
        }

        let n_sp = special_len as i32;
        if special_len == 0 || base_len == 0 {
            if base_len > 0 {
                return base_candidates[self.rng.gen_range(base_len)];
            }
            if special_len > 0 {
                let pick = self
                    .rng
                    .weighted_index(special_len, |i| special_candidates[i].1);
                return special_candidates[pick].0;
            }
            return if is_strong { 1 } else { 0 };
        }

        let base_rate = f64::from(
            (100 - n_sp * data.special_drink_rate_per_kind)
                .min(100)
                .max(data.base_drink_min_rate),
        );
        let special_sum: f64 = special_candidates[..special_len]
            .iter()
            .filter_map(|&(_, w)| (w.is_finite() && w > 0.0).then_some(w))
            .sum();
        let total = base_rate + special_sum;
        if f64::from(self.rng.next_f32()) * total < base_rate {
            base_candidates[self.rng.gen_range(base_len)]
        } else {
            let pick = self
                .rng
                .weighted_index(special_len, |i| special_candidates[i].1);
            special_candidates[pick].0
        }
    }

    fn apply_drink_transforms(&mut self, data: &GameData, drink_idx: u8) -> u8 {
        let d = data.drink(drink_idx as usize);

        // Active Fam rule transform overrides evaluated before MainGameRule rules.
        if self.has_active_fam_rule(FAM_ARMAGEDDON) {
            return if d.is_strong() {
                data.hellspirytus_idx as u8
            } else {
                data.water_idx as u8
            };
        }
        if self.has_active_fam_rule(FAM_ASTAQUILA) && d.id == 20 {
            return data.astaquila_idx as u8;
        }
        if self.has_active_fam_rule(FAM_HELLSPIRYTUS)
            && ((d.id == 10 && self.rng.chance_percent(100))
                || (d.is_strong() && self.rng.chance_percent(20)))
        {
            return data.hellspirytus_idx as u8;
        }
        if self.has_active_fam_rule(FAM_WATER_CHASER) && self.rng.chance_percent(30) {
            return data.water_idx as u8;
        }

        for rule in &data.transform_rules {
            if let Some(src) = rule.source_drink_idx
                && src != drink_idx as usize
            {
                continue;
            }
            if rule.require_target_unlocked && !self.is_drink_unlocked(rule.target_drink_idx) {
                continue;
            }
            if self.rng.chance_percent(rule.rate) {
                return rule.target_drink_idx as u8;
            }
        }
        drink_idx
    }

    fn draw_random_trick_from_unlocked_base(&mut self, data: &GameData) -> Option<usize> {
        let mut pool = [(0usize, 0i32); 16];
        let mut pool_len = 0usize;
        for idx in 0..NUM_DRINKS {
            let d = data.drink(idx);
            if self.is_drink_unlocked(idx) && !d.is_special && !d.draw_only_by_transform {
                for &entry in &d.additional_skills {
                    if pool_len < pool.len() {
                        pool[pool_len] = entry;
                        pool_len += 1;
                    }
                }
            }
        }
        if pool_len == 0 {
            return Some(TRICK_CHECK);
        }
        let pick = self.rng.weighted_index(pool_len, |i| {
            let (sk, base_w) = pool[i];
            let count = self
                .hand
                .iter()
                .filter(|c| c.kind == CardKind::Active(sk as u8))
                .count() as i32;
            let decay = data.active_tricks[sk].hand_count_draw_decay.clamp(0.0, 1.0);
            f64::from(base_w) * f64::from(decay).powi(count)
        });
        Some(pool[pick].0)
    }

    fn draw_random_active_from_pool(&mut self, data: &GameData) -> usize {
        let mut pool = [0usize; NUM_ACTIVE_TRICKS];
        pool[0] = TRICK_CHECK;
        pool[1] = TRICK_DOUBLE_FIST;
        pool[2] = TRICK_COOL_OFF;
        let mut pool_len = 3usize;
        let sudden_death = self.has_active_fam_rule(FAM_SUDDEN_DEATH);
        for (idx, d) in data.drinks.iter().enumerate() {
            if self.is_drink_unlocked(idx)
                && (!sudden_death || matches!(d.alcohol, 5 | 9))
                && let Some(sp) = d.additional_special_skill
                && !pool[..pool_len].contains(&sp)
                && pool_len < pool.len()
            {
                pool[pool_len] = sp;
                pool_len += 1;
            }
        }
        pool[self.rng.gen_range(pool_len)]
    }

    pub fn step(&mut self, data: &GameData, action_idx: usize) -> StepResult {
        self.step_inner(data, action_idx, None)
    }

    pub fn step_crn(
        &mut self,
        data: &GameData,
        action_idx: usize,
        crn: &mut CrnClock,
    ) -> StepResult {
        self.step_inner(data, action_idx, Some(crn))
    }

    fn step_inner(
        &mut self,
        data: &GameData,
        action_idx: usize,
        crn: Option<&mut CrnClock>,
    ) -> StepResult {
        if self.is_terminal() {
            return StepResult {
                reward: 0.0,
                done: true,
                cleared: matches!(self.phase, Phase::Terminal { cleared: true }),
                round_reached: self.round,
                round_advanced: false,
                round_cleared: false,
                player_busted: false,
            };
        }

        let prev_round = self.round;
        let prev_phase = self.phase;
        let prev_busts = self.total_busts;

        let action = Action::from_index(action_idx).expect("invalid action index");
        self.apply_action(data, action, crn);

        let cleared = matches!(self.phase, Phase::Terminal { cleared: true });
        let player_busted = self.total_busts > prev_busts;
        let won_entering_shop =
            !self.shop_is_lose && self.phase == Phase::SoulShop && prev_phase != Phase::SoulShop;
        let won_skipping_shop = self.round > prev_round && prev_phase != Phase::SoulShop;
        let round_cleared = cleared || won_entering_shop || won_skipping_shop;
        let round_advanced = self.round > prev_round || cleared;

        let reward = if round_cleared { 1.0 } else { 0.0 };

        StepResult {
            reward,
            done: self.is_terminal(),
            cleared,
            round_reached: self.round,
            round_advanced,
            round_cleared,
            player_busted,
        }
    }

    pub fn scaled_coin_gain(&self, base: i32) -> i32 {
        let mult = self.round_coin_multiplier as f64 * self.coin_cost_rule_mult() as f64;
        (base.max(0) as f64 * mult).floor() as i32
    }

    /// Computes the CalcDrinkDeckBonus payout for accepting the board.
    pub fn calc_board_accept_bonus(&self, data: &GameData) -> i32 {
        let rule_mult = self.glass_alcohol_rule_mult();
        let mut subtotal = 0;
        let [a, b, c] = self.glass_drinks.map(|idx| {
            let d = data.drink(idx as usize);
            let alc = self.preview_fam_drink_delta(d, rule_mult, 1);
            subtotal += alc + 5 * i32::from(d.is_special);
            alc
        });
        let matched = if a == b && b == c {
            subtotal * 2
        } else if a == b || b == c || a == c {
            (subtotal as f64 * 1.5) as i32
        } else {
            subtotal
        };
        self.scaled_coin_gain(matched)
    }

    fn apply_action(&mut self, data: &GameData, action: Action, crn: Option<&mut CrnClock>) {
        match (self.phase, action) {
            (Phase::BoardReroll, Action::AcceptBoard) => {
                self.coins =
                    (self.coins + self.calc_board_accept_bonus(data)).clamp(0, data.max_coins);
                self.phase = Phase::TrickPhase;
            }
            (Phase::BoardReroll, Action::RerollBoard) => {
                let cost = self.current_board_reroll_cost(data);
                self.coins = (self.coins - cost).max(0);
                if self.free_changes_left > 0 {
                    self.free_changes_left -= 1;
                } else {
                    self.reroll_count += 1;
                }
                self.deal_board(data);
            }
            (Phase::TrickPhase, Action::EndTrickPhase) => {
                self.phase = Phase::SelectGlass;
            }
            (Phase::TrickPhase, act) => {
                self.apply_trick_action(data, act, crn);
            }
            (Phase::SelectGlass, Action::SelectGlass(slot)) => {
                if self.double_fist_remaining == 2 {
                    self.double_fist_remaining = 1;
                    self.first_player_pick = Some(slot);
                } else if let Some(first) = self.first_player_pick.take() {
                    let picks = [first, slot];
                    self.resolve_cheer_and_advance(data, &picks, crn);
                } else {
                    let picks = [slot];
                    self.resolve_cheer_and_advance(data, &picks, crn);
                }
            }
            // Intentionally groups discards by CardKind to preserve the fixed NUM_ACTIONS = 48
            // action space; Bad Buzz 202..=204 never spawn in Ver.1.0.2 Challenge Mode.
            (Phase::DiscardExcess, Action::DiscardCardType(kind)) => {
                if let Some(pos) = self.hand.iter().position(|c| c.kind == kind) {
                    self.hand.remove(pos);
                    let gain = self.scaled_coin_gain(data.hand_discard_coin_per_card);
                    self.coins = self.coins.saturating_add(gain).clamp(0, data.max_coins);
                }
                if self.hand.len() <= self.hand_limit as usize {
                    self.after_draw_card_phase(data, crn);
                }
            }
            (Phase::FamRuleSuggest, Action::AcceptFamRule) => {
                self.activate_pending_fam_rules(data);
                self.pending_fam_base_cost = 0;
                self.fam_change_count = 0;
                self.setup_turn_board(data, crn);
            }
            (Phase::FamRuleSuggest, Action::ChangeFamRule) => {
                let cost = self.current_fam_change_cost();
                self.coins = (self.coins - cost).max(0);
                self.fam_change_count = self.fam_change_count.saturating_add(1);
                let force_combo = self.pending_fam_rules_len == 2;
                self.roll_fam_suggestion(data, force_combo, crn);
            }
            (Phase::SoulShop, Action::BuySoulOffer(k)) => {
                if let Some(soul_idx) = self.shop_offers[k].take() {
                    let cost = data.souls[soul_idx].required_coin;
                    self.coins = (self.coins - cost).max(0);
                    self.apply_bought_soul(data, soul_idx);
                    if self.shop_offers.iter().all(Option::is_none) {
                        self.finish_shop_phase(data, crn);
                    }
                }
            }
            (Phase::SoulShop, Action::LeaveSoulShop) => {
                self.finish_shop_phase(data, crn);
            }
            other => panic!("Illegal action {:?} in phase {:?}", other.1, other.0),
        }
    }

    fn consume_active_card(&mut self, trick_idx: usize) {
        self.coins = (self.coins - self.trick_coin_cost).max(0);

        let target = CardKind::Active(trick_idx as u8);
        if let Some(pos) = self.hand.iter().position(|c| c.kind == target && !c.sealed) {
            self.hand.remove(pos);
        }
    }

    fn apply_trick_action(&mut self, data: &GameData, action: Action, crn: Option<&mut CrnClock>) {
        let trick_idx = match action {
            Action::UseDoubleFist => TRICK_DOUBLE_FIST,
            Action::UseCoolOff => TRICK_COOL_OFF,
            Action::UseBellOfConfusion => TRICK_BELL_OF_CONFUSION,
            Action::UseDoping => TRICK_DOPING,
            Action::UsePukeyKiss => TRICK_PUKEY_KISS,
            Action::UseResettingShot => TRICK_RESETTING_SHOT,
            Action::UseCheck(_) => TRICK_CHECK,
            Action::UseDemonsBlessing(_) => TRICK_DEMONS_BLESSING,
            Action::UseBreakthrough(_) => TRICK_BREAKTHROUGH,
            Action::UseHeavenOrHell { .. } => TRICK_HEAVEN_OR_HELL,
            _ => unreachable!(),
        };
        let eff_rank = self.effective_rank(data, trick_idx) as usize;
        let def = &data.active_tricks[trick_idx];
        self.consume_active_card(trick_idx);

        match action {
            Action::UseCheck(slot) => {
                let d_idx = self.glass_drinks[slot];
                self.glass_opened[slot] = true;
                self.belief.observe_original_slot(slot, d_idx);
                let extra_pct = def.proc_percent[eff_rank];
                if extra_pct > 0 && self.rng.chance_percent(extra_pct) {
                    let mut unopened = [0usize; 2];
                    let mut unopened_len = 0usize;
                    for s in 0..3 {
                        if s != slot && self.glass_intact[s] && !self.glass_opened[s] {
                            unopened[unopened_len] = s;
                            unopened_len += 1;
                        }
                    }
                    if unopened_len > 0 {
                        let pick = unopened[self.rng.gen_range(unopened_len)];
                        let od = self.glass_drinks[pick];
                        self.glass_opened[pick] = true;
                        self.belief.observe_original_slot(pick, od);
                    }
                }
            }
            Action::UseDoubleFist => {
                self.double_fist_remaining = 2;
                self.double_fist_proc_pct = def.proc_percent[eff_rank].clamp(0, 100) as u8;
                self.phase = Phase::SelectGlass;
            }
            Action::UseCoolOff => {
                let alc_delta = def.primary_value[eff_rank];
                let max_delta = def.secondary_value[eff_rank];
                self.player_alcohol = (self.player_alcohol + alc_delta).max(0);
                self.persistent_alcohol_max_bonus += max_delta;
                self.recompute_player_alcohol_max(data);
                if self.player_alcohol_max <= 0 {
                    // END06 self-destruct ignores remaining LP.
                    self.total_busts = self.total_busts.saturating_add(1);
                    self.clear_turn_local_state();
                    self.trip_death_pending = false;
                    self.phase = Phase::Terminal { cleared: false };
                    return;
                }
                if self.player_alcohol >= self.player_alcohol_max {
                    self.handle_player_bust(data, crn);
                }
            }
            Action::UseDemonsBlessing(slot) => {
                let mult = def.primary_value[eff_rank].max(2);
                self.glass_mult[slot] = self.glass_mult[slot].saturating_mul(mult).min(1_000_000);
                if !self.glass_opened[slot] {
                    self.glass_opened[slot] = true;
                    if self.belief.overridden[slot].is_none() {
                        self.belief
                            .observe_original_slot(slot, self.glass_drinks[slot]);
                    }
                }
            }
            Action::UseBellOfConfusion => {
                self.bell_of_confusion_active = true;
                self.bell_proc_pct = def.proc_percent[eff_rank].clamp(0, 100) as u8;
                self.phase = Phase::SelectGlass;
            }
            Action::UseBreakthrough(slot) => {
                self.glass_intact[slot] = false;
                self.skip_player_pick = true;
                let pct = def.proc_percent[eff_rank];
                let count = def.secondary_value[eff_rank];
                if count > 0 && self.rng.chance_percent(pct) {
                    self.pending_draw_checks += count;
                }
                self.resolve_cheer_and_advance(data, &[], crn);
            }
            Action::UseDoping => {
                let lvl_idx = eff_rank.min(3);
                self.pending_doping_casts[lvl_idx] =
                    self.pending_doping_casts[lvl_idx].saturating_add(1);
            }
            Action::UseHeavenOrHell { slot, want_hell } => {
                let hit = self.rng.chance_f32(data.hoh_hit_prob[eff_rank]);
                let new_drink = if hit == want_hell {
                    data.hellspirytus_idx as u8
                } else {
                    data.water_idx as u8
                };
                self.glass_drinks[slot] = new_drink;
                self.glass_opened[slot] = true;
                self.glass_mult[slot] = 1;
                self.belief.set_override(slot, new_drink);
            }
            Action::UsePukeyKiss => {
                self.pukey_kiss_active = true;
                self.pukey_kiss_keep_checks = def.secondary_value[eff_rank];
                self.phase = Phase::SelectGlass;
            }
            Action::UseResettingShot => {
                let lock = self
                    .has_active_fam_rule(FAM_LIMIT)
                    .then(|| self.locked_trick_type.unwrap_or(TRICK_RESETTING_SHOT as u8));
                if lock.is_some() {
                    self.locked_trick_type = lock;
                }
                for i in 0..self.hand.len() {
                    if matches!(self.hand[i].kind, CardKind::Active(_)) {
                        let new_sk = self.draw_random_active_from_pool(data);
                        self.hand[i] = HandCard {
                            kind: CardKind::Active(new_sk as u8),
                            remain_turns: -1,
                            sealed: lock.is_some_and(|l| l as usize != new_sk),
                        };
                    }
                }
                let pct = def.proc_percent[eff_rank];
                let count = def.secondary_value[eff_rank];
                for _ in 0..count {
                    if self.rng.chance_percent(pct) {
                        self.hand.push(HandCard {
                            kind: CardKind::Active(TRICK_CHECK as u8),
                            remain_turns: -1,
                            sealed: lock.is_some_and(|l| l as usize != TRICK_CHECK),
                        });
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    fn resolve_cheer_and_advance(
        &mut self,
        data: &GameData,
        player_picks: &[usize],
        crn: Option<&mut CrnClock>,
    ) {
        // Uniform random Fam glass selection over remaining intact slots.
        let mut pool = [0usize; 3];
        let mut pool_len = 0usize;
        for (s, &intact) in self.glass_intact.iter().enumerate() {
            if intact && !player_picks.contains(&s) {
                pool[pool_len] = s;
                pool_len += 1;
            }
        }
        let bell_two = self.bell_of_confusion_active
            && self.bell_proc_pct > 0
            && self.rng.chance_percent(self.bell_proc_pct as i32);
        let fam_count = if bell_two {
            2.min(pool_len)
        } else {
            1.min(pool_len)
        };
        let mut fam_picks = [0usize; 2];
        let mut fam_len = 0usize;
        for _ in 0..fam_count {
            if pool_len == 0 {
                break;
            }
            let r = self.rng.gen_range(pool_len);
            fam_picks[fam_len] = pool[r];
            fam_len += 1;
            pool[r] = pool[pool_len - 1];
            pool_len -= 1;
        }

        let double_fist_halve = self.double_fist_proc_pct > 0
            && self.rng.chance_percent(self.double_fist_proc_pct as i32);
        self.apply_cheer_outcomes_inner(
            data,
            &fam_picks[..fam_len],
            player_picks,
            double_fist_halve,
            false,
            crn,
        );
    }

    /// Deterministic outcome resolver helper for unit tests.
    #[cfg(test)]
    fn apply_cheer_outcomes(
        &mut self,
        data: &GameData,
        fam_picks: &[usize],
        player_picks: &[usize],
        double_fist_halve: bool,
    ) {
        self.apply_cheer_outcomes_inner(
            data,
            fam_picks,
            player_picks,
            double_fist_halve,
            false,
            None,
        );
    }

    fn apply_cheer_outcomes_inner(
        &mut self,
        data: &GameData,
        fam_picks: &[usize],
        player_picks: &[usize],
        double_fist_halve: bool,
        defer_empty_lose_trip: bool,
        crn: Option<&mut CrnClock>,
    ) {
        let rule_mult = self.glass_alcohol_rule_mult();
        let fam_alc_start = self.fam_alcohol;
        // Ver.1.0.2 (`0x4da9dea`, `0x4daa37f`, `0x4dab980`): when Pukey Kiss is active alongside
        // Last Call, defer OverkillOnly and bust checks until after the redirected delta lands.
        let defer_last_call = self.pukey_kiss_active && self.has_active_fam_rule(FAM_LAST_CALL);

        // 1. Bartender drinks first (`GA_MainGameState_Cheer` order).
        let mut fam_turn_raw = 0i32;
        for &slot in fam_picks {
            let d = data.drink(self.glass_drinks[slot] as usize);
            fam_turn_raw += self.preview_fam_drink_delta_at(
                d,
                self.slot_rule_mult(slot),
                self.glass_mult[slot],
                fam_alc_start,
            );
        }
        let (fam_turn_alc_delta, mut fam_busted) = if !fam_picks.is_empty() {
            let eff_delta = self.preview_fam_drink_effective_delta_opt(
                data,
                self.fam_alcohol,
                fam_turn_raw,
                !defer_last_call,
            );
            let next_fam = (self.fam_alcohol + eff_delta).max(0);
            self.fam_alcohol = next_fam;
            self.fam_rule_gauge += fam_picks.len() as i32 * rule_mult;
            (
                eff_delta,
                !defer_last_call && next_fam >= self.fam_alcohol_max,
            )
        } else {
            (0, false)
        };

        // 2. Player always calls Drink second (even with 0 glasses on Breakthrough) so Femme's
        //    Blessing still receives the PlayerTurnAlc=0 event (`0x4da9b9e`, `0x4dd5718`).
        let mut player_drank = [0usize; 2];
        let mut drank_len = 0usize;
        let mut player_turn_sum = 0i32;
        for &slot in player_picks {
            let d = data.drink(self.glass_drinks[slot] as usize);
            let raw_glass = self.preview_fam_drink_delta_at(
                d,
                self.slot_rule_mult(slot),
                self.glass_mult[slot],
                fam_alc_start,
            );
            player_turn_sum += self.apply_player_per_glass_effects(d, raw_glass);
            if drank_len < player_drank.len() {
                player_drank[drank_len] = self.glass_drinks[slot] as usize;
                drank_len += 1;
            }
        }
        let player_drank_drinks = &player_drank[..drank_len];
        let mut delta = player_turn_sum;
        if double_fist_halve && delta > 0 {
            delta /= 2;
        }
        let player_turn_alc_delta;
        let mut player_busted = false;
        if self.pukey_kiss_active {
            player_turn_alc_delta = 0;
            let shifted = delta.max(0);
            let eff_shifted =
                self.preview_fam_drink_effective_delta_opt(data, self.fam_alcohol, shifted, true);
            let next_fam = (self.fam_alcohol + eff_shifted).max(0);
            self.fam_alcohol = next_fam;
            fam_busted |= next_fam >= self.fam_alcohol_max;
        } else {
            player_turn_alc_delta = delta;
            if delta > 0 {
                self.run_alcohol_consumed = self.run_alcohol_consumed.saturating_add(delta);
            }
            self.player_alcohol = (self.player_alcohol + delta).max(0);
            player_busted = self.player_alcohol >= self.player_alcohol_max;
        }

        // Tick existing passive BuffDebuff card lifetimes during Drink post-processing before
        // bust checks (`0x4dabc10`), so BustBoth draw rematches do not extend 1-turn cards.
        self.hand.retain_mut(|c| {
            if c.remain_turns > 0 {
                c.remain_turns -= 1;
                c.remain_turns > 0
            } else {
                true
            }
        });

        // 3. Femme's Blessing (-10 Player MaxAlcohol unless PlayerTurnAlc > FamTurnAlc, whenever Fam drank).
        if self.has_active_fam_rule(FAM_FEMMES_BLESSING)
            && !fam_picks.is_empty()
            && player_turn_alc_delta <= fam_turn_alc_delta
        {
            self.round_femme_penalty += FEMME_BLESSING_MAX_PENALTY;
            self.recompute_player_alcohol_max(data);
            if self.player_alcohol >= self.player_alcohol_max {
                player_busted = true;
            }
        }

        // 4. Switch on bust outcomes (`BustBartender` / `BustPlayer` / `BustBoth` / `DrawCard`).
        match (fam_busted, player_busted) {
            (true, false) => {
                self.handle_fam_bust(data, crn);
            }
            (false, true) => {
                self.handle_player_bust_inner(data, defer_empty_lose_trip, crn);
            }
            (true, true) => {
                self.handle_both_bust(data, crn);
            }
            (false, false) => {
                self.resolve_draw_card(data, player_drank_drinks, crn);
            }
        }
    }

    fn resolve_draw_card(
        &mut self,
        data: &GameData,
        player_drank_drinks: &[usize],
        crn: Option<&mut CrnClock>,
    ) {
        // Clear end-of-turn temporary seals (passive lifetimes already ticked in Drink post-step).
        for c in &mut self.hand {
            c.sealed = false;
        }

        // Pukey Kiss replaces the hand and clears queued DrawCardEffects (including Doping).
        if self.pukey_kiss_active {
            self.hand.clear();
            for _ in 0..self.pukey_kiss_keep_checks.max(0) {
                self.hand.push(HandCard {
                    kind: CardKind::Active(TRICK_CHECK as u8),
                    remain_turns: -1,
                    sealed: false,
                });
            }
        } else {
            // Snapshot pre-draw active card counts so Double-Fist's 2nd draw uses the same decay.
            let mut pre_draw_counts = [0i32; NUM_ACTIVE_TRICKS];
            for c in &self.hand {
                if let CardKind::Active(sk) = c.kind {
                    pre_draw_counts[sk as usize] += 1;
                }
            }
            let mut drawn = [0u8; 4];
            let mut drawn_len = 0usize;
            for &d_idx in player_drank_drinks {
                let d = data.drink(d_idx);
                if !d.additional_skills.is_empty() {
                    let pick = self.rng.weighted_index(d.additional_skills.len(), |i| {
                        let (sk, base_w) = d.additional_skills[i];
                        let count = pre_draw_counts[sk];
                        let decay = data.active_tricks[sk].hand_count_draw_decay.clamp(0.0, 1.0);
                        f64::from(base_w) * f64::from(decay).powi(count)
                    });
                    if drawn_len < drawn.len() {
                        drawn[drawn_len] = d.additional_skills[pick].0 as u8;
                        drawn_len += 1;
                    }
                }
                if let Some(sp) = d.additional_special_skill
                    && drawn_len < drawn.len()
                {
                    drawn[drawn_len] = sp as u8;
                    drawn_len += 1;
                }
            }
            for &sk in &drawn[..drawn_len] {
                self.hand.push(HandCard {
                    kind: CardKind::Active(sk),
                    remain_turns: -1,
                    sealed: false,
                });
            }
            for _ in 0..self.pending_draw_checks {
                self.hand.push(HandCard {
                    kind: CardKind::Active(TRICK_CHECK as u8),
                    remain_turns: -1,
                    sealed: false,
                });
            }
            let drank_count = player_drank_drinks.len() as u8;
            for (lvl_idx, &casts) in self.pending_doping_casts.iter().enumerate() {
                let lvl = (lvl_idx as u8) + 1;
                for _ in 0..casts.saturating_mul(drank_count) {
                    self.hand.push(HandCard {
                        kind: CardKind::DemonsLiver(lvl),
                        remain_turns: 2,
                        sealed: false,
                    });
                }
            }
        }

        self.clear_turn_local_state();

        self.clear_active_fam_rules();
        if self.hand.len() > self.hand_limit as usize {
            self.phase = Phase::DiscardExcess;
        } else {
            self.after_draw_card_phase(data, crn);
        }
    }

    fn after_draw_card_phase(&mut self, data: &GameData, mut crn: Option<&mut CrnClock>) {
        self.clear_active_fam_rules();
        if self.fam_rule_gauge >= data.fam_rule_gauge_max {
            self.fam_rule_gauge -= data.fam_rule_gauge_max;

            self.fam_change_count = 0;
            self.roll_fam_suggestion(data, false, crn.as_deref_mut());
            if self.pending_fam_rules_len > 0 {
                self.phase = Phase::FamRuleSuggest;
                return;
            }
        }
        self.setup_turn_board(data, crn);
    }

    fn fam_rule_eligible(&self, data: &GameData, skill_idx: usize) -> bool {
        let def = &data.fam_skills[skill_idx];
        if !def.is_enabled {
            return false;
        }
        if !data.hard_fam_ignores_alcohol_cond(skill_idx)
            && self.fam_alcohol * 100 < def.req_fam_alcohol_pct * self.fam_alcohol_max
        {
            return false;
        }
        if self.unlocked_special_drink_count(data) < def.req_unlocked_special_count {
            return false;
        }
        for &d in &def.req_unlocked_drinks {
            if !self.is_drink_unlocked(d) {
                return false;
            }
        }
        true
    }

    fn collect_eligible_fam_singles(
        &self,
        data: &GameData,
        fam_alc: i32,
        fam_max: i32,
        table: &crate::data::FamTableDef,
    ) -> Vec<(usize, i32, f64)> {
        let mut raw = Vec::with_capacity(table.skills.len());
        for s in &table.skills {
            let base_w = eval_fam_weight(fam_alc, fam_max, s.weight, s.scaling).max(0.0);
            if base_w > 0.0 && self.fam_rule_eligible(data, s.skill_idx) {
                let mod_w = (base_w * data.hard_fam_single_weight_mult(s.skill_idx)).max(0.0);
                raw.push(((s.skill_idx, s.change_cost), base_w, mod_w));
            }
        }
        select_fam_weights(raw)
            .into_iter()
            .map(|((skill_idx, change_cost), weight)| (skill_idx, change_cost, weight))
            .collect()
    }

    fn collect_eligible_fam_combos(
        &self,
        data: &GameData,
        fam_alc: i32,
        fam_max: i32,
        table: &crate::data::FamTableDef,
        singles: &[(usize, i32, f64)],
    ) -> Vec<(usize, f64)> {
        let mut present_mask = 0u32;
        for &(skill_idx, _, _) in singles {
            present_mask |= 1u32 << skill_idx;
        }
        let mut has_compat_pair = false;
        'compat: for a in 0..NUM_FAM_SKILLS {
            if (present_mask & (1u32 << a)) == 0 {
                continue;
            }
            for b in (a + 1)..NUM_FAM_SKILLS {
                if (present_mask & (1u32 << b)) != 0 && fam_rules_compatible(a, b) {
                    has_compat_pair = true;
                    break 'compat;
                }
            }
        }
        let mut raw = Vec::with_capacity(table.combos.len());
        for (c_idx, c) in table.combos.iter().enumerate() {
            let base_w = eval_fam_weight(fam_alc, fam_max, c.weight, c.scaling).max(0.0);
            if base_w <= 0.0 {
                continue;
            }
            let (valid, mult) = if c.random_pair {
                (has_compat_pair, 1.0)
            } else if let (Some(a), Some(b)) = (c.skill_a, c.skill_b) {
                (
                    fam_rules_compatible(a, b)
                        && self.fam_rule_eligible(data, a)
                        && self.fam_rule_eligible(data, b),
                    data.hard_fam_combo_weight_mult(a, b),
                )
            } else {
                (false, 1.0)
            };
            if valid {
                let mod_w = (base_w * mult).max(0.0);
                raw.push((c_idx, base_w, mod_w));
            }
        }
        select_fam_weights(raw)
    }

    fn roll_fam_suggestion(
        &mut self,
        data: &GameData,
        force_combo: bool,
        crn: Option<&mut CrnClock>,
    ) {
        if let Some(clock) = crn {
            self.rng = Rng::new(crn_subseed(
                clock.seed,
                self.round,
                self.total_busts,
                clock.rematch_seq,
                self.turn_in_round,
                3,
                self.fam_change_count as u64,
            ));
        }
        let fam_alc = self.fam_alcohol;
        let fam_max = self.fam_alcohol_max;
        self.clear_pending_fam_rules();
        let table = &data.fam_tables[self.effective_fam_table_level(data) - 1];
        let p_combo = fam_combo_entry_prob(table, fam_alc, fam_max, force_combo);

        let singles = self.collect_eligible_fam_singles(data, fam_alc, fam_max, table);

        if p_combo > 0.0 && self.rng.chance_f64(p_combo) {
            let mut valid_combos =
                self.collect_eligible_fam_combos(data, fam_alc, fam_max, table, &singles);
            while !valid_combos.is_empty() {
                let pick = self
                    .rng
                    .weighted_index(valid_combos.len(), |i| valid_combos[i].1);
                let c = &table.combos[valid_combos[pick].0];
                if !c.random_pair {
                    self.set_pending_fam_rules(&[c.skill_a.unwrap(), c.skill_b.unwrap()]);
                    self.pending_fam_base_cost = c.change_cost;
                    return;
                }
                if let Some((pair, cost)) =
                    sample_fam_pair(&mut self.rng, &singles, table.random_pair_cost_pct)
                {
                    self.set_pending_fam_rules(&pair);
                    self.pending_fam_base_cost = cost;
                    return;
                }
                if force_combo {
                    valid_combos.retain(|&(idx, _)| !table.combos[idx].random_pair);
                } else {
                    break;
                }
            }
        }

        if !singles.is_empty() {
            let (id, cost, _) = singles[self.rng.weighted_index(singles.len(), |i| singles[i].2)];
            self.set_pending_fam_rules(&[id]);
            self.pending_fam_base_cost = cost;
        }
    }

    fn activate_pending_fam_rules(&mut self, data: &GameData) {
        self.clear_active_fam_rules();
        let len = self.pending_fam_rules_len as usize;
        let rules = self.pending_fam_rules;
        self.clear_pending_fam_rules();
        for &r in &rules[..len] {
            self.add_active_fam_rule(r as usize);
        }
        self.compute_turn_trick_restrictions();
        for &r in &rules[..len] {
            match r as usize {
                FAM_ASTAQUILA => {
                    self.fam_alcohol /= 2;
                }
                FAM_CHAOS_TRICK => {
                    // Replace active trick cards with random enabled base/unlocked tricks.
                    for i in 0..self.hand.len() {
                        if matches!(self.hand[i].kind, CardKind::Active(_)) {
                            let new_idx = self.draw_random_active_from_pool(data);
                            self.hand[i] = HandCard {
                                kind: CardKind::Active(new_idx as u8),
                                remain_turns: -1,
                                sealed: false,
                            };
                        }
                    }
                }
                FAM_HANGOVER => {
                    let eligible: Vec<usize> = self
                        .hand
                        .iter()
                        .enumerate()
                        .filter_map(|(i, c)| (c.kind != CardKind::BadBuzz).then_some(i))
                        .collect();
                    if !eligible.is_empty() {
                        let slot = eligible[self.rng.gen_range(eligible.len())];
                        self.hand[slot] = HandCard {
                            kind: CardKind::BadBuzz,
                            remain_turns: 2,
                            sealed: false,
                        };
                    }
                }
                _ => {}
            }
        }
        if self.has_active_fam_rule(FAM_LIMIT) {
            self.locked_trick_type = None;
            let mut usable = [0; NUM_ACTIVE_TRICKS];
            let mut n_usable = 0;
            let mut all_unsealed = [0; NUM_ACTIVE_TRICKS];
            let mut n_all = 0;
            for card in &self.hand {
                let CardKind::Active(sk) = card.kind else {
                    continue;
                };
                if card.sealed {
                    continue;
                }
                let idx = sk as usize;
                if !all_unsealed[..n_all].contains(&idx) {
                    all_unsealed[n_all] = idx;
                    n_all += 1;
                }
                if data.active_tricks[idx].is_enabled
                    && self.coins >= self.trick_coin_cost
                    && self.player_alcohol >= self.effective_threshold(data, idx, 0)
                    && !usable[..n_usable].contains(&idx)
                {
                    usable[n_usable] = idx;
                    n_usable += 1;
                }
            }
            // Ver.1.0.2 (`0x4dd32a4`): fall back to all unsealed active cards if none are usable.
            let (candidates, n) = if n_usable > 0 {
                (&usable, n_usable)
            } else {
                (&all_unsealed, n_all)
            };
            if n > 0 {
                let mut pick = self.rng.gen_range(n);
                if candidates[pick] == TRICK_CHECK && n > 1 && self.rng.chance_f32(1.0 / 3.0) {
                    pick = self.rng.gen_range(n);
                }
                let chosen = candidates[pick] as u8;
                self.locked_trick_type = Some(chosen);
                for card in &mut self.hand {
                    if matches!(card.kind,CardKind::Active(sk) if sk!=chosen) {
                        card.sealed = true;
                    }
                }
            }
        }
        if self.has_active_fam_rule(FAM_PROHIBITION) {
            let mut eligible = Vec::new();
            let mut any = false;
            for (i, card) in self.hand.iter_mut().enumerate() {
                if let CardKind::Active(sk) = card.kind
                    && !card.sealed
                {
                    eligible.push(i);
                    let p = if sk as usize == TRICK_CHECK {
                        0.25
                    } else {
                        1.0 / 3.0
                    };
                    card.sealed = self.rng.chance_f32(p);
                    any |= card.sealed;
                }
            }
            if !any && !eligible.is_empty() {
                self.hand[eligible[self.rng.gen_range(eligible.len())]].sealed = true;
            }
        }
    }

    fn apply_battle_xp(&mut self, data: &GameData) {
        let xp_gain = self.run_alcohol_consumed.max(0);
        self.run_alcohol_consumed = 0;
        if xp_gain <= 0 {
            return;
        }
        self.total_battle_xp = self.total_battle_xp.saturating_add(xp_gain);
        let new_level = data.level_for_challenge_xp(self.total_battle_xp);
        if new_level > self.player_level {
            let old_max_lp = self.max_lp;
            self.player_level = new_level;
            let row = data.player_level(new_level);
            self.recompute_player_alcohol_max(data);
            self.hand_limit = (row.hand_limit + self.passive_hand_limit_bonus).clamp(1, 7);
            let new_max_lp = row.lp.clamp(0, 5);
            self.max_lp = new_max_lp;
            let delta_lp = (new_max_lp - old_max_lp).max(0);
            self.lp = (self.lp + delta_lp).clamp(0, new_max_lp);
        }
    }

    fn handle_fam_bust(&mut self, data: &GameData, mut crn: Option<&mut CrnClock>) {
        let mut reward_base = (self.player_alcohol + self.fam_alcohol)
            * data.challenge.victory_coin_multiplier.max(0);
        let overflow = self.fam_alcohol - self.fam_alcohol_max;
        if overflow >= data.overkill_alcohol_margin.max(1) {
            reward_base += overflow * data.overkill_coin_per_alcohol.max(0);
        }
        let earned = self.scaled_coin_gain(reward_base);
        self.coins = (self.coins + earned).clamp(0, data.max_coins);
        self.apply_battle_xp(data);
        self.clear_turn_local_state();
        self.milestone_retry_cleared |= self.is_level4_milestone(data);

        if self.round >= data.challenge.rounds.len() {
            self.phase = Phase::Terminal { cleared: true };
            return;
        }

        // Clear finished-round combat/rule/hand debris before entering Win SoulShop.
        self.clear_active_fam_rules();
        self.clear_pending_fam_rules();
        self.pending_fam_base_cost = 0;
        self.fam_change_count = 0;
        self.hand.clear();
        self.turn_in_round = 0;
        self.round_elapsed_turns = 0;
        self.fam_rule_gauge = 0;
        self.free_changes_left = 0;
        self.round_alc_bonus = 0;
        self.round_femme_penalty = 0;
        self.round_free_change_bonus = 0;
        self.round_req_alcohol_offset = 0;
        self.round_coin_multiplier = 1.0;
        self.recompute_player_alcohol_max(data);

        let searches = (1 + self.player_alcohol / data.search_count_denom.max(1))
            .clamp(1, data.max_search_count);
        self.shop_is_lose = false;
        self.trip_death_pending = false;
        self.shop_searches_left = searches;
        if let Some(clock) = crn.as_deref_mut() {
            clock.rematch_seq = 0;
            self.rng = Rng::new(crn_subseed(
                clock.seed,
                self.round,
                self.total_busts,
                clock.rematch_seq,
                0,
                1,
                0,
            ));
        }
        self.roll_shop_offers(data, false);
        if self.shop_offers.iter().all(|o| o.is_none()) {
            self.shop_searches_left = 0;
            self.start_new_round(data, self.round + 1, crn);
        } else {
            self.phase = Phase::SoulShop;
        }
    }

    fn handle_player_bust(&mut self, data: &GameData, crn: Option<&mut CrnClock>) {
        self.handle_player_bust_inner(data, false, crn);
    }

    fn handle_player_bust_inner(
        &mut self,
        data: &GameData,
        defer_empty_lose_trip: bool,
        mut crn: Option<&mut CrnClock>,
    ) {
        let player_overkill =
            self.player_alcohol >= self.player_alcohol_max + data.overkill_alcohol_margin.max(1);
        self.total_busts = self.total_busts.saturating_add(1);
        self.clear_turn_local_state();
        self.milestone_retry_cleared |= self.is_level4_milestone(data);
        if self.lp <= 0 {
            self.trip_death_pending = false;
            self.phase = Phase::Terminal { cleared: false };
            return;
        }
        self.lp -= 1;
        // StartFromLose awards run XP (ShowLevelUp) and can regain LP candles on level-up.
        self.apply_battle_xp(data);
        // Clear finished-round combat/rule/hand debris before entering Lose SoulShop;
        // returning via DoorToBar performs a full 0/0 round reset with a fresh starting hand.
        self.fam_alcohol = 0;
        self.player_alcohol = 0;
        self.clear_active_fam_rules();
        self.clear_pending_fam_rules();
        self.pending_fam_base_cost = 0;
        self.fam_change_count = 0;
        self.hand.clear();
        self.turn_in_round = 0;
        self.round_elapsed_turns = 0;
        self.fam_rule_gauge = 0;
        self.reroll_count = 0;
        self.free_changes_left = 0;
        self.round_alc_bonus = 0;
        self.round_femme_penalty = 0;
        self.round_free_change_bonus = 0;
        self.round_req_alcohol_offset = 0;
        self.round_coin_multiplier = 1.0;
        self.round_drink_boosts = [1.0; NUM_DRINKS];
        self.recompute_player_alcohol_max(data);

        if let Some(clock) = crn.as_deref_mut() {
            clock.rematch_seq = 0;
        }

        self.trip_death_pending = player_overkill;
        self.shop_is_lose = true;
        self.shop_searches_left = 1;
        self.roll_shop_offers(data, true);
        if self.shop_offers.iter().all(|o| o.is_none()) {
            if defer_empty_lose_trip && self.trip_death_pending {
                self.phase = Phase::SoulShop;
            } else {
                self.finish_shop_phase(data, crn);
            }
        } else {
            self.phase = Phase::SoulShop;
        }
    }

    fn handle_both_bust(&mut self, data: &GameData, mut crn: Option<&mut CrnClock>) {
        // CS_Battle_Draw awards base victory coins (without overkill bonus) before restarting.
        let reward_base = (self.player_alcohol + self.fam_alcohol)
            * data.challenge.victory_coin_multiplier.max(0);
        let earned = self.scaled_coin_gain(reward_base);
        self.coins = (self.coins + earned).clamp(0, data.max_coins);

        // Simultaneous double-bust: draw rematch in the same round preserving alcohol-max penalties.
        self.fam_alcohol = 0;
        self.player_alcohol = 0;
        self.recompute_player_alcohol_max(data);
        for card in &mut self.hand {
            card.sealed = false;
        }
        self.fam_rule_gauge = 0;
        self.clear_active_fam_rules();
        self.clear_pending_fam_rules();
        self.pending_fam_base_cost = 0;
        self.fam_change_count = 0;
        self.clear_turn_local_state();
        self.round_elapsed_turns = self.round_elapsed_turns.max(self.turn_in_round);
        self.turn_in_round = 0;

        if let Some(clock) = crn.as_deref_mut() {
            clock.rematch_seq = clock.rematch_seq.saturating_add(1);
        }
        self.setup_turn_board(data, crn);
    }

    fn soul_eligible(&self, data: &GameData, s_idx: usize, is_lose: bool) -> bool {
        let s = &data.souls[s_idx];
        if !s.is_enabled || s.has_grant_key_items {
            return false;
        }
        if s.category == SoulCategory::Special {
            return false;
        }
        match s.appear_on {
            SoulAppearOn::Win if is_lose => return false,
            SoulAppearOn::Lose if !is_lose => return false,
            _ => {}
        }
        if s.category != SoulCategory::Common && self.owns_soul(s_idx) {
            return false;
        }
        for &req in &s.required_souls {
            if !self.owns_soul(req) {
                return false;
            }
        }
        true
    }

    fn roll_shop_offers(&mut self, data: &GameData, is_lose: bool) {
        self.shop_offers = [None; 3];
        if is_lose {
            // Lose offers next eligible Cursed Soul (`AppearOn == Lose`).
            self.shop_offers[0] =
                (0..data.souls.len()).find(|&i| self.soul_eligible(data, i, true));
            return;
        }

        debug_assert!(data.souls.len() <= 64);
        let drop_count = data.challenge.soul_drop_count.min(3);
        let mut chosen_mask = 0u64;
        for slot in 0..drop_count {
            let pick_unique = self
                .rng
                .chance_percent(data.challenge.unique_soul_draw_rate);
            let mut picked = self.pick_soul_offer(data, pick_unique, chosen_mask);
            if picked.is_none() {
                picked = self.pick_soul_offer(data, !pick_unique, chosen_mask);
            }
            if let Some(s_idx) = picked {
                chosen_mask |= 1u64 << s_idx;
                self.shop_offers[slot] = Some(s_idx);
            }
        }
    }

    fn pick_soul_offer(
        &mut self,
        data: &GameData,
        unique: bool,
        excluded_mask: u64,
    ) -> Option<usize> {
        let mut candidates = [0usize; 64];
        let mut n_cand = 0usize;
        for i in 0..data.souls.len().min(64) {
            if (excluded_mask & (1u64 << i)) == 0
                && self.soul_eligible(data, i, false)
                && ((data.souls[i].category == SoulCategory::Unique) == unique)
            {
                candidates[n_cand] = i;
                n_cand += 1;
            }
        }
        if n_cand == 0 {
            return None;
        }
        if !unique {
            let idx = self.rng.weighted_index(n_cand, |k| {
                f64::from(data.souls[candidates[k]].draw_weight.max(1))
            });
            return Some(candidates[idx]);
        }

        // Unique souls group by DrawSeriesID (group weight = max DrawWeight), then uniform in group.
        let mut groups: [(Option<&str>, i32, u64); 64] = [(None, 0, 0); 64];
        let mut n_groups = 0usize;
        for &s_idx in &candidates[..n_cand] {
            let ser = data.souls[s_idx].draw_series_id.as_deref();
            let w = data.souls[s_idx].draw_weight.max(1);
            if let Some(pos) = groups[..n_groups]
                .iter()
                .position(|g| g.0 == ser && ser.is_some())
            {
                groups[pos].1 = groups[pos].1.max(w);
                groups[pos].2 |= 1u64 << s_idx;
            } else {
                groups[n_groups] = (ser, w, 1u64 << s_idx);
                n_groups += 1;
            }
        }
        let g_pick = self
            .rng
            .weighted_index(n_groups, |k| f64::from(groups[k].1));
        let member_mask = groups[g_pick].2;
        let mut target = self.rng.gen_range(member_mask.count_ones() as usize);
        for &s_idx in &candidates[..n_cand] {
            if (member_mask & (1u64 << s_idx)) != 0 {
                if target == 0 {
                    return Some(s_idx);
                }
                target -= 1;
            }
        }
        None
    }

    fn apply_bought_soul(&mut self, data: &GameData, s_idx: usize) {
        let soul = &data.souls[s_idx];
        if soul.category != SoulCategory::Common {
            self.insert_owned_soul(s_idx);
        }
        for &d in &soul.unlock_drinks {
            self.set_drink_unlocked(d);
        }
        for &sk in &soul.rank_up_skills {
            self.skill_ranks[sk] = self.skill_ranks[sk].max(soul.rank_up_to);
        }
        if soul.passive_alcohol_max_bonus != 0 {
            self.passive_alcohol_max_bonus += soul.passive_alcohol_max_bonus;
            self.recompute_player_alcohol_max(data);
        }
        if soul.passive_hand_limit_bonus != 0 {
            self.passive_hand_limit_bonus += soul.passive_hand_limit_bonus;
            self.hand_limit = (data.player_level(self.player_level).hand_limit
                + self.passive_hand_limit_bonus)
                .clamp(1, 7);
        }
        if soul.passive_free_change_bonus != 0 {
            self.passive_free_change_bonus += soul.passive_free_change_bonus;
        }
        if !soul.next_draw_candidates.is_empty() && soul.next_draw_count > 0 {
            self.next_round_draw_soul = Some(s_idx as u8);
            self.next_round_draw_count += soul.next_draw_count;
        }
        self.next_round_req_offset += soul.next_req_alcohol_offset;
        self.next_round_alc_bonus += soul.next_alcohol_max_bonus;
        if soul.next_coin_multiplier != 1.0 {
            self.next_round_coin_mult *= soul.next_coin_multiplier;
        }
        self.next_round_free_change += soul.next_free_change_bonus;
        for &(d_idx, mult) in &soul.next_drink_boosts {
            if d_idx < NUM_DRINKS {
                self.next_round_drink_boosts[d_idx] *= mult;
            }
        }
    }

    fn apply_unique_soul(&mut self, data: &GameData, s_idx: usize) -> bool {
        if self.is_terminal() || s_idx >= data.souls.len() {
            return false;
        }
        let soul = &data.souls[s_idx];
        if !soul.is_enabled
            || soul.has_grant_key_items
            || soul.category != SoulCategory::Unique
            || self.owns_soul(s_idx)
            || soul.required_souls.iter().any(|&req| !self.owns_soul(req))
        {
            return false;
        }
        if soul.appear_on == SoulAppearOn::Lose {
            let owned_lose = data
                .souls
                .iter()
                .enumerate()
                .filter(|&(idx, s)| {
                    s.category == SoulCategory::Unique
                        && s.appear_on == SoulAppearOn::Lose
                        && self.owns_soul(idx)
                })
                .count();
            let loss_budget = (self.max_lp - self.lp).max(0) as usize;
            if owned_lose >= loss_budget {
                return false;
            }
        }
        self.apply_bought_soul(data, s_idx);
        if self.phase == Phase::BoardReroll && soul.passive_free_change_bonus != 0 {
            self.free_changes_left += soul.passive_free_change_bonus;
        }
        if self.phase == Phase::SoulShop {
            for slot in 0..3 {
                if let Some(offer_idx) = self.shop_offers[slot]
                    && !self.soul_eligible(data, offer_idx, self.shop_is_lose)
                {
                    self.shop_offers[slot] = None;
                }
            }
        }
        true
    }

    pub fn apply_tech_tree_prefix(
        &mut self,
        data: &GameData,
        tree: &SoulTechTree,
        depth: usize,
    ) -> usize {
        if self.is_terminal() || depth == 0 || tree.is_empty() {
            return 0;
        }
        if tree.souls().iter().any(|&s_idx| s_idx >= data.souls.len()) {
            return 0;
        }
        let mut max_d = depth.min(tree.len());
        if tree.appearance() == SoulAppearOn::Lose {
            max_d = max_d.min((self.max_lp - self.lp).max(0) as usize);
        }
        let mut applied = 0usize;
        for &s_idx in &tree.souls()[..max_d] {
            if self.owns_soul(s_idx) {
                continue;
            }
            if self.apply_unique_soul(data, s_idx) {
                applied += 1;
            }
        }
        applied
    }

    fn finish_shop_phase(&mut self, data: &GameData, mut crn: Option<&mut CrnClock>) {
        let is_lose = self.shop_is_lose;
        let trip_pending = std::mem::take(&mut self.trip_death_pending);
        self.shop_searches_left = 0;
        self.shop_is_lose = false;
        self.shop_offers = [None; 3];
        if is_lose {
            if trip_pending {
                if let Some(clock) = crn.as_deref_mut() {
                    self.rng = Rng::new(crn_subseed(
                        clock.seed,
                        self.round,
                        self.total_busts,
                        clock.rematch_seq,
                        0,
                        5,
                        0,
                    ));
                }
                if self.rng.chance_f32(data.trip_death_chance) {
                    self.phase = Phase::Terminal { cleared: false };
                    return;
                }
            }
            self.start_new_round(data, self.round, crn);
        } else {
            self.start_new_round(data, self.round + 1, crn);
        }
    }

    /// Coin-invariant Common Random Numbers seed scoped to the search root so spending coins
    /// never shifts future chance outcomes across competing branches, while sequential board
    /// rerolls explore distinct boards.
    #[inline]
    pub fn root_crn_seed(&self) -> u64 {
        ((self.round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((self.turn_in_round as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ ((self.fam_alcohol as u64).wrapping_mul(0x94d0_49bb_1331_11eb))
            ^ ((self.player_alcohol as u64).wrapping_mul(0xd6e8_feb8_6659_fd93))
            ^ ((self.total_busts as u64).wrapping_mul(0xa076_1d64_78bd_642f))
            ^ ((self.hand.len() as u64).wrapping_mul(0xe703_7ed1_a0b4_28db))
            ^ ((self.reroll_count as u64).wrapping_mul(0x2545_f491_4f6c_dd1d))
            ^ ((self.free_changes_left as u64)
                .wrapping_mul(0x94d0_49bb_1331_11eb)
                .rotate_left(17))
    }

    /// Exact number of rounds already cleared in this state (`0..=99`).
    /// During a Win-Shop for round `r`, round `r` is already cleared so this returns `r`;
    /// once `LeaveSoulShop` enters round `r + 1` combat, it still returns `(r + 1) - 1 = r`.
    #[inline]
    pub fn rounds_cleared(&self) -> usize {
        if matches!(self.phase, Phase::Terminal { cleared: true }) {
            99
        } else if self.phase == Phase::SoulShop && !self.shop_is_lose {
            self.round
        } else {
            self.round.saturating_sub(1)
        }
    }

    /// Turn index within the upcoming/active combat round (`0` during any `SoulShop` since both
    /// Win-Shop and Lose-Shop reset to 0/0 before starting Turn 1 via `finish_shop_phase`, and
    /// monotonic `round_elapsed_turns.max(turn_in_round)` otherwise so Draw rematches never rewind
    /// intra-round turn tracking).
    #[inline]
    pub fn effective_turn_in_round(&self) -> u16 {
        if self.phase == Phase::SoulShop {
            0
        } else {
            self.round_elapsed_turns.max(self.turn_in_round)
        }
    }

    /// Exact undiscounted (`gamma = 1.0`) remaining-rounds edge reward matching [`Self::step`]:
    /// `1.0` when clearing a round (entering Win-Shop, skipping directly to `round + 1`, or
    /// clearing Round 99), and `0.0` on all other transitions.
    #[inline]
    pub fn transition_round_reward(&self, next: &ChallengeState) -> f32 {
        if self.is_terminal() {
            return 0.0;
        }
        next.rounds_cleared().saturating_sub(self.rounds_cleared()) as f32
    }

    /// Enumerates exact belief-consistent chance outcomes `(weight, next_state)` for
    /// `TrickPhase` actions using caller-provided Common Random Numbers (`root_crn`).
    /// Weights are positive and unnormalized where exact integer mass is preserved; normalize by
    /// the sum of branch weights to obtain probabilities.
    pub fn belief_trick_branches(
        &self,
        data: &GameData,
        action_idx: usize,
        root_crn: u64,
        resetting_shot_k: usize,
    ) -> Vec<(f64, ChallengeState)> {
        let Some(action) = Action::from_index(action_idx) else {
            return Vec::new();
        };
        if self.phase != Phase::TrickPhase {
            return Vec::new();
        }
        match action {
            Action::EndTrickPhase
            | Action::UseDoubleFist
            | Action::UseCoolOff
            | Action::UseBellOfConfusion
            | Action::UseDoping
            | Action::UsePukeyKiss => {
                let mut st = self.clone();
                st.rng = Rng::new(root_crn);
                st.apply_action(data, action, None);
                vec![(1.0, st)]
            }
            Action::UseDemonsBlessing(slot) => {
                if self.glass_opened[slot] || self.belief.overridden[slot].is_some() {
                    let mut st = self.clone();
                    st.rng = Rng::new(root_crn);
                    st.apply_action(data, action, None);
                    return vec![(1.0, st)];
                }
                let (worlds, worlds_len) = self.belief.consistent_world_counts();
                if worlds_len == 0 {
                    return Vec::new();
                }
                let eff_rank = self.effective_rank(data, TRICK_DEMONS_BLESSING) as usize;
                let mult = data.active_tricks[TRICK_DEMONS_BLESSING].primary_value[eff_rank].max(2);
                let mut dedup: Vec<(u64, ChallengeState)> = Vec::with_capacity(6);
                for &(drinks, world_mult) in &worlds[..worlds_len] {
                    let mut st = self.clone();
                    st.consume_active_card(TRICK_DEMONS_BLESSING);
                    st.glass_drinks = drinks;
                    st.glass_mult[slot] = st.glass_mult[slot].saturating_mul(mult).min(1_000_000);
                    st.glass_opened[slot] = true;
                    st.belief.observe_original_slot(slot, drinks[slot]);
                    let wm = u64::from(world_mult);
                    if let Some(pos) = dedup.iter().position(|(_, x)| {
                        x.glass_opened == st.glass_opened
                            && x.belief == st.belief
                            && x.glass_mult == st.glass_mult
                    }) {
                        dedup[pos].0 += wm;
                    } else {
                        dedup.push((wm, st));
                    }
                }
                dedup.into_iter().map(|(w, st)| (w as f64, st)).collect()
            }
            Action::UseHeavenOrHell { slot, want_hell } => {
                let eff_rank = self.effective_rank(data, TRICK_HEAVEN_OR_HELL) as usize;
                let p_hit = f64::from(data.hoh_hit_prob[eff_rank]);
                let mut out = Vec::with_capacity(2);
                for (hit, prob) in [(true, p_hit), (false, 1.0 - p_hit)] {
                    if prob > 0.0 {
                        let mut st = self.clone();
                        st.consume_active_card(TRICK_HEAVEN_OR_HELL);
                        let new_drink = if hit == want_hell {
                            data.hellspirytus_idx as u8
                        } else {
                            data.water_idx as u8
                        };
                        st.glass_drinks[slot] = new_drink;
                        st.glass_opened[slot] = true;
                        st.glass_mult[slot] = 1;
                        st.belief.set_override(slot, new_drink);
                        out.push((prob, st));
                    }
                }
                out
            }
            Action::UseCheck(slot) => {
                let (worlds, worlds_len) = self.belief.consistent_world_counts();
                if worlds_len == 0 {
                    return Vec::new();
                }
                let eff_rank = self.effective_rank(data, TRICK_CHECK) as usize;
                let pct =
                    data.active_tricks[TRICK_CHECK].proc_percent[eff_rank].clamp(0, 100) as u64;
                let mut unopened_others = [0usize; 2];
                let mut unopened_len = 0usize;
                for s2 in 0..3 {
                    if s2 != slot && self.glass_intact[s2] && !self.glass_opened[s2] {
                        unopened_others[unopened_len] = s2;
                        unopened_len += 1;
                    }
                }
                let unopened_scale = unopened_len.max(1) as u64;

                let mut dedup: Vec<(u64, ChallengeState)> = Vec::with_capacity(12);
                let mut push_dedup = |w: u64, st: ChallengeState| {
                    if let Some(pos) = dedup.iter().position(|(_, x)| {
                        x.glass_opened == st.glass_opened && x.belief == st.belief
                    }) {
                        dedup[pos].0 += w;
                    } else {
                        dedup.push((w, st));
                    }
                };

                for &(drinks, world_mult) in &worlds[..worlds_len] {
                    let wm = u64::from(world_mult);
                    let mut base = self.clone();
                    base.consume_active_card(TRICK_CHECK);
                    base.glass_drinks = drinks;
                    base.glass_opened[slot] = true;
                    base.belief.observe_original_slot(slot, drinks[slot]);

                    if pct == 0 || unopened_len == 0 {
                        push_dedup(wm * 100 * unopened_scale, base);
                    } else {
                        if pct < 100 {
                            push_dedup(wm * (100 - pct) * unopened_scale, base.clone());
                        }
                        let each_w = wm * pct;
                        for &s2 in &unopened_others[..unopened_len] {
                            let mut st2 = base.clone();
                            st2.glass_opened[s2] = true;
                            st2.belief.observe_original_slot(s2, drinks[s2]);
                            push_dedup(each_w, st2);
                        }
                    }
                }
                dedup.into_iter().map(|(w, st)| (w as f64, st)).collect()
            }
            Action::UseBreakthrough(slot) => {
                let (worlds, worlds_len) = self.belief.consistent_world_counts();
                if worlds_len == 0 {
                    return Vec::new();
                }
                let eff_rank = self.effective_rank(data, TRICK_BREAKTHROUGH) as usize;
                let pct =
                    data.active_tricks[TRICK_BREAKTHROUGH].proc_percent[eff_rank].clamp(0, 100);
                let count = data.active_tricks[TRICK_BREAKTHROUGH].secondary_value[eff_rank];
                let mut rem = [0usize; 3];
                let mut rem_len = 0usize;
                for (s, &intact) in self.glass_intact.iter().enumerate() {
                    if s != slot && intact {
                        rem[rem_len] = s;
                        rem_len += 1;
                    }
                }
                let mut out = Vec::with_capacity(worlds_len * rem_len.max(1) * 2);
                let expand_branch =
                    |drinks: [u8; 3], fam_picks: &[usize], grant_draw: bool| -> ChallengeState {
                        let mut st = self.clone();
                        st.consume_active_card(TRICK_BREAKTHROUGH);
                        st.glass_intact[slot] = false;
                        st.skip_player_pick = true;
                        st.glass_drinks = drinks;
                        st.rng = Rng::new(root_crn);
                        if grant_draw {
                            st.pending_draw_checks += count;
                        }
                        st.apply_cheer_outcomes_inner(data, fam_picks, &[], false, true, None);
                        st
                    };
                let push_outcome = |out: &mut Vec<(f64, ChallengeState)>,
                                    entry_weight: u64,
                                    drinks: [u8; 3],
                                    fam_picks: &[usize]| {
                    if count <= 0 || pct <= 0 {
                        push_with_deferred_empty_lose_trip(
                            data,
                            (entry_weight * 100) as f64,
                            expand_branch(drinks, fam_picks, false),
                            out,
                        );
                    } else if pct >= 100 {
                        push_with_deferred_empty_lose_trip(
                            data,
                            (entry_weight * 100) as f64,
                            expand_branch(drinks, fam_picks, true),
                            out,
                        );
                    } else {
                        let st_no = expand_branch(drinks, fam_picks, false);
                        let continuing = st_no.round == self.round
                            && st_no.total_busts == self.total_busts
                            && !matches!(st_no.phase, Phase::SoulShop | Phase::Terminal { .. });
                        if !continuing {
                            // Win/bust wipes `pending_draw_checks`, so proc & non-proc merge.
                            push_with_deferred_empty_lose_trip(
                                data,
                                (entry_weight * 100) as f64,
                                st_no,
                                out,
                            );
                        } else {
                            out.push((
                                (entry_weight * (pct as u64)) as f64,
                                expand_branch(drinks, fam_picks, true),
                            ));
                            out.push(((entry_weight * ((100 - pct) as u64)) as f64, st_no));
                        }
                    }
                };

                // Exact outcome aggregation before cloning: `apply_cheer_outcomes` with
                // `player_picks = &[]` depends on `(drinks, fam_picks)` only via `fam_turn_raw`
                // and `fam_picks.len()`.
                struct GroupedBreakthrough {
                    fam_turn_raw: i32,
                    has_fam: bool,
                    weight: u64,
                    drinks: [u8; 3],
                    fam_slot: usize,
                }
                let rem_scale = if rem_len == 2 { 2u64 } else { 1u64 };
                let mut grouped: Vec<GroupedBreakthrough> =
                    Vec::with_capacity(worlds_len * rem_len.max(1));
                let mut push_fam = |drinks: [u8; 3], fam_slot: Option<usize>, weight: u64| {
                    let (fam_turn_raw, has_fam, fs_val) = match fam_slot {
                        Some(fs) => {
                            let d = data.drink(drinks[fs] as usize);
                            (
                                self.preview_fam_drink_delta(
                                    d,
                                    self.slot_rule_mult(fs),
                                    self.glass_mult[fs],
                                ),
                                true,
                                fs,
                            )
                        }
                        None => (0, false, 0),
                    };
                    if let Some(entry) = grouped
                        .iter_mut()
                        .find(|e| e.fam_turn_raw == fam_turn_raw && e.has_fam == has_fam)
                    {
                        entry.weight += weight;
                    } else {
                        grouped.push(GroupedBreakthrough {
                            fam_turn_raw,
                            has_fam,
                            weight,
                            drinks,
                            fam_slot: fs_val,
                        });
                    }
                };
                for &(drinks, world_mult) in &worlds[..worlds_len] {
                    let wm = u64::from(world_mult);
                    if rem_len == 0 {
                        push_fam(drinks, None, wm * rem_scale);
                    } else if rem_len == 2
                        && drinks[rem[0]] == drinks[rem[1]]
                        && self.glass_mult[rem[0]] == self.glass_mult[rem[1]]
                        && self.slot_rule_mult(rem[0]) == self.slot_rule_mult(rem[1])
                    {
                        push_fam(drinks, Some(rem[0]), wm * rem_scale);
                    } else {
                        for &f_pick in &rem[..rem_len] {
                            push_fam(drinks, Some(f_pick), wm);
                        }
                    }
                }
                for entry in grouped {
                    if entry.has_fam {
                        push_outcome(&mut out, entry.weight, entry.drinks, &[entry.fam_slot]);
                    } else {
                        push_outcome(&mut out, entry.weight, entry.drinks, &[]);
                    }
                }
                out
            }
            Action::UseResettingShot => {
                let k = resetting_shot_k.max(1);
                (0..k)
                    .map(|idx| {
                        let mut st = self.clone();
                        st.rng = Rng::new(
                            root_crn ^ ((idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                        );
                        st.apply_action(data, action, None);
                        (1.0, st)
                    })
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// Re-deals the board of a `Phase::BoardReroll` state across all active `data.deck_patterns`,
    /// returning positive unnormalized pattern weights `(weight, next_state)`.
    pub fn deal_stratified_next_boards(
        &self,
        data: &GameData,
        root_crn: u64,
        salt: u64,
    ) -> Vec<(f64, ChallengeState)> {
        if self.phase != Phase::BoardReroll {
            return vec![(1.0, self.clone())];
        }
        let active_count = data.deck_patterns.iter().filter(|p| p.weight > 0).count();
        if active_count == 0 {
            return vec![(1.0, self.clone())];
        }

        let mut out = Vec::with_capacity(active_count);
        for (pat_idx, pat) in data.deck_patterns.iter().enumerate() {
            if pat.weight <= 0 {
                continue;
            }
            let mut st = self.clone();
            st.rng = Rng::new(
                root_crn ^ salt ^ ((pat_idx as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9)),
            );
            st.deal_board_for_pattern(data, pat_idx);
            out.push((f64::from(pat.weight), st));
        }
        out
    }

    /// Enumerates exact pattern-stratified `(weight, next_state)` branches for `BoardReroll`
    /// using caller-provided Common Random Numbers (`root_crn` + `salt`).
    /// Weights are positive and unnormalized; normalize by total weight to obtain probabilities.
    pub fn belief_board_reroll_branches(
        &self,
        data: &GameData,
        action_idx: usize,
        root_crn: u64,
        salt: u64,
    ) -> Vec<(f64, ChallengeState)> {
        let Some(action) = Action::from_index(action_idx) else {
            return Vec::new();
        };
        if self.phase != Phase::BoardReroll {
            return Vec::new();
        }
        match action {
            Action::AcceptBoard => {
                let mut st = self.clone();
                st.apply_action(data, action, None);
                vec![(1.0, st)]
            }
            Action::RerollBoard => {
                let mut st = self.clone();
                let cost = st.current_board_reroll_cost(data);
                st.coins = (st.coins - cost).max(0);
                if st.free_changes_left > 0 {
                    st.free_changes_left -= 1;
                } else {
                    st.reroll_count += 1;
                }
                st.deal_stratified_next_boards(data, root_crn, salt)
            }
            _ => Vec::new(),
        }
    }

    /// Accepts `pending_fam_rules` (order-preserving analytical enumeration for `FAM_HANGOVER` and
    /// order-preserving `K = 3` CRN samples for `FAM_PROHIBITION`/`FAM_CHAOS_TRICK`/`FAM_LIMIT`),
    /// then expands into pattern-stratified next-turn boards via
    /// [`Self::deal_stratified_next_boards`].
    /// Returned `.0` values are positive unnormalized branch weights.
    pub fn belief_fam_accept_branches(
        &self,
        data: &GameData,
        root_crn: u64,
        salt: u64,
    ) -> Vec<(f64, ChallengeState)> {
        if self.phase != Phase::FamRuleSuggest {
            return Vec::new();
        }
        let pending = self.pending_fam_rules_slice();
        let has_hangover = pending.contains(&(FAM_HANGOVER as u8))
            && self.hand.iter().any(|c| c.kind != CardKind::BadBuzz);
        let has_active = self
            .hand
            .iter()
            .any(|c| matches!(c.kind, CardKind::Active(_)));
        let has_rng_hand = has_active
            && (pending.contains(&(FAM_LIMIT as u8))
                || pending.contains(&(FAM_PROHIBITION as u8))
                || pending.contains(&(FAM_CHAOS_TRICK as u8)));

        let ordered_hand_sig = |st: &ChallengeState| -> Vec<(usize, i8, bool)> {
            st.hand
                .iter()
                .map(|c| (c.kind.type_index(), c.remain_turns, c.sealed))
                .collect()
        };
        type OrderedHandEntry = (u64, Vec<(usize, i8, bool)>, ChallengeState);

        let rule_outcomes: Vec<(u64, ChallengeState)> = if has_hangover && !has_rng_hand {
            let eligible_slots: Vec<usize> = self
                .hand
                .iter()
                .enumerate()
                .filter_map(|(idx, c)| (c.kind != CardKind::BadBuzz).then_some(idx))
                .collect();
            let eligible_count = eligible_slots.len();
            let non_hangover: Vec<usize> = pending
                .iter()
                .map(|&r| r as usize)
                .filter(|&r| r != FAM_HANGOVER)
                .collect();
            let mut dedup: Vec<OrderedHandEntry> = Vec::with_capacity(eligible_count);
            for slot_idx in eligible_slots {
                let mut st = self.clone();
                st.rng = Rng::new(root_crn ^ salt);
                st.set_pending_fam_rules(&non_hangover);
                st.activate_pending_fam_rules(data);
                st.add_active_fam_rule(FAM_HANGOVER);
                st.hand[slot_idx] = HandCard {
                    kind: CardKind::BadBuzz,
                    remain_turns: 2,
                    sealed: false,
                };
                st.pending_fam_base_cost = 0;
                st.fam_change_count = 0;
                st.setup_turn_board(data, None);
                let sig = ordered_hand_sig(&st);
                if let Some(entry) = dedup.iter_mut().find(|(_, s, _)| *s == sig) {
                    entry.0 += 1;
                } else {
                    dedup.push((1, sig, st));
                }
            }
            dedup.into_iter().map(|(w, _, st)| (w, st)).collect()
        } else if has_rng_hand {
            const K: usize = 3;
            type HandSig = (i32, u32, Option<u8>, Vec<(usize, i8, bool)>);
            let canonical_sig = |st: &ChallengeState| -> HandSig {
                (
                    st.fam_alcohol,
                    st.active_fam_rules,
                    st.locked_trick_type,
                    ordered_hand_sig(st),
                )
            };
            let mut dedup: Vec<(u64, HandSig, ChallengeState)> = Vec::with_capacity(K);
            for k in 0..K {
                let mut st = self.clone();
                st.rng = Rng::new(
                    root_crn ^ salt ^ ((k as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
                );
                st.apply_action(data, Action::AcceptFamRule, None);
                let sig = canonical_sig(&st);
                if let Some(pos) = dedup.iter().position(|(_, s, _)| *s == sig) {
                    dedup[pos].0 += 1;
                } else {
                    dedup.push((1, sig, st));
                }
            }
            dedup.into_iter().map(|(w, _, st)| (w, st)).collect()
        } else {
            let mut st = self.clone();
            st.rng = Rng::new(root_crn ^ salt);
            st.apply_action(data, Action::AcceptFamRule, None);
            vec![(1, st)]
        };

        let board_weight_sum: f64 = data
            .deck_patterns
            .iter()
            .filter(|p| p.weight > 0)
            .map(|p| f64::from(p.weight))
            .sum();
        let non_board_scale = if board_weight_sum > 0.0 {
            board_weight_sum
        } else {
            1.0
        };
        let mut out = Vec::new();
        for (w_rule, st_after) in rule_outcomes {
            if st_after.phase == Phase::BoardReroll {
                for (w_board, b_st) in st_after.deal_stratified_next_boards(
                    data,
                    root_crn,
                    salt ^ 0x517c_c1b7_2722_0a95,
                ) {
                    out.push(((w_rule as f64) * w_board, b_st));
                }
            } else {
                out.push(((w_rule as f64) * non_board_scale, st_after));
            }
        }
        out
    }

    /// Analytically enumerates all eligible single and combo Fam Rule proposals for
    /// `ChangeFamRule` from `data.fam_tables`, merging identical proposals without truncation
    /// and returning positive unnormalized double-double `(weight_hi, weight_lo)` branch weights.
    pub fn belief_fam_change_branches(
        &self,
        data: &GameData,
        root_crn: u64,
    ) -> Vec<(f64, f64, ChallengeState)> {
        if self.phase != Phase::FamRuleSuggest {
            return Vec::new();
        }
        let cost = self.current_fam_change_cost();
        let fam_alc = self.fam_alcohol;
        let fam_max = self.fam_alcohol_max;
        let table = &data.fam_tables[self.effective_fam_table_level(data) - 1];
        let force_combo = self.pending_fam_rules_len == 2;
        let p_combo = fam_combo_entry_prob(table, fam_alc, fam_max, force_combo);

        let mut raw_singles = self.collect_eligible_fam_singles(data, fam_alc, fam_max, table);
        raw_singles.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut singles: Vec<(usize, i32, Dd)> = Vec::with_capacity(raw_singles.len());
        let mut s_idx = 0usize;
        while s_idx < raw_singles.len() {
            let key = (raw_singles[s_idx].0, raw_singles[s_idx].1);
            let mut weights = Vec::new();
            while s_idx < raw_singles.len() && (raw_singles[s_idx].0, raw_singles[s_idx].1) == key {
                weights.push(raw_singles[s_idx].2);
                s_idx += 1;
            }
            let merged_w = dd_sum_f64s(&mut weights);
            if merged_w.0.is_finite() && merged_w.0 > 0.0 {
                singles.push((key.0, key.1, merged_w));
            }
        }

        let mut raw_fixed: Vec<([usize; 2], i32, f64)> = Vec::new();
        let mut rand_weights: Vec<f64> = Vec::new();
        if p_combo > 0.0 {
            let combo_pool =
                self.collect_eligible_fam_combos(data, fam_alc, fam_max, table, &raw_singles);
            for &(c_idx, w) in &combo_pool {
                if w <= 0.0 {
                    continue;
                }
                let c = &table.combos[c_idx];
                if c.random_pair {
                    rand_weights.push(w);
                } else if let (Some(a), Some(b)) = (c.skill_a, c.skill_b) {
                    raw_fixed.push(([a, b], c.change_cost, w));
                }
            }
        }
        raw_fixed.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut fixed_combos: Vec<([usize; 2], i32, Dd)> = Vec::with_capacity(raw_fixed.len());
        let mut f_idx = 0usize;
        while f_idx < raw_fixed.len() {
            let key = (raw_fixed[f_idx].0, raw_fixed[f_idx].1);
            let mut weights = Vec::new();
            while f_idx < raw_fixed.len() && (raw_fixed[f_idx].0, raw_fixed[f_idx].1) == key {
                weights.push(raw_fixed[f_idx].2);
                f_idx += 1;
            }
            let merged_w = dd_sum_f64s(&mut weights);
            if merged_w.0.is_finite() && merged_w.0 > 0.0 {
                fixed_combos.push((key.0, key.1, merged_w));
            }
        }
        let max_c = fixed_combos
            .iter()
            .map(|c| c.2.0)
            .chain(rand_weights.iter().copied())
            .fold(0.0f64, f64::max);
        let (w_fix_scaled, w_rand_scaled) = if max_c > 0.0 {
            let c_shift_boost = -f64_exp(max_c) + FAM_BRANCH_BOOST_EXP;
            let fw: Vec<Dd> = fixed_combos
                .iter()
                .map(|c| dd_scale_pow2(c.2, c_shift_boost))
                .collect();
            let mut rw: Vec<f64> = rand_weights
                .iter()
                .map(|&w| scale_by_pow2(w, c_shift_boost))
                .collect();
            (dd_sum_slice(&fw), dd_sum_f64s(&mut rw))
        } else {
            (Dd(0.0, 0.0), Dd(0.0, 0.0))
        };

        let w_combo_tot = dd_add(w_fix_scaled, w_rand_scaled);
        let eff_p_combo = if w_combo_tot.0 > 0.0 { p_combo } else { 0.0 };

        let need_rand_compat = eff_p_combo > 0.0 && w_rand_scaled.0 > 0.0 && singles.len() >= 2;
        let (s_shift, sw, sum_s) = if need_rand_compat || (eff_p_combo < 1.0 && !singles.is_empty())
        {
            let max_s = singles.iter().map(|s| s.2.0).fold(0.0f64, f64::max);
            if max_s > 0.0 {
                let shift = -f64_exp(max_s);
                let scaled: Vec<Dd> = singles.iter().map(|s| dd_scale_pow2(s.2, shift)).collect();
                let total = dd_sum_slice(&scaled);
                (shift, scaled, total)
            } else {
                (0, Vec::new(), Dd(0.0, 0.0))
            }
        } else {
            (0, Vec::new(), Dd(0.0, 0.0))
        };

        let (q, p_fail, compat_sum, p_succ, id_ranges) = if need_rand_compat && sum_s.0 > 0.0 {
            // `singles` is already sorted by `(skill_idx, change_cost)`, so ID aggregation is linear
            // and bounds `compat_terms` to at most `NUM_FAM_SKILLS * (NUM_FAM_SKILLS - 1)` entries.
            let mut id_ranges: Vec<(usize, usize, usize, Dd)> = Vec::with_capacity(NUM_FAM_SKILLS);
            let mut i = 0usize;
            while i < singles.len() {
                let sk = singles[i].0;
                let start = i;
                let mut bucket = Vec::new();
                while i < singles.len() && singles[i].0 == sk {
                    bucket.push(sw[i]);
                    i += 1;
                }
                id_ranges.push((sk, start, i, dd_sum_slice(&bucket)));
            }
            let mut compat_terms: Vec<Dd> = Vec::with_capacity(id_ranges.len() * id_ranges.len());
            for &(u, _, _, wu) in &id_ranges {
                for &(v, _, _, wv) in &id_ranges {
                    if fam_rules_compatible(u, v) {
                        compat_terms.push(dd_mul(wu, wv));
                    }
                }
            }
            let compat_sum = dd_sum_slice(&compat_terms);
            let q_raw = dd_div(compat_sum, dd_mul(sum_s, sum_s));
            let (q, p_fail, p_succ) = if q_raw.0 <= 0.0 {
                (Dd(0.0, 0.0), Dd(1.0, 0.0), Dd(0.0, 0.0))
            } else if q_raw.0 >= 1.0 {
                (Dd(1.0, 0.0), Dd(0.0, 0.0), Dd(1.0, 0.0))
            } else {
                let one = Dd(1.0, 0.0);
                let r1 = dd_add(one, Dd(-q_raw.0, -q_raw.1));
                let r2 = dd_mul(r1, r1);
                let r4 = dd_mul(r2, r2);
                let r8 = dd_mul(r4, r4);
                let r16 = dd_mul(r8, r8);
                let r32 = dd_mul(r16, r16);
                let soq = dd_mul(
                    dd_mul(
                        dd_mul(dd_add(one, r1), dd_add(one, r2)),
                        dd_mul(dd_add(one, r4), dd_add(one, r8)),
                    ),
                    dd_add(one, r16),
                );
                (q_raw, r32, dd_mul(q_raw, soq))
            };
            (q, p_fail, compat_sum, p_succ, id_ranges)
        } else {
            (
                Dd(0.0, 0.0),
                Dd(1.0, 0.0),
                Dd(0.0, 0.0),
                Dd(0.0, 0.0),
                Vec::new(),
            )
        };

        let (fixed_mass_boost, single_fallthrough_boost, rand_succ_total_boost) =
            if eff_p_combo <= 0.0 {
                (Dd(0.0, 0.0), Dd(0.0, 0.0), Dd(0.0, 0.0))
            } else {
                let w_combo_norm = dd_scale_pow2(w_combo_tot, -FAM_BRANCH_BOOST_EXP);
                let ep = Dd(eff_p_combo, 0.0);
                let fm_boost = dd_mul(dd_div(w_fix_scaled, w_combo_norm), ep);
                let rm_boost = dd_mul(dd_div(w_rand_scaled, w_combo_norm), ep);
                let rand_fail_boost = dd_mul(rm_boost, p_fail);
                let rand_succ_boost = dd_mul(rm_boost, p_succ);
                if force_combo && !fixed_combos.is_empty() {
                    (
                        dd_add(fm_boost, rand_fail_boost),
                        Dd(0.0, 0.0),
                        rand_succ_boost,
                    )
                } else {
                    (fm_boost, rand_fail_boost, rand_succ_boost)
                }
            };
        let rand_active =
            rand_succ_total_boost.0 > 0.0 && compat_sum.0 > 0.0 && q.0 > 0.0 && sum_s.0 > 0.0;
        let force_combo_fixed = force_combo && !fixed_combos.is_empty();
        let mut exact_ctx: Option<ExactFamContext> = None;
        let rand_can_emit_standalone = rand_active
            && dd_unboost_with_exact(rand_succ_total_boost, |k_lo| {
                exact_ctx
                    .get_or_insert_with(|| {
                        ExactFamContext::new(
                            &raw_singles,
                            &raw_fixed,
                            &rand_weights,
                            eff_p_combo,
                            force_combo_fixed,
                        )
                    })
                    .round_rand_succ_total(k_lo)
            })
            .0 > 0.0;
        let rand_overlaps_fixed = rand_active
            && fixed_combos.iter().any(|&(pair, _, _)| {
                fam_rules_compatible(pair[0], pair[1])
                    && id_ranges.iter().any(|r| r.0 == pair[0])
                    && id_ranges.iter().any(|r| r.0 == pair[1])
            });
        let single_mass_boost = dd_add(
            dd_scale_pow2(two_sum(1.0, -eff_p_combo), FAM_BRANCH_BOOST_EXP),
            single_fallthrough_boost,
        );

        let proposals: Vec<(f64, f64, [usize; 2], usize, i32)> = if fixed_mass_boost.0 == 0.0
            && !rand_can_emit_standalone
            && single_mass_boost.0 > 0.0
            && !singles.is_empty()
        {
            singles
                .into_iter()
                .map(|(skill_idx, change_cost, w)| (w.0, w.1, [skill_idx, 0], 1, change_cost))
                .collect()
        } else if single_mass_boost.0 == 0.0
            && !rand_can_emit_standalone
            && !rand_overlaps_fixed
            && fixed_mass_boost.0 > 0.0
            && !fixed_combos.is_empty()
        {
            fixed_combos
                .into_iter()
                .map(|(pair, change_cost, w)| (w.0, w.1, pair, 2, change_cost))
                .collect()
        } else {
            let pct = table.random_pair_cost_pct;
            let mut proposals: Vec<(f64, f64, [usize; 2], usize, i32)> = Vec::new();
            if sum_s.0 > 0.0 && single_mass_boost.0 > 0.0 {
                for &(skill_idx, change_cost, w) in &singles {
                    let u = dd_unboost_with_exact(
                        emit_boosted_dd(w, s_shift, single_mass_boost, sum_s),
                        |k_lo| {
                            exact_ctx
                                .get_or_insert_with(|| {
                                    ExactFamContext::new(
                                        &raw_singles,
                                        &raw_fixed,
                                        &rand_weights,
                                        eff_p_combo,
                                        force_combo_fixed,
                                    )
                                })
                                .round_single(skill_idx, change_cost, k_lo)
                        },
                    );
                    if u.0.is_finite() && u.0 > 0.0 {
                        proposals.push((u.0, u.1, [skill_idx, 0], 1, change_cost));
                    }
                }
            }
            let mut fixed_map: std::collections::BTreeMap<([usize; 2], i32), Dd> =
                std::collections::BTreeMap::new();
            if fixed_mass_boost.0 > 0.0 && !fixed_combos.is_empty() {
                let max_fix = fixed_combos.iter().map(|c| c.2.0).fold(0.0f64, f64::max);
                if max_fix > 0.0 {
                    let f_shift = -f64_exp(max_fix);
                    let fw: Vec<Dd> = fixed_combos
                        .iter()
                        .map(|c| dd_scale_pow2(c.2, f_shift))
                        .collect();
                    let sum_fix = dd_sum_slice(&fw);
                    if sum_fix.0 > 0.0 {
                        for &(pair, change_cost, w) in &fixed_combos {
                            let p = emit_boosted_dd(w, f_shift, fixed_mass_boost, sum_fix);
                            if p.0.is_finite() && p.0 > 0.0 {
                                let entry =
                                    fixed_map.entry((pair, change_cost)).or_insert(Dd(0.0, 0.0));
                                *entry = dd_add(*entry, p);
                            }
                        }
                    }
                }
            }
            if rand_active {
                let pair_scale_boost = dd_div(rand_succ_total_boost, compat_sum);
                for &(u, u_start, u_end, wu) in &id_ranges {
                    for &(v, v_start, v_end, wv) in &id_ranges {
                        if !fam_rules_compatible(u, v) {
                            continue;
                        }
                        let dir_mass_boost = dd_pair_mass(pair_scale_boost, wu, wv);
                        let (c_min, c_max) = if pct >= 0 {
                            (
                                fam_random_pair_cost(singles[u_start].1, singles[v_start].1, pct),
                                fam_random_pair_cost(
                                    singles[u_end - 1].1,
                                    singles[v_end - 1].1,
                                    pct,
                                ),
                            )
                        } else {
                            (
                                fam_random_pair_cost(
                                    singles[u_end - 1].1,
                                    singles[v_end - 1].1,
                                    pct,
                                ),
                                fam_random_pair_cost(singles[u_start].1, singles[v_start].1, pct),
                            )
                        };
                        if c_min == c_max {
                            if let Some(entry) = fixed_map.get_mut(&([u, v], c_min)) {
                                *entry = dd_add(*entry, dir_mass_boost);
                            } else {
                                let un = dd_unboost_with_exact(dir_mass_boost, |k_lo| {
                                    exact_ctx
                                        .get_or_insert_with(|| {
                                            ExactFamContext::new(
                                                &raw_singles,
                                                &raw_fixed,
                                                &rand_weights,
                                                eff_p_combo,
                                                force_combo_fixed,
                                            )
                                        })
                                        .round_direction_standalone(u, v, k_lo)
                                });
                                if un.0.is_finite() && un.0 > 0.0 {
                                    proposals.push((un.0, un.1, [u, v], 2, c_min));
                                }
                            }
                            continue;
                        }
                        let dir_survives = dd_unboost_with_exact(dir_mass_boost, |k_lo| {
                            exact_ctx
                                .get_or_insert_with(|| {
                                    ExactFamContext::new(
                                        &raw_singles,
                                        &raw_fixed,
                                        &rand_weights,
                                        eff_p_combo,
                                        force_combo_fixed,
                                    )
                                })
                                .round_direction_standalone(u, v, k_lo)
                        })
                        .0 > 0.0;
                        let n_u = u_end - u_start;
                        let n_v = v_end - v_start;
                        // Break ties by skill ID so `(u, v)` and `(v, u)` traverse identical
                        // canonical `(p, q)` pairs and sum matching buckets identically.
                        let swap = n_u > n_v || (n_u == n_v && u > v);
                        let (a_slice, b_slice) = if swap {
                            (
                                (&singles[v_start..v_end], &sw[v_start..v_end]),
                                (&singles[u_start..u_end], &sw[u_start..u_end]),
                            )
                        } else {
                            (
                                (&singles[u_start..u_end], &sw[u_start..u_end]),
                                (&singles[v_start..v_end], &sw[v_start..v_end]),
                            )
                        };
                        if !dir_survives {
                            let fixed_costs: Vec<i32> = fixed_map
                                .range(([u, v], c_min)..=([u, v], c_max))
                                .map(|(&(_, c), _)| c)
                                .collect();
                            if fixed_costs.is_empty() {
                                continue;
                            }
                            let a_len = a_slice.0.len();
                            let b_len = b_slice.0.len();
                            let heap_log = u128::from(usize::BITS - a_len.leading_zeros());
                            let scan_work =
                                (fixed_costs.len() as u128).saturating_mul((a_len + b_len) as u128);
                            let heap_work = (a_len as u128)
                                .saturating_mul(b_len as u128)
                                .saturating_mul(heap_log);
                            if a_len == 1 || scan_work > heap_work {
                                stream_rand_pairs_by_cost(
                                    a_slice,
                                    b_slice,
                                    pct,
                                    pair_scale_boost,
                                    Some(&fixed_costs),
                                    |cost, acc| {
                                        if let Some(entry) = fixed_map.get_mut(&([u, v], cost)) {
                                            *entry = dd_add(*entry, acc);
                                        }
                                    },
                                );
                            } else {
                                for target_cost in fixed_costs {
                                    if let Some(acc) = fixed_map.get_mut(&([u, v], target_cost)) {
                                        accumulate_rand_pairs_for_cost(
                                            a_slice,
                                            b_slice,
                                            pct,
                                            target_cost,
                                            pair_scale_boost,
                                            acc,
                                        );
                                    }
                                }
                            }
                            continue;
                        }
                        let mut exact_cursor: Option<ExactRandCursor> = None;
                        stream_rand_pairs_by_cost(
                            a_slice,
                            b_slice,
                            pct,
                            pair_scale_boost,
                            None,
                            |cost, acc| {
                                if let Some(entry) = fixed_map.get_mut(&([u, v], cost)) {
                                    *entry = dd_add(*entry, acc);
                                } else {
                                    let un = dd_unboost_with_exact(acc, |k_lo| {
                                        exact_ctx
                                            .get_or_insert_with(|| {
                                                ExactFamContext::new(
                                                    &raw_singles,
                                                    &raw_fixed,
                                                    &rand_weights,
                                                    eff_p_combo,
                                                    force_combo_fixed,
                                                )
                                            })
                                            .round_combo_standalone_cursor(
                                                u,
                                                v,
                                                cost,
                                                pct,
                                                k_lo,
                                                &mut exact_cursor,
                                            )
                                    });
                                    if un.0.is_finite() && un.0 > 0.0 {
                                        proposals.push((un.0, un.1, [u, v], 2, cost));
                                    }
                                }
                            },
                        );
                    }
                }
            }
            let mut cursor_pair: Option<[usize; 2]> = None;
            let mut exact_cursor: Option<ExactRandCursor> = None;
            for ((pair, base_cost), boosted) in fixed_map {
                let un = dd_unboost_with_exact(boosted, |k_lo| {
                    if cursor_pair != Some(pair) {
                        cursor_pair = Some(pair);
                        exact_cursor = None;
                    }
                    exact_ctx
                        .get_or_insert_with(|| {
                            ExactFamContext::new(
                                &raw_singles,
                                &raw_fixed,
                                &rand_weights,
                                eff_p_combo,
                                force_combo_fixed,
                            )
                        })
                        .round_combo_with_fixed_cursor(
                            pair,
                            base_cost,
                            pct,
                            k_lo,
                            &mut exact_cursor,
                        )
                });
                if un.0.is_finite() && un.0 > 0.0 {
                    proposals.push((un.0, un.1, pair, 2, base_cost));
                }
            }
            proposals.sort_unstable_by(|a, b| {
                a.3.cmp(&b.3)
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.4.cmp(&b.4))
            });
            proposals
        };

        if proposals.is_empty() {
            let mut st = self.clone();
            st.rng = Rng::new(root_crn);
            st.apply_action(data, Action::ChangeFamRule, None);
            return vec![(1.0, 0.0, st)];
        }

        proposals
            .into_iter()
            .map(|(w_hi, w_lo, rules, r_len, base_cost)| {
                let mut st = self.clone();
                st.coins = (st.coins - cost).max(0);
                st.fam_change_count = st.fam_change_count.saturating_add(1);
                st.set_pending_fam_rules(&rules[..r_len]);
                st.pending_fam_base_cost = base_cost;
                (w_hi, w_lo, st)
            })
            .collect()
    }

    /// Enumerates exact belief-consistent chance outcomes `(weight, next_state)` for
    /// `SelectGlass` tree search using caller-provided Common Random Numbers (`root_crn`).
    /// Weights are positive exact unnormalized masses; normalize by total weight for probabilities.
    pub fn belief_select_glass_branches(
        &self,
        data: &GameData,
        action_idx: usize,
        root_crn: u64,
    ) -> Vec<(f64, ChallengeState)> {
        let Some(Action::SelectGlass(slot)) = Action::from_index(action_idx) else {
            return Vec::new();
        };
        if self.phase != Phase::SelectGlass {
            return Vec::new();
        }
        if self.double_fist_remaining == 2 {
            let mut st = self.clone();
            st.double_fist_remaining = 1;
            st.first_player_pick = Some(slot);
            return vec![(1.0, st)];
        }
        let (worlds, worlds_len) = self.belief.consistent_world_counts();
        if worlds_len == 0 {
            return Vec::new();
        }

        let mut picks = [0usize; 2];
        let mut picks_len = 0usize;
        if let Some(first) = self.first_player_pick {
            picks[picks_len] = first;
            picks_len += 1;
        }
        picks[picks_len] = slot;
        picks_len += 1;
        let picks_slice = &picks[..picks_len];

        let mut rem = [0usize; 3];
        let mut rem_len = 0usize;
        for (s, &intact) in self.glass_intact.iter().enumerate() {
            if intact && !picks_slice.contains(&s) {
                rem[rem_len] = s;
                rem_len += 1;
            }
        }

        let h_pct = u64::from(self.double_fist_proc_pct.min(100));
        let b_pct = if self.bell_of_confusion_active && rem_len >= 2 {
            u64::from(self.bell_proc_pct.min(100))
        } else {
            0
        };
        let rem_scale = if rem_len == 2 { 2u64 } else { 1u64 };

        // Exact outcome aggregation before cloning: for fixed `picks_slice` (and thus fixed
        // `self.glass_mult[ps]` and `self.slot_rule_mult(ps)`), `apply_cheer_outcomes` depends on
        // `(drinks, fam_picks, halve)` strictly via `(fam_turn_raw, fam_len, player_drank, halve)`.
        // Collapsing duplicate world x fam permutations cuts redundant clones and Turn-2 search
        // expansions 2x-6x while keeping post-cheer state distributions mathematically exact.
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct CheerKey {
            fam_turn_raw: i32,
            fam_len: u8,
            player_drank: [u8; 2],
            halve: bool,
        }
        struct GroupedCheer {
            key: CheerKey,
            weight: u64,
            drinks: [u8; 3],
            fam_picks: [usize; 2],
            fam_len: usize,
        }
        let mut grouped: Vec<GroupedCheer> = Vec::with_capacity(worlds_len * rem_len.max(1) * 2);

        let mut push_fam_branches = |drinks: [u8; 3], fam_picks: &[usize], base_weight: u64| {
            let mut fam_turn_raw = 0i32;
            for &fs in fam_picks {
                let d = data.drink(drinks[fs] as usize);
                fam_turn_raw +=
                    self.preview_fam_drink_delta(d, self.slot_rule_mult(fs), self.glass_mult[fs]);
            }
            let mut player_drank = [0u8; 2];
            for (idx, &ps) in picks_slice.iter().take(2).enumerate() {
                player_drank[idx] = drinks[ps];
            }
            let mut fp_arr = [0usize; 2];
            let fp_len = fam_picks.len().min(2);
            fp_arr[..fp_len].copy_from_slice(&fam_picks[..fp_len]);

            for (halve, hw) in [(true, h_pct), (false, 100 - h_pct)] {
                if hw == 0 {
                    continue;
                }
                let weight = base_weight * hw;
                let key = CheerKey {
                    fam_turn_raw,
                    fam_len: fp_len as u8,
                    player_drank,
                    halve,
                };
                if let Some(entry) = grouped.iter_mut().find(|e| e.key == key) {
                    entry.weight += weight;
                } else {
                    grouped.push(GroupedCheer {
                        key,
                        weight,
                        drinks,
                        fam_picks: fp_arr,
                        fam_len: fp_len,
                    });
                }
            }
        };

        for &(drinks, world_mult) in &worlds[..worlds_len] {
            let wm = u64::from(world_mult);
            if b_pct > 0 {
                push_fam_branches(drinks, &rem[..rem_len], wm * b_pct * rem_scale);
            }
            if b_pct < 100 {
                let w_one = wm * (100 - b_pct);
                if rem_len == 0 {
                    push_fam_branches(drinks, &[], w_one * rem_scale);
                } else if rem_len == 2
                    && drinks[rem[0]] == drinks[rem[1]]
                    && self.glass_mult[rem[0]] == self.glass_mult[rem[1]]
                    && self.slot_rule_mult(rem[0]) == self.slot_rule_mult(rem[1])
                {
                    push_fam_branches(drinks, &[rem[0]], w_one * rem_scale);
                } else {
                    for &f_pick in &rem[..rem_len] {
                        push_fam_branches(drinks, &[f_pick], w_one);
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(grouped.len());
        for entry in grouped {
            let mut st = self.clone();
            st.glass_drinks = entry.drinks;
            st.first_player_pick = None;
            st.rng = Rng::new(root_crn);
            st.apply_cheer_outcomes_inner(
                data,
                &entry.fam_picks[..entry.fam_len],
                picks_slice,
                entry.key.halve,
                true,
                None,
            );
            push_with_deferred_empty_lose_trip(data, entry.weight as f64, st, &mut out);
        }
        out
    }
}

fn push_with_deferred_empty_lose_trip(
    data: &GameData,
    weight: f64,
    mut st: ChallengeState,
    out: &mut Vec<(f64, ChallengeState)>,
) {
    if st.phase == Phase::SoulShop
        && st.shop_is_lose
        && st.shop_offers.iter().all(Option::is_none)
        && st.trip_death_pending
    {
        let p_td = f64::from(data.trip_death_chance.clamp(0.0, 1.0));
        if p_td > 0.0 {
            let mut death_st = st.clone();
            death_st.trip_death_pending = false;
            death_st.shop_is_lose = false;
            death_st.shop_searches_left = 0;
            death_st.phase = Phase::Terminal { cleared: false };
            out.push((weight * p_td, death_st));
        }
        if p_td < 1.0 {
            st.trip_death_pending = false;
            st.finish_shop_phase(data, None);
            out.push((weight * (1.0 - p_td), st));
        }
    } else {
        out.push((weight, st));
    }
}

fn select_fam_weights<K: Copy>(raw: Vec<(K, f64, f64)>) -> Vec<(K, f64)> {
    let use_mod = raw
        .iter()
        .any(|&(_, _, mod_w)| mod_w.is_finite() && mod_w > 0.0);
    raw.into_iter()
        .filter_map(|(key, base_w, mod_w)| {
            let w = if use_mod { mod_w } else { base_w };
            (w.is_finite() && w > 0.0).then_some((key, w))
        })
        .collect()
}

fn eval_fam_weight(fam_alc: i32, fam_max: i32, base_w: f32, scaling: WeightScaling) -> f64 {
    let w = f64::from(base_w);
    match scaling {
        WeightScaling::None => w,
        WeightScaling::FamAlcoholRatio => {
            w * (f64::from(fam_alc) / f64::from(fam_max.max(1))).clamp(0.0, 1.0)
        }
        WeightScaling::FamAlcoholHalfDouble => {
            if 2 * fam_alc >= fam_max {
                w * 2.0
            } else {
                w
            }
        }
    }
}

const FAM_BRANCH_BOOST_EXP: i32 = 512;

#[derive(Clone, Copy, Debug)]
struct Dd(f64, f64);

#[inline]
fn f64_exp(x: f64) -> i32 {
    debug_assert!(x.is_finite() && x > 0.0);
    ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023
}

#[inline]
fn scale_by_pow2(mut x: f64, mut shift: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    while shift > 1023 {
        x *= f64::from_bits(2046u64 << 52);
        shift -= 1023;
    }
    while shift < -1022 {
        let cur_exp = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
        let step = if cur_exp > -1022 {
            (-1022 - cur_exp).max(-1022)
        } else {
            -512
        };
        x *= f64::from_bits(((step + 1023) as u64) << 52);
        shift -= step;
        if x == 0.0 {
            return x;
        }
    }
    x * f64::from_bits(((shift + 1023) as u64) << 52)
}

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    Dd(s, e)
}

#[inline]
fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.0, b.0);
    let t = two_sum(a.1, b.1);
    let c = s.1 + t.0;
    let v = two_sum(s.0, c);
    let w = t.1 + v.1;
    two_sum(v.0, w)
}

#[inline]
fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = a.0 * b.0;
    let e = a.0.mul_add(b.0, -p) + (a.0 * b.1 + a.1 * b.0);
    two_sum(p, e)
}

#[inline]
fn dd_div(a: Dd, b: Dd) -> Dd {
    let q1 = a.0 / b.0;
    let m1 = dd_mul(Dd(q1, 0.0), b);
    let r1 = dd_add(a, Dd(-m1.0, -m1.1));
    let q2 = r1.0 / b.0;
    let m2 = dd_mul(Dd(q2, 0.0), b);
    let r2 = dd_add(r1, Dd(-m2.0, -m2.1));
    let q3 = r2.0 / b.0;
    dd_add(two_sum(q1, q2), Dd(q3, 0.0))
}

#[inline]
fn dd_scale_pow2(a: Dd, shift: i32) -> Dd {
    Dd(scale_by_pow2(a.0, shift), scale_by_pow2(a.1, shift))
}

fn dd_sum_f64s(vals: &mut [f64]) -> Dd {
    vals.sort_unstable_by(|a, b| a.abs().total_cmp(&b.abs()).then_with(|| a.total_cmp(b)));
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for &x in vals.iter() {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    two_sum(sum, comp)
}

fn dd_sum_slice(dds: &[Dd]) -> Dd {
    let mut vals = Vec::with_capacity(dds.len() * 2);
    for &d in dds {
        vals.push(d.0);
        if d.1 != 0.0 {
            vals.push(d.1);
        }
    }
    dd_sum_f64s(&mut vals)
}

#[inline]
fn emit_boosted_dd(w: Dd, w_shift: i32, mass_boost: Dd, sum_scaled: Dd) -> Dd {
    if mass_boost.0 >= 1.0 {
        dd_mul(
            dd_scale_pow2(w, w_shift + FAM_BRANCH_BOOST_EXP),
            dd_div(dd_scale_pow2(mass_boost, -FAM_BRANCH_BOOST_EXP), sum_scaled),
        )
    } else {
        dd_mul(dd_scale_pow2(w, w_shift), dd_div(mass_boost, sum_scaled))
    }
}

#[inline]
fn dd_unboost_with_exact(dd: Dd, resolve_exact: impl FnOnce(u64) -> u64) -> Dd {
    const MIN_NORMAL_BOOST: f64 = f64::from_bits(((-510 + 1023) as u64) << 52);
    const MIDPOINT_GUARD: f64 = 1.0 / ((1u64 << 20) as f64);
    let dd = two_sum(dd.0, dd.1);
    if !dd.0.is_finite() || dd.0 <= 0.0 {
        return Dd(0.0, 0.0);
    }
    if dd.0 >= MIN_NORMAL_BOOST {
        let hi = scale_by_pow2(dd.0, -FAM_BRANCH_BOOST_EXP);
        let lo = scale_by_pow2(dd.1, -FAM_BRANCH_BOOST_EXP);
        return two_sum(hi, lo);
    }
    let u_hi = scale_by_pow2(dd.0, 1074 - FAM_BRANCH_BOOST_EXP);
    let fl = u_hi.floor();
    let frac = u_hi - fl;
    let k_lo = fl as u64;
    let k = if (frac - 0.5).abs() < MIDPOINT_GUARD {
        resolve_exact(k_lo)
    } else if frac > 0.5 {
        k_lo + 1
    } else {
        k_lo
    };
    Dd(f64::from_bits(k), 0.0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u64>,
}

impl PartialOrd for BigUint {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BigUint {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.limbs.len().cmp(&other.limbs.len()).then_with(|| {
            for (a, b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
                let ord = a.cmp(b);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
            std::cmp::Ordering::Equal
        })
    }
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn add_shifted_u64(&mut self, v: u64, bit_shift: usize) {
        if v == 0 {
            return;
        }
        let word_shift = bit_shift / 64;
        let rem_shift = (bit_shift % 64) as u32;
        let lo = v << rem_shift;
        let hi = if rem_shift == 0 {
            0
        } else {
            v >> (64 - rem_shift)
        };
        let needed = word_shift + if hi != 0 { 2 } else { 1 };
        if self.limbs.len() < needed {
            self.limbs.resize(needed, 0);
        }
        let mut idx = word_shift;
        let sum = self.limbs[idx] as u128 + lo as u128;
        self.limbs[idx] = sum as u64;
        let mut carry = sum >> 64;
        idx += 1;
        if hi != 0 {
            let sum = self.limbs[idx] as u128 + hi as u128 + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
        while carry != 0 {
            if idx >= self.limbs.len() {
                self.limbs.push(0);
            }
            let sum = self.limbs[idx] as u128 + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
        self.trim();
    }

    fn add_assign(&mut self, rhs: &Self) {
        if rhs.is_zero() {
            return;
        }
        if self.limbs.len() < rhs.limbs.len() {
            self.limbs.resize(rhs.limbs.len(), 0);
        }
        let mut carry = 0u128;
        for (i, &b) in rhs.limbs.iter().enumerate() {
            let sum = self.limbs[i] as u128 + b as u128 + carry;
            self.limbs[i] = sum as u64;
            carry = sum >> 64;
        }
        let mut idx = rhs.limbs.len();
        while carry != 0 {
            if idx >= self.limbs.len() {
                self.limbs.push(0);
            }
            let sum = self.limbs[idx] as u128 + carry;
            self.limbs[idx] = sum as u64;
            carry = sum >> 64;
            idx += 1;
        }
    }

    fn add(&self, rhs: &Self) -> Self {
        let mut out = self.clone();
        out.add_assign(rhs);
        out
    }

    fn sub(&self, rhs: &Self) -> Self {
        debug_assert!(self >= rhs);
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0u128;
        for (i, &a) in self.limbs.iter().enumerate() {
            let b = rhs.limbs.get(i).copied().unwrap_or(0) as u128;
            let cur = a as u128;
            if cur >= b + borrow {
                out.push((cur - b - borrow) as u64);
                borrow = 0;
            } else {
                out.push(((1u128 << 64) + cur - b - borrow) as u64);
                borrow = 1;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn mul_u64(&self, m: u64) -> Self {
        if self.is_zero() || m == 0 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.limbs.len() + 1);
        let mut carry = 0u128;
        let m128 = m as u128;
        for &a in &self.limbs {
            let prod = a as u128 * m128 + carry;
            out.push(prod as u64);
            carry = prod >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        Self { limbs: out }
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + rhs.limbs.len()];
        for (i, &a) in self.limbs.iter().enumerate() {
            if a == 0 {
                continue;
            }
            let a128 = a as u128;
            let mut carry = 0u128;
            for (j, &b) in rhs.limbs.iter().enumerate() {
                let idx = i + j;
                let prod = out[idx] as u128 + a128 * b as u128 + carry;
                out[idx] = prod as u64;
                carry = prod >> 64;
            }
            let mut idx = i + rhs.limbs.len();
            while carry != 0 {
                let sum = out[idx] as u128 + carry;
                out[idx] = sum as u64;
                carry = sum >> 64;
                idx += 1;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shl(&self, bits: usize) -> Self {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let rem_shift = (bits % 64) as u32;
        let mut out = vec![0u64; self.limbs.len() + word_shift + usize::from(rem_shift != 0)];
        if rem_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &a) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (a << rem_shift) | carry;
                carry = a >> (64 - rem_shift);
            }
            if carry != 0 {
                out[word_shift + self.limbs.len()] = carry;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn pow32(&self) -> Self {
        let mut cur = self.mul(self); // ^2
        cur = cur.mul(&cur); // ^4
        cur = cur.mul(&cur); // ^8
        cur = cur.mul(&cur); // ^16
        cur.mul(&cur) // ^32
    }
}

#[inline]
fn f64_to_dyadic(x: f64) -> (u64, i32) {
    debug_assert!(x.is_finite() && x > 0.0);
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp) = if exp_bits == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), exp_bits - 1023 - 52)
    };
    let tz = mant.trailing_zeros();
    (mant >> tz, exp + tz as i32)
}

fn exact_round_subnormal(num: &BigUint, den: &BigUint, p_shift: usize, k_lo: u64) -> u64 {
    if num.is_zero() || den.is_zero() {
        return 0;
    }
    let rhs_base = den.mul_u64(2 * k_lo + 1);
    let ord = if p_shift <= 1075 {
        num.shl(1075 - p_shift).cmp(&rhs_base)
    } else {
        num.cmp(&rhs_base.shl(p_shift - 1075))
    };
    match ord {
        std::cmp::Ordering::Greater => k_lo + 1,
        std::cmp::Ordering::Less => k_lo,
        std::cmp::Ordering::Equal => {
            if (k_lo & 1) == 1 {
                k_lo + 1
            } else {
                k_lo
            }
        }
    }
}

struct ExactFamContext {
    single_entries: Vec<(usize, i32, BigUint)>,
    rule_ranges: Vec<(usize, usize, usize, BigUint)>,
    s_total: BigUint,
    c_total: BigUint,
    s2_32: BigUint,
    d_32: BigUint,
    n_succ: BigUint,
    fixed_entries: Vec<([usize; 2], i32, BigUint)>,
    f_total: BigUint,
    r_total: BigUint,
    t_total: BigUint,
    p_num: BigUint,
    p_one_minus: BigUint,
    p_shift: usize,
    force_combo_fixed: bool,
}

impl ExactFamContext {
    fn new(
        raw_singles: &[(usize, i32, f64)],
        raw_fixed: &[([usize; 2], i32, f64)],
        rand_weights: &[f64],
        eff_p_combo: f64,
        force_combo_fixed: bool,
    ) -> Self {
        let mut s_dy: Vec<(usize, i32, u64, i32)> = raw_singles
            .iter()
            .filter(|&&(_, _, w)| w.is_finite() && w > 0.0)
            .map(|&(sk, c, w)| {
                let (m, e) = f64_to_dyadic(w);
                (sk, c, m, e)
            })
            .collect();
        s_dy.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let e_s = s_dy.iter().map(|t| t.3).min().unwrap_or(0);
        let mut single_entries: Vec<(usize, i32, BigUint)> = Vec::with_capacity(s_dy.len());
        let mut si = 0usize;
        while si < s_dy.len() {
            let key = (s_dy[si].0, s_dy[si].1);
            let mut acc = BigUint::zero();
            while si < s_dy.len() && (s_dy[si].0, s_dy[si].1) == key {
                acc.add_shifted_u64(s_dy[si].2, (s_dy[si].3 - e_s) as usize);
                si += 1;
            }
            if !acc.is_zero() {
                single_entries.push((key.0, key.1, acc));
            }
        }
        let mut rule_ranges: Vec<(usize, usize, usize, BigUint)> =
            Vec::with_capacity(NUM_FAM_SKILLS);
        let mut s_total = BigUint::zero();
        let mut ri = 0usize;
        while ri < single_entries.len() {
            let sk = single_entries[ri].0;
            let start = ri;
            let mut acc = BigUint::zero();
            while ri < single_entries.len() && single_entries[ri].0 == sk {
                acc.add_assign(&single_entries[ri].2);
                ri += 1;
            }
            s_total.add_assign(&acc);
            rule_ranges.push((sk, start, ri, acc));
        }
        let mut c_total = BigUint::zero();
        for &(u, _, _, ref wu) in &rule_ranges {
            for &(v, _, _, ref wv) in &rule_ranges {
                if fam_rules_compatible(u, v) {
                    c_total.add_assign(&wu.mul(wv));
                }
            }
        }
        let (s2_32, d_32, n_succ) = if !c_total.is_zero() {
            let s2 = s_total.mul(&s_total);
            let s2_32 = s2.pow32();
            let d_32 = s2.sub(&c_total).pow32();
            let n_succ = s2_32.sub(&d_32);
            (s2_32, d_32, n_succ)
        } else {
            (BigUint::from_u64(1), BigUint::from_u64(1), BigUint::zero())
        };

        let mut f_dy: Vec<([usize; 2], i32, u64, i32)> = raw_fixed
            .iter()
            .filter(|&&(_, _, w)| w.is_finite() && w > 0.0)
            .map(|&(p, c, w)| {
                let (m, e) = f64_to_dyadic(w);
                (p, c, m, e)
            })
            .collect();
        f_dy.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let r_dy: Vec<(u64, i32)> = rand_weights
            .iter()
            .copied()
            .filter(|&w| w.is_finite() && w > 0.0)
            .map(f64_to_dyadic)
            .collect();
        let e_c = f_dy
            .iter()
            .map(|t| t.3)
            .chain(r_dy.iter().map(|t| t.1))
            .min()
            .unwrap_or(0);
        let mut fixed_entries: Vec<([usize; 2], i32, BigUint)> = Vec::with_capacity(f_dy.len());
        let mut f_total = BigUint::zero();
        let mut fi = 0usize;
        while fi < f_dy.len() {
            let key = (f_dy[fi].0, f_dy[fi].1);
            let mut acc = BigUint::zero();
            while fi < f_dy.len() && (f_dy[fi].0, f_dy[fi].1) == key {
                acc.add_shifted_u64(f_dy[fi].2, (f_dy[fi].3 - e_c) as usize);
                fi += 1;
            }
            if !acc.is_zero() {
                f_total.add_assign(&acc);
                fixed_entries.push((key.0, key.1, acc));
            }
        }
        let mut r_total = BigUint::zero();
        for &(m, e) in &r_dy {
            r_total.add_shifted_u64(m, (e - e_c) as usize);
        }
        let t_total = f_total.add(&r_total);

        let (p_num, p_one_minus, p_shift) = if eff_p_combo <= 0.0 {
            (BigUint::zero(), BigUint::from_u64(1), 0)
        } else if eff_p_combo >= 1.0 {
            (BigUint::from_u64(1), BigUint::zero(), 0)
        } else {
            let (pm, pe) = f64_to_dyadic(eff_p_combo);
            debug_assert!(pe <= 0);
            let sh = (-pe) as usize;
            let p_num = BigUint::from_u64(pm);
            let p_one_minus = BigUint::from_u64(1).shl(sh).sub(&p_num);
            (p_num, p_one_minus, sh)
        };

        Self {
            single_entries,
            rule_ranges,
            s_total,
            c_total,
            s2_32,
            d_32,
            n_succ,
            fixed_entries,
            f_total,
            r_total,
            t_total,
            p_num,
            p_one_minus,
            p_shift,
            force_combo_fixed,
        }
    }

    fn rule_range(&self, sk: usize) -> Option<(usize, usize, &BigUint)> {
        self.rule_ranges
            .iter()
            .find(|r| r.0 == sk)
            .map(|r| (r.1, r.2, &r.3))
    }

    fn rand_bucket_z_with_cursor(
        &self,
        u: usize,
        v: usize,
        target_cost: i32,
        pct: i32,
        cursor: &mut Option<ExactRandCursor>,
    ) -> BigUint {
        let (Some((us, ue, wu)), Some((vs, ve, wv))) = (self.rule_range(u), self.rule_range(v))
        else {
            return BigUint::zero();
        };
        let (c_min, c_max) = if pct >= 0 {
            (
                fam_random_pair_cost(self.single_entries[us].1, self.single_entries[vs].1, pct),
                fam_random_pair_cost(
                    self.single_entries[ue - 1].1,
                    self.single_entries[ve - 1].1,
                    pct,
                ),
            )
        } else {
            (
                fam_random_pair_cost(
                    self.single_entries[ue - 1].1,
                    self.single_entries[ve - 1].1,
                    pct,
                ),
                fam_random_pair_cost(self.single_entries[us].1, self.single_entries[vs].1, pct),
            )
        };
        if target_cost < c_min || target_cost > c_max {
            return BigUint::zero();
        }
        if c_min == c_max {
            return wu.mul(wv);
        }
        let n_u = ue - us;
        let n_v = ve - vs;
        let swap = n_u > n_v || (n_u == n_v && u > v);
        let (a_slice, b_slice) = if swap {
            (&self.single_entries[vs..ve], &self.single_entries[us..ue])
        } else {
            (&self.single_entries[us..ue], &self.single_entries[vs..ve])
        };
        let a_len = a_slice.len();
        let b_len = b_slice.len();
        let idx_a = |p: usize| if pct > 0 { p } else { a_len - 1 - p };
        let idx_b = |q: usize| if pct > 0 { q } else { b_len - 1 - q };
        let pair_cost = |p: usize, q: usize| {
            fam_random_pair_cost(a_slice[idx_a(p)].1, b_slice[idx_b(q)].1, pct)
        };
        let lower_bound_b = |p: usize, min_cost: i32| -> usize {
            let mut lo = 0usize;
            let mut hi = b_len;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if pair_cost(p, mid) < min_cost {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        let drain_exact_heap =
            |heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(i32, usize, usize)>>| {
                let mut z = BigUint::zero();
                let mut cur_p: Option<usize> = None;
                let mut row_b = BigUint::zero();
                while heap
                    .peek()
                    .is_some_and(|&std::cmp::Reverse((c, _, _))| c <= target_cost)
                {
                    let Some(std::cmp::Reverse((c, p, q))) = heap.pop() else {
                        break;
                    };
                    if c == target_cost {
                        if cur_p == Some(p) {
                            row_b.add_assign(&b_slice[idx_b(q)].2);
                        } else {
                            if let Some(prev_p) = cur_p {
                                z.add_assign(&a_slice[idx_a(prev_p)].2.mul(&row_b));
                            }
                            cur_p = Some(p);
                            row_b = b_slice[idx_b(q)].2.clone();
                        }
                    }
                    if q + 1 < b_len {
                        let nc = pair_cost(p, q + 1);
                        heap.push(std::cmp::Reverse((nc, p, q + 1)));
                    }
                }
                if let Some(prev_p) = cur_p {
                    z.add_assign(&a_slice[idx_a(prev_p)].2.mul(&row_b));
                }
                z
            };

        let state = cursor.get_or_insert_with(|| {
            if a_len == 1 {
                ExactRandCursor::Linear { next_q: None }
            } else {
                ExactRandCursor::TwoPointer { queries: 0 }
            }
        });
        match state {
            ExactRandCursor::Linear { next_q } => {
                let mut q = match *next_q {
                    Some(prev) => prev,
                    None => lower_bound_b(0, target_cost),
                };
                let mut row_b = BigUint::zero();
                while q < b_len {
                    let c = pair_cost(0, q);
                    if c < target_cost {
                        q += 1;
                    } else if c == target_cost {
                        row_b.add_assign(&b_slice[idx_b(q)].2);
                        q += 1;
                    } else {
                        break;
                    }
                }
                *next_q = Some(q);
                if row_b.is_zero() {
                    BigUint::zero()
                } else {
                    a_slice[idx_a(0)].2.mul(&row_b)
                }
            }
            ExactRandCursor::TwoPointer { queries } => {
                let heap_log = u128::from(usize::BITS - a_len.leading_zeros());
                let next_queries = queries.saturating_add(1);
                let scan_work = (next_queries as u128).saturating_mul((a_len + b_len) as u128);
                let heap_work = (a_len as u128)
                    .saturating_mul(b_len as u128)
                    .saturating_mul(heap_log);
                if scan_work <= heap_work {
                    *queries = next_queries;
                    let mut z = BigUint::zero();
                    let mut j_lo = b_len;
                    let mut j_hi = b_len;
                    for p in 0..a_len {
                        let i = idx_a(p);
                        let ca = a_slice[i].1;
                        while j_hi > 0
                            && fam_random_pair_cost(ca, b_slice[idx_b(j_hi - 1)].1, pct)
                                > target_cost
                        {
                            j_hi -= 1;
                        }
                        if j_hi == 0 {
                            break;
                        }
                        if j_lo > j_hi {
                            j_lo = j_hi;
                        }
                        while j_lo > 0
                            && fam_random_pair_cost(ca, b_slice[idx_b(j_lo - 1)].1, pct)
                                >= target_cost
                        {
                            j_lo -= 1;
                        }
                        if j_lo < j_hi {
                            let mut row_b = BigUint::zero();
                            for q in j_lo..j_hi {
                                row_b.add_assign(&b_slice[idx_b(q)].2);
                            }
                            z.add_assign(&a_slice[i].2.mul(&row_b));
                        }
                    }
                    z
                } else {
                    let mut heap: std::collections::BinaryHeap<
                        std::cmp::Reverse<(i32, usize, usize)>,
                    > = std::collections::BinaryHeap::with_capacity(a_len);
                    for p in 0..a_len {
                        let q0 = lower_bound_b(p, target_cost);
                        if q0 < b_len {
                            let c = pair_cost(p, q0);
                            heap.push(std::cmp::Reverse((c, p, q0)));
                        }
                    }
                    let z = drain_exact_heap(&mut heap);
                    *state = ExactRandCursor::Heap { heap };
                    z
                }
            }
            ExactRandCursor::Heap { heap } => drain_exact_heap(heap),
        }
    }

    fn round_rand_succ_total(&self, k_lo: u64) -> u64 {
        if self.p_num.is_zero()
            || self.t_total.is_zero()
            || self.r_total.is_zero()
            || self.c_total.is_zero()
            || self.n_succ.is_zero()
        {
            return 0;
        }
        let num = self.p_num.mul(&self.r_total).mul(&self.n_succ);
        let den = self.t_total.mul(&self.s2_32);
        exact_round_subnormal(&num, &den, self.p_shift, k_lo)
    }

    fn round_single(&self, skill_idx: usize, change_cost: i32, k_lo: u64) -> u64 {
        let Ok(idx) = self
            .single_entries
            .binary_search_by_key(&(skill_idx, change_cost), |e| (e.0, e.1))
        else {
            return 0;
        };
        let w_k = &self.single_entries[idx].2;
        if self.force_combo_fixed || self.s_total.is_zero() || w_k.is_zero() {
            return 0;
        }
        if self.p_num.is_zero() || self.t_total.is_zero() {
            let num = self.p_one_minus.mul(w_k);
            return exact_round_subnormal(&num, &self.s_total, self.p_shift, k_lo);
        }
        let t_s2 = self.t_total.mul(&self.s2_32);
        let mass = self
            .p_one_minus
            .mul(&t_s2)
            .add(&self.p_num.mul(&self.r_total).mul(&self.d_32));
        let num = mass.mul(w_k);
        let den = t_s2.mul(&self.s_total);
        exact_round_subnormal(&num, &den, self.p_shift, k_lo)
    }

    fn round_combo_terms(&self, f_k: &BigUint, z_k: &BigUint, k_lo: u64) -> u64 {
        if self.p_num.is_zero() || self.t_total.is_zero() {
            return 0;
        }
        let has_fix = !f_k.is_zero() && !self.f_total.is_zero();
        let has_rand = !z_k.is_zero()
            && !self.r_total.is_zero()
            && !self.c_total.is_zero()
            && !self.n_succ.is_zero();
        match (has_fix, has_rand) {
            (false, false) => 0,
            (true, false) => {
                if self.force_combo_fixed {
                    let f_branch = self
                        .f_total
                        .mul(&self.s2_32)
                        .add(&self.r_total.mul(&self.d_32));
                    let num = self.p_num.mul(&f_branch).mul(f_k);
                    let den = self.t_total.mul(&self.s2_32).mul(&self.f_total);
                    exact_round_subnormal(&num, &den, self.p_shift, k_lo)
                } else {
                    let num = self.p_num.mul(f_k);
                    exact_round_subnormal(&num, &self.t_total, self.p_shift, k_lo)
                }
            }
            (false, true) => {
                let num = self.p_num.mul(&self.r_total).mul(&self.n_succ).mul(z_k);
                let den = self.t_total.mul(&self.s2_32).mul(&self.c_total);
                exact_round_subnormal(&num, &den, self.p_shift, k_lo)
            }
            (true, true) => {
                let r_succ_z = self.r_total.mul(&self.n_succ).mul(z_k);
                if self.force_combo_fixed {
                    let f_branch = self
                        .f_total
                        .mul(&self.s2_32)
                        .add(&self.r_total.mul(&self.d_32));
                    let inner = f_branch
                        .mul(f_k)
                        .mul(&self.c_total)
                        .add(&r_succ_z.mul(&self.f_total));
                    let num = self.p_num.mul(&inner);
                    let den = self
                        .t_total
                        .mul(&self.s2_32)
                        .mul(&self.f_total)
                        .mul(&self.c_total);
                    exact_round_subnormal(&num, &den, self.p_shift, k_lo)
                } else {
                    let inner = f_k.mul(&self.s2_32).mul(&self.c_total).add(&r_succ_z);
                    let num = self.p_num.mul(&inner);
                    let den = self.t_total.mul(&self.s2_32).mul(&self.c_total);
                    exact_round_subnormal(&num, &den, self.p_shift, k_lo)
                }
            }
        }
    }

    fn round_direction_standalone(&self, u: usize, v: usize, k_lo: u64) -> u64 {
        let (Some((_, _, wu)), Some((_, _, wv))) = (self.rule_range(u), self.rule_range(v)) else {
            return 0;
        };
        let z = wu.mul(wv);
        self.round_combo_terms(&BigUint::zero(), &z, k_lo)
    }

    fn round_combo_standalone_cursor(
        &self,
        u: usize,
        v: usize,
        cost: i32,
        pct: i32,
        k_lo: u64,
        cursor: &mut Option<ExactRandCursor>,
    ) -> u64 {
        let z = self.rand_bucket_z_with_cursor(u, v, cost, pct, cursor);
        self.round_combo_terms(&BigUint::zero(), &z, k_lo)
    }

    fn round_combo_with_fixed_cursor(
        &self,
        pair: [usize; 2],
        cost: i32,
        pct: i32,
        k_lo: u64,
        cursor: &mut Option<ExactRandCursor>,
    ) -> u64 {
        let f_k = self
            .fixed_entries
            .binary_search_by_key(&(pair, cost), |e| (e.0, e.1))
            .map(|idx| self.fixed_entries[idx].2.clone())
            .unwrap_or_else(|_| BigUint::zero());
        let z = if !self.r_total.is_zero()
            && !self.c_total.is_zero()
            && !self.n_succ.is_zero()
            && fam_rules_compatible(pair[0], pair[1])
        {
            self.rand_bucket_z_with_cursor(pair[0], pair[1], cost, pct, cursor)
        } else {
            BigUint::zero()
        };
        self.round_combo_terms(&f_k, &z, k_lo)
    }
}

enum ExactRandCursor {
    Linear {
        next_q: Option<usize>,
    },
    TwoPointer {
        queries: usize,
    },
    Heap {
        heap: std::collections::BinaryHeap<std::cmp::Reverse<(i32, usize, usize)>>,
    },
}

#[inline]
fn dd_pair_mass(pair_scale_boost: Dd, a: Dd, b: Dd) -> Dd {
    let (hi, lo) = if a
        .0
        .total_cmp(&b.0)
        .then_with(|| a.1.total_cmp(&b.1))
        .is_ge()
    {
        (a, b)
    } else {
        (b, a)
    };
    dd_mul(dd_mul(pair_scale_boost, hi), lo)
}

fn accumulate_rand_pairs_for_cost(
    a: (&[(usize, i32, Dd)], &[Dd]),
    b: (&[(usize, i32, Dd)], &[Dd]),
    pct: i32,
    target_cost: i32,
    pair_scale_boost: Dd,
    acc: &mut Dd,
) {
    let (a_singles, a_sw) = a;
    let (b_singles, b_sw) = b;
    let a_len = a_singles.len();
    let b_len = b_singles.len();
    if a_len == 0 || b_len == 0 {
        return;
    }
    // When pct < 0, `fam_random_pair_cost` is non-increasing in both costs, so reversing both
    // indices makes it monotonically non-decreasing in canonical `(p, q)` coordinates.
    let idx_a = |p: usize| if pct > 0 { p } else { a_len - 1 - p };
    let idx_b = |q: usize| if pct > 0 { q } else { b_len - 1 - q };
    let mut bucket_acc = Dd(0.0, 0.0);
    let mut matched = false;
    let mut j_lo = b_len;
    let mut j_hi = b_len;
    for p in 0..a_len {
        let i = idx_a(p);
        let ca = a_singles[i].1;
        while j_hi > 0 && fam_random_pair_cost(ca, b_singles[idx_b(j_hi - 1)].1, pct) > target_cost
        {
            j_hi -= 1;
        }
        if j_hi == 0 {
            break;
        }
        if j_lo > j_hi {
            j_lo = j_hi;
        }
        while j_lo > 0 && fam_random_pair_cost(ca, b_singles[idx_b(j_lo - 1)].1, pct) >= target_cost
        {
            j_lo -= 1;
        }
        for q in j_lo..j_hi {
            let j = idx_b(q);
            let contrib = dd_pair_mass(pair_scale_boost, a_sw[i], b_sw[j]);
            if matched {
                bucket_acc = dd_add(bucket_acc, contrib);
            } else {
                bucket_acc = contrib;
                matched = true;
            }
        }
    }
    if matched {
        *acc = dd_add(*acc, bucket_acc);
    }
}

// Streaming K-way merge over sorted cost lists (or a single linear pass when `a.0.len() == 1`).
// Uses `O(a.0.len())` memory and discards non-target or zero-after-unboost cost buckets immediately.
fn stream_rand_pairs_by_cost(
    a: (&[(usize, i32, Dd)], &[Dd]),
    b: (&[(usize, i32, Dd)], &[Dd]),
    pct: i32,
    pair_scale_boost: Dd,
    targets: Option<&[i32]>,
    mut on_bucket: impl FnMut(i32, Dd),
) {
    let (a_singles, a_sw) = a;
    let (b_singles, b_sw) = b;
    let a_len = a_singles.len();
    let b_len = b_singles.len();
    if a_len == 0 || b_len == 0 || targets.is_some_and(<[i32]>::is_empty) {
        return;
    }
    let idx_a = |p: usize| if pct > 0 { p } else { a_len - 1 - p };
    let idx_b = |q: usize| if pct > 0 { q } else { b_len - 1 - q };
    let pair_cost = |p: usize, q: usize| {
        fam_random_pair_cost(a_singles[idx_a(p)].1, b_singles[idx_b(q)].1, pct)
    };
    let pair_mass =
        |p: usize, q: usize| dd_pair_mass(pair_scale_boost, a_sw[idx_a(p)], b_sw[idx_b(q)]);
    let lower_bound_b = |p: usize, min_cost: i32| -> usize {
        let mut lo = 0usize;
        let mut hi = b_len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pair_cost(p, mid) < min_cost {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let mut fc_idx = 0usize;
    let mut cur_cost: Option<i32> = None;
    let mut cur_acc = Dd(0.0, 0.0);
    let mut visit = |c: i32, p: usize, q: usize| -> bool {
        if let Some(ts) = targets {
            while fc_idx < ts.len() && ts[fc_idx] < c {
                fc_idx += 1;
            }
            if fc_idx == ts.len() {
                return false;
            }
            if ts[fc_idx] != c {
                return true;
            }
        }
        let contrib = pair_mass(p, q);
        if cur_cost == Some(c) {
            cur_acc = dd_add(cur_acc, contrib);
        } else {
            if let Some(prev_cost) = cur_cost {
                on_bucket(prev_cost, cur_acc);
            }
            cur_cost = Some(c);
            cur_acc = contrib;
        }
        true
    };
    if a_len == 1 {
        let q_start = match targets {
            Some(ts) => lower_bound_b(0, ts[0]),
            None => 0,
        };
        for q in q_start..b_len {
            let c = pair_cost(0, q);
            if !visit(c, 0, q) {
                break;
            }
        }
    } else {
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(i32, usize, usize)>> =
            std::collections::BinaryHeap::with_capacity(a_len);
        let min_t = targets.map(|ts| ts[0]);
        let max_t = targets.and_then(|ts| ts.last().copied());
        for p in 0..a_len {
            let q0 = match min_t {
                Some(mt) => lower_bound_b(p, mt),
                None => 0,
            };
            if q0 < b_len {
                let c = pair_cost(p, q0);
                if let Some(mx) = max_t
                    && c > mx
                {
                    if q0 == 0 {
                        break;
                    }
                    continue;
                }
                heap.push(std::cmp::Reverse((c, p, q0)));
            }
        }
        while let Some(std::cmp::Reverse((c, p, q))) = heap.pop() {
            if !visit(c, p, q) {
                break;
            }
            if q + 1 < b_len {
                let nc = pair_cost(p, q + 1);
                if max_t.is_none_or(|mx| nc <= mx) {
                    heap.push(std::cmp::Reverse((nc, p, q + 1)));
                }
            }
        }
    }
    if let Some(prev_cost) = cur_cost {
        on_bucket(prev_cost, cur_acc);
    }
}

fn fam_combo_entry_prob(
    table: &crate::data::FamTableDef,
    fam_alc: i32,
    fam_max: i32,
    force_combo: bool,
) -> f64 {
    if table.combos.is_empty() {
        0.0
    } else if force_combo {
        1.0
    } else {
        f64::from(table.combo_base_chance.clamp(0.0, 1.0))
            * (f64::from(fam_alc) / f64::from(fam_max.max(1))).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obs::OBS_DIM;

    #[test]
    fn data_loads_and_excludes_round_skip() {
        let data = GameData::load_default().expect("load data");
        assert_eq!(data.challenge.rounds.len(), 99);
        assert_eq!(data.drinks.len(), 12);
        assert_eq!(data.souls.len(), 54);
        assert_eq!(NUM_ACTIONS, 48);
        for i in 0..NUM_ACTIONS {
            let a = Action::from_index(i).unwrap();
            assert_eq!(a.to_index(), i);
        }
    }

    #[test]
    fn level4_milestone_rounds_match_exact_schedule() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        let mut milestones = Vec::new();
        for r in 1..=99 {
            st.round = r;
            if st.is_level4_milestone(&data) {
                milestones.push(r);
                assert_eq!(st.effective_fam_table_level(&data), 4);
            }
        }
        assert_eq!(milestones, vec![9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99]);
    }

    #[test]
    fn belief_tracks_check_and_heaven_or_hell_accurately() {
        // Two Hellmouth(0) and one Hellquila(1) -> slot 0..2 unknown initially
        let mut b = BoardBelief::from_dealt([0, 0, 1]);
        assert!(!b.is_slot_certain(0));
        let dist0 = b.slot_drink_distribution(0);
        assert!((dist0[0] - (2.0 / 3.0)).abs() < 1e-5);
        assert!((dist0[1] - (1.0 / 3.0)).abs() < 1e-5);

        // Reveal slot 0 is Hellmouth(0): remaining worlds keep Hellquila at slot 1 or 2
        b.observe_original_slot(0, 0);
        assert!(b.is_slot_certain(0));
        let dist1 = b.slot_drink_distribution(1);
        assert!((dist1[1] - 0.5).abs() < 1e-5);

        // Overwrite slot 1 with Water(2) via Heaven or Hell: slot 1 becomes certain Water,
        // without artificially constraining slot 2's identity from the original multiset!
        b.set_override(1, 2);
        assert!(b.is_slot_certain(1));
        assert!((b.slot_drink_distribution(1)[2] - 1.0).abs() < 1e-5);
        assert!((b.slot_drink_distribution(2)[1] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn heaven_or_hell_hit_rates_match_spec() {
        let data = GameData::load_default().unwrap();
        let hell_idx = data.hellspirytus_idx as u8;
        let expected = [0.50f32, 0.70, 1.00, 1.00];
        for rank in 0..4u8 {
            let mut hits = 0usize;
            let trials = 2000usize;
            for seed in 0..trials {
                let mut st = ChallengeState::new(&data, 100 + seed as u64);
                st.phase = Phase::TrickPhase;
                st.skill_ranks[TRICK_HEAVEN_OR_HELL] = rank;
                st.player_alcohol = 40;
                st.hand = HandBuf::from_slice(&[HandCard {
                    kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                    remain_turns: -1,
                    sealed: false,
                }]);
                st.apply_action(
                    &data,
                    Action::UseHeavenOrHell {
                        slot: 0,
                        want_hell: true,
                    },
                    None,
                );
                if st.glass_drinks[0] == hell_idx {
                    hits += 1;
                }
            }
            let rate = hits as f32 / trials as f32;
            assert!(
                (rate - expected[rank as usize]).abs() < 0.04,
                "rank {rank}: expected {}, got {rate}",
                expected[rank as usize]
            );
        }
    }

    #[test]
    fn cool_off_survives_three_uses_and_self_destructs_at_zero_max_ignoring_lp() {
        let data = GameData::load_default().unwrap();
        // Lv.1 base alcohol_max=15, Lv.1 Cool Off is -8 alc / -3 max -> 3 uses leave max=6 (alive).
        let mut st = ChallengeState::new(&data, 42);
        st.phase = Phase::TrickPhase;
        st.lp = 2;
        st.max_lp = 2;
        st.player_alcohol = 10;
        st.hand = HandBuf::from_slice(
            &[HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            }; 5],
        );
        for expected_max in [12, 9, 6, 3] {
            st.player_alcohol = 10;
            assert!(!st.cool_off_would_self_destruct(&data));
            st.apply_action(&data, Action::UseCoolOff, None);
            assert!(!st.is_terminal());
            assert_eq!(st.player_alcohol_max, expected_max);
        }
        // 5th use drives alcohol_max 3 -> 0 -> immediate END06 Game Over ignoring LP=2.
        st.player_alcohol = 10;
        assert!(st.cool_off_would_self_destruct(&data));
        st.apply_action(&data, Action::UseCoolOff, None);
        assert_eq!(st.player_alcohol_max, 0);
        assert_eq!(st.phase, Phase::Terminal { cleared: false });
        assert_eq!(st.lp, 2);
    }

    #[test]
    fn lose_retry_awards_xp_resets_both_to_zero_deals_fresh_hand_and_offers_cursed_soul() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 7);
        st.round = 10;
        st.player_level = 3; // max_lp=1, alc_max=17
        st.max_lp = 1;
        st.lp = 1;
        st.total_battle_xp = data.challenge_xp_bounds(3).0;
        st.run_alcohol_consumed = 20;
        st.fam_alcohol = 23;
        st.player_alcohol = 10; // >= 7 (17 - 10 femme penalty) busts, < 7 + 10 (no TripDeath overkill)
        st.round_femme_penalty = 10;
        st.recompute_player_alcohol_max(&data);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_CHECK as u8),
            remain_turns: -1,
            sealed: true,
        }]);
        st.handle_player_bust(&data, None);
        assert_eq!(st.round, 10);
        assert_eq!(st.lp, 0);
        assert_eq!(st.total_battle_xp, data.challenge_xp_bounds(3).0 + 20);
        assert_eq!(st.run_alcohol_consumed, 0);
        assert_eq!(st.fam_alcohol, 0);
        assert_eq!(st.player_alcohol, 0);
        assert_eq!(st.round_femme_penalty, 0);
        assert!(st.hand.is_empty());
        assert!(!st.trip_death_pending);
        assert_eq!(st.phase, Phase::SoulShop);
        assert!(st.shop_is_lose);
        let offer0 = st.shop_offers[0].expect("should offer Cursed Soul I");
        assert!(data.souls[offer0].soul_id.contains("ICE01"));

        // Losing while carrying enough run XP to cross Lv.6 regains +1 LP candle immediately.
        let mut st_lvl = ChallengeState::new(&data, 8);
        st_lvl.round = 10;
        st_lvl.player_level = 3;
        st_lvl.max_lp = 1;
        st_lvl.lp = 1;
        st_lvl.total_battle_xp = data.challenge_xp_bounds(3).0;
        st_lvl.run_alcohol_consumed = data.challenge_xp_bounds(6).0 - st_lvl.total_battle_xp;
        st_lvl.fam_alcohol = 19;
        st_lvl.handle_player_bust(&data, None);
        assert_eq!(st_lvl.player_level, 6);
        assert_eq!(st_lvl.max_lp, 2);
        assert_eq!(st_lvl.lp, 1); // 1 - 1 + (2 - 1) = 1
        // Leaving Lose shop performs full round reset and deals Lv.6 starting hand (TrickCount = 1).
        st_lvl.apply_action(&data, Action::LeaveSoulShop, None);
        assert_eq!(st_lvl.phase, Phase::BoardReroll);
        assert_eq!(st_lvl.turn_in_round, 1);
        assert_eq!(st_lvl.fam_alcohol, 0);
        assert_eq!(st_lvl.player_alcohol, 0);
        assert_eq!(st_lvl.hand.len(), data.player_level(6).trick_count as usize);
    }

    #[test]
    fn random_full_rollouts_never_panic_or_have_empty_masks() {
        let data = GameData::load_default().unwrap();
        let mut mask = [false; NUM_ACTIONS];
        let mut obs = [0.0f32; OBS_DIM];
        let mut rng = Rng::new(999);
        for ep in 0..50u64 {
            let mut st = ChallengeState::new(&data, ep + 1);
            let mut steps = 0usize;
            while !st.is_terminal() && steps < 10_000 {
                st.write_obs(&data, &mut obs);
                assert!(obs.iter().all(|v| v.is_finite()));
                st.legal_action_mask(&data, &mut mask);
                let legal: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &ok)| ok.then_some(i))
                    .collect();
                assert!(!legal.is_empty(), "empty legal mask in {:?}", st.phase);
                let pick = legal[rng.gen_range(legal.len())];
                st.step(&data, pick);
                steps += 1;
            }
            assert!(st.is_terminal());
        }
    }

    #[test]
    fn belief_chance_branches_probs_sum_to_one() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 123);
        st.phase = Phase::SelectGlass;
        let crn = st.root_crn_seed();
        let assert_valid_weights = |br: &[(f64, ChallengeState)], label: &str| -> f64 {
            assert!(!br.is_empty(), "empty branches for {label}");
            let mut sum = 0.0f64;
            for &(w, _) in br {
                assert!(w.is_finite() && w > 0.0, "{label}: invalid weight {w}");
                sum += w;
            }
            assert!(sum.is_finite() && sum > 0.0, "{label}: invalid sum {sum}");
            sum
        };
        let br_glass =
            st.belief_select_glass_branches(&data, Action::SelectGlass(1).to_index(), crn);
        assert_valid_weights(&br_glass, "select_glass");

        st.double_fist_remaining = 2;
        let br_df = st.belief_select_glass_branches(&data, Action::SelectGlass(0).to_index(), crn);
        assert_eq!(br_df.len(), 1);
        assert_eq!(br_df[0].1.double_fist_remaining, 1);
        let br_df2 =
            br_df[0]
                .1
                .belief_select_glass_branches(&data, Action::SelectGlass(2).to_index(), crn);
        assert_valid_weights(&br_df2, "select_glass_df2");

        // Verify belief_trick_branches, belief_board_reroll_branches, and analytical Fam rule branches.
        let mut st_t = ChallengeState::new(&data, 456);
        st_t.phase = Phase::TrickPhase;
        st_t.player_alcohol = 40;
        st_t.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_RESETTING_SHOT as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        st_t.skill_ranks = [2, 2, 2, 2, 2, 2, 2, 1, 2, 2]; // partial proc probs < 1.0
        let crn_t = st_t.root_crn_seed();
        for act in [
            Action::UseCheck(0).to_index(),
            Action::UseHeavenOrHell {
                slot: 0,
                want_hell: true,
            }
            .to_index(),
            Action::UseDoubleFist.to_index(),
            Action::UseBellOfConfusion.to_index(),
            Action::UseBreakthrough(0).to_index(),
            Action::UseResettingShot.to_index(),
        ] {
            let br = st_t.belief_trick_branches(&data, act, crn_t, 4);
            assert_valid_weights(&br, &format!("trick act={act}"));
        }

        let mut st_r = ChallengeState::new(&data, 789);
        st_r.phase = Phase::BoardReroll;
        let br_rr = st_r.belief_board_reroll_branches(
            &data,
            Action::RerollBoard.to_index(),
            st_r.root_crn_seed(),
            0x1111,
        );
        assert_eq!(br_rr.len(), data.deck_patterns.len());
        assert_valid_weights(&br_rr, "reroll");

        let mut st_f = ChallengeState::new(&data, 321);
        st_f.phase = Phase::FamRuleSuggest;
        st_f.set_pending_fam_rules(&[FAM_DOUBLE]);
        st_f.pending_fam_base_cost = 100;
        let crn_f = st_f.root_crn_seed();
        let br_fa = st_f.belief_fam_accept_branches(&data, crn_f, 0x3333);
        let br_fc: Vec<(f64, ChallengeState)> = st_f
            .belief_fam_change_branches(&data, crn_f)
            .into_iter()
            .map(|(w, _, s)| (w, s))
            .collect();
        assert_eq!(br_fa.len(), data.deck_patterns.len());
        assert_valid_weights(&br_fa, "fam_accept");
        assert_valid_weights(&br_fc, "fam_change");
    }

    #[test]
    fn breakthrough_exact_draw_branch_and_sudden_death_pattern_weights() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 999);
        st.round = 30;
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 0;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 100;
        let mouth = 0u8;
        st.glass_drinks = [mouth, mouth, mouth];
        st.glass_opened = [true; 3];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st.belief.observe_original_slot(0, mouth);
        st.belief.observe_original_slot(1, mouth);
        st.belief.observe_original_slot(2, mouth);
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_BREAKTHROUGH as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        st.skill_ranks[TRICK_BREAKTHROUGH] = 0; // partial draw chance (0 < pct < 100)
        let eff = st.effective_rank(&data, TRICK_BREAKTHROUGH) as usize;
        let pct = data.active_tricks[TRICK_BREAKTHROUGH].proc_percent[eff];
        let count = data.active_tricks[TRICK_BREAKTHROUGH].secondary_value[eff];
        if count > 0 && pct > 0 && pct < 100 {
            let br = st.belief_trick_branches(&data, Action::UseBreakthrough(0).to_index(), 77, 1);
            assert_eq!(br.len(), 2, "expected exact proc and non-proc branches");
            let total_w: f64 = br.iter().map(|(w, _)| *w).sum();
            assert!(total_w.is_finite() && total_w > 0.0);
            let p_expected = (pct as f64) * 0.01;
            assert!((br[0].0 / total_w - p_expected).abs() < 1e-12);
            assert!((br[1].0 / total_w - (1.0 - p_expected)).abs() < 1e-12);
            assert_ne!(br[0].1.hand.len(), br[1].1.hand.len());
        }

        // Sudden Death preserves deck pattern weights, while root_crn_seed
        // is invariant to coins and varies across sequential rerolls.
        st.phase = Phase::BoardReroll;
        st.add_active_fam_rule(FAM_SUDDEN_DEATH);
        let crn1 = st.root_crn_seed();
        st.coins += 500;
        assert_eq!(crn1, st.root_crn_seed());
        st.reroll_count += 3;
        assert_ne!(crn1, st.root_crn_seed());
        let sd_br = st.deal_stratified_next_boards(&data, crn1, 0x1111);
        assert_eq!(sd_br.len(), 4);
        let sd_sum: f64 = sd_br.iter().map(|(w, _)| *w).sum();
        assert!(sd_sum.is_finite() && sd_sum > 0.0);
        for ((w, _), expected) in sd_br.iter().zip([0.45, 0.45, 0.05, 0.05]) {
            assert!((*w / sd_sum - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn obs_detects_femmes_blessing_and_double_fist_bust() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // Alc +1
        let quila = 1u8; // Alc +5
        let mut obs = [0.0f32; OBS_DIM];

        // Femme's Blessing (-10 max unless strictly stronger than other slot):
        // pl=50/59; slot 0 is known +1, slot 1 is known +5 -> slot 0 busts (51 >= 49).
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::SelectGlass;
        st.player_alcohol = 50;
        st.player_alcohol_max = 59;
        st.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st.glass_drinks = [mouth, quila, mouth];
        st.glass_opened = [true, true, true];
        st.belief = BoardBelief::from_dealt([mouth, quila, mouth]);
        st.belief.observe_original_slot(0, mouth);
        st.belief.observe_original_slot(1, quila);
        st.write_obs(&data, &mut obs);
        let p_bust_slot0 = obs[crate::obs::GLOBAL_DIM + crate::obs::SLOT_P_BUST_OFFSET];
        assert!(
            (p_bust_slot0 - 1.0).abs() < 1e-4,
            "p_bust_slot0={p_bust_slot0}"
        );

        // Double-Fist 2nd pick: first pick was known +5, slot 1 is +5, pl=60/69 -> 70 >= 69 bust.
        let mut st2 = ChallengeState::new(&data, 2);
        st2.phase = Phase::SelectGlass;
        st2.player_alcohol = 60;
        st2.player_alcohol_max = 69;
        st2.double_fist_remaining = 1;
        st2.first_player_pick = Some(0);
        st2.double_fist_proc_pct = 0;
        st2.glass_drinks = [quila, quila, mouth];
        st2.glass_opened = [true, true, true];
        st2.belief = BoardBelief::from_dealt([quila, quila, mouth]);
        st2.belief.observe_original_slot(0, quila);
        st2.belief.observe_original_slot(1, quila);
        st2.write_obs(&data, &mut obs);
        let p_bust_slot1 =
            obs[crate::obs::GLOBAL_DIM + crate::obs::SLOT_DIM + crate::obs::SLOT_P_BUST_OFFSET];
        assert!(
            (p_bust_slot1 - 1.0).abs() < 1e-4,
            "p_bust_slot1={p_bust_slot1}"
        );
    }

    #[test]
    fn challenge_starts_at_level1_and_levels_up_from_battle_xp() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);

        // 1. Challenge runs start at Player Level 1 (AlcMax=15, HandLimit=2, LP=0, no initial tricks).
        assert_eq!(st.player_level, 1);
        assert_eq!(st.base_player_alcohol_max, 15);
        assert_eq!(st.player_alcohol_max, 15);
        assert_eq!(st.hand_limit, 2);
        assert_eq!(st.max_lp, 0);
        assert_eq!(st.lp, 0);
        assert_eq!(st.total_battle_xp, 0);
        assert_eq!(st.run_alcohol_consumed, 0);
        assert_eq!(st.total_busts, 0);
        assert!(st.hand.is_empty());

        // 2. Hard XP table check: Normal Lv.2 threshold is 30, Hard threshold is 33.
        let quila = 1u8; // Alc +5
        let mouth = 0u8; // Alc +1
        let hell = data.hellspirytus_idx as u8; // Alc +9
        let water = data.water_idx as u8; // Alc -3

        // Positive player drink (+5, +9) increments run_alcohol_consumed; Water (-3) and Pukey Kiss do not.
        st.glass_drinks = [quila, hell, mouth];
        st.player_alcohol_max = 99;
        st.fam_alcohol_max = 999;
        st.apply_cheer_outcomes(&data, &[2], &[0], false);
        assert_eq!(st.run_alcohol_consumed, 5);
        st.glass_drinks = [quila, hell, mouth];
        st.apply_cheer_outcomes(&data, &[2], &[1], false);
        assert_eq!(st.run_alcohol_consumed, 14);
        st.glass_drinks = [water, mouth, hell];
        st.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st.run_alcohol_consumed, 14);
        st.pukey_kiss_active = true;
        st.glass_drinks = [hell, mouth, water];
        st.apply_cheer_outcomes(&data, &[1], &[0], false);
        st.pukey_kiss_active = false;
        assert_eq!(st.run_alcohol_consumed, 14);

        // 30 XP stays Lv.1 (Hard Lv.2 = 33); +3 -> 33 reaches Lv.2 (AlcMax=16, HandLimit=3, LP=0).
        st.run_alcohol_consumed += 16;
        st.fam_alcohol = 999;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.total_battle_xp, 30);
        assert_eq!(st.run_alcohol_consumed, 0);
        assert_eq!(st.player_level, 1);

        st.run_alcohol_consumed = 3;
        st.fam_alcohol = 999;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.total_battle_xp, 33);
        assert_eq!(st.player_level, 2);
        assert_eq!(st.base_player_alcohol_max, 16);
        assert_eq!(st.hand_limit, 3);
        assert_eq!(st.max_lp, 0);
        assert_eq!(st.lp, 0);

        // 3. Crossing CumHard=71 reaches Lv.3 (AlcMax=17, max_lp=1, lp=1).
        st.run_alcohol_consumed = 38;
        st.fam_alcohol = 999;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.total_battle_xp, 71);
        assert_eq!(st.player_level, 3);
        assert_eq!(st.base_player_alcohol_max, 17);
        assert_eq!(st.max_lp, 1);
        assert_eq!(st.lp, 1);

        // 4. Passive AlcoholMax Unique Soul (+5) persists across subsequent level-ups.
        let virtue_idx = data
            .souls
            .iter()
            .position(|s| s.passive_alcohol_max_bonus == 5 && s.category == SoulCategory::Unique)
            .expect("virtue +5 soul");
        st.apply_bought_soul(&data, virtue_idx);
        assert_eq!(st.passive_alcohol_max_bonus, 5);
        assert_eq!(st.base_player_alcohol_max, 22);

        // 5. Busting once at Lv.3 drops LP 1 -> 0, increments total_busts, and awards run_alcohol_consumed XP;
        // subsequent level-up to Lv.6 (max_lp 1 -> 2, AlcMax row 20 + 5 = 25, HandLimit=4) adds +1 LP -> lp == 1.
        st.run_alcohol_consumed = 7;
        let xp_before_bust = st.total_battle_xp;
        st.handle_player_bust(&data, None);
        assert_eq!(st.total_busts, 1);
        assert_eq!(st.lp, 0);
        assert_eq!(st.run_alcohol_consumed, 0);
        assert_eq!(st.total_battle_xp, xp_before_bust + 7);
        st.run_alcohol_consumed = 222 - st.total_battle_xp;
        st.fam_alcohol = 999;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.player_level, 6);
        assert_eq!(st.base_player_alcohol_max, 25);
        assert_eq!(st.hand_limit, 4);
        assert_eq!(st.max_lp, 2);
        assert_eq!(st.lp, 1);
        assert_eq!(st.total_busts, 1);

        // 6. Reaching CumHard=1934 attains Lv.20 (AlcMax=34 + 5 = 39, HandLimit=7, max_lp=3).
        st.run_alcohol_consumed = 1934 - st.total_battle_xp;
        st.fam_alcohol = 999;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.player_level, 20);
        assert_eq!(st.base_player_alcohol_max, 39);
        assert_eq!(st.hand_limit, 7);
        assert_eq!(st.max_lp, 3);
        assert_eq!(st.lp, 2);
    }

    #[test]
    fn handbuf_overflow_remove_and_retain_preserve_order() {
        let mut buf = HandBuf::new();
        for i in 0..20u8 {
            buf.push(HandCard {
                kind: CardKind::Active(i % 10),
                remain_turns: i as i8,
                sealed: i % 2 == 0,
            });
        }
        assert_eq!(buf.len(), 20);
        assert_eq!(buf.inline_len as usize, HAND_INLINE_CAP);
        assert_eq!(buf.overflow.len(), 4);

        let removed = buf.remove(2);
        assert_eq!(removed.remain_turns, 2);
        assert_eq!(buf.len(), 19);
        assert_eq!(buf.inline_len as usize, HAND_INLINE_CAP);
        assert_eq!(buf[15].remain_turns, 16);
        assert_eq!(buf[18].remain_turns, 19);

        buf.retain_mut(|c| c.remain_turns >= 10);
        assert_eq!(buf.len(), 10);
        assert!(buf.overflow.is_empty());
        assert_eq!(buf[0].remain_turns, 10);
        assert_eq!(buf[9].remain_turns, 19);

        buf.clear();
        assert!(buf.is_empty());
        assert_eq!(buf.overflow.capacity(), 0);
    }

    #[test]
    fn consistent_worlds_deduplicates_duplicate_drinks_with_exact_weights() {
        let b_two_same = BoardBelief::from_dealt([0, 0, 1]);
        let w1 = b_two_same.consistent_worlds();
        assert_eq!(w1.len, 3);
        let sum1: f32 = w1.as_slice().iter().map(|w| w.1).sum();
        assert!((sum1 - 1.0).abs() < 1e-5);
        for &(_, p) in w1.as_slice() {
            assert!((p - (1.0 / 3.0)).abs() < 1e-5);
        }

        let b_all_same = BoardBelief::from_dealt([0, 0, 0]);
        let w2 = b_all_same.consistent_worlds();
        assert_eq!(w2.len, 1);
        assert_eq!(w2.as_slice()[0].0, [0, 0, 0]);
        assert!((w2.as_slice()[0].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn heaven_or_hell_rank0_masks_duplicate_want_hell_and_rank1_enables_both() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 5);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 20;
        st.player_alcohol_max = 50;
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_HEAVEN_OR_HELL as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        st.glass_intact = [true, true, true];
        let mut mask = [false; NUM_ACTIONS];

        st.skill_ranks[TRICK_HEAVEN_OR_HELL] = 0;
        st.legal_action_mask(&data, &mut mask);
        for s in 0..3 {
            assert!(
                mask[Action::UseHeavenOrHell {
                    slot: s,
                    want_hell: false
                }
                .to_index()]
            );
            assert!(
                !mask[Action::UseHeavenOrHell {
                    slot: s,
                    want_hell: true
                }
                .to_index()]
            );
        }

        st.skill_ranks[TRICK_HEAVEN_OR_HELL] = 1;
        st.legal_action_mask(&data, &mut mask);
        for s in 0..3 {
            assert!(
                mask[Action::UseHeavenOrHell {
                    slot: s,
                    want_hell: false
                }
                .to_index()]
            );
            assert!(
                mask[Action::UseHeavenOrHell {
                    slot: s,
                    want_hell: true
                }
                .to_index()]
            );
        }
    }

    #[test]
    fn obs_world_previews_match_double_fist_femme_pukey_and_cheer_order() {
        use crate::obs::{GLOBAL_DIM, SLOT_DIM, SLOT_P_BUST_OFFSET};
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // +1
        let quila = 1u8; // +5
        let hell = data.hellspirytus_idx as u8; // +9
        let water = data.water_idx as u8; // -3
        assert_eq!(data.drink(mouth as usize).alcohol, 1);
        assert_eq!(data.drink(quila as usize).alcohol, 5);
        let mut obs = [0.0f32; OBS_DIM];

        // 1a. Double-Fist 2nd pick on unopened [+1, +5, +5], pl=7/17, first_pick=Some(0):
        // picking slot 1 or 2 gives 1/3 (+5,+5 -> bust) and 2/3 (+1,+5 -> safe).
        let mut st = ChallengeState::new(&data, 10);
        st.phase = Phase::SelectGlass;
        st.player_alcohol = 7;
        st.player_alcohol_max = 17;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 20;
        st.double_fist_remaining = 1;
        st.first_player_pick = Some(0);
        st.double_fist_proc_pct = 0;
        st.glass_drinks = [quila, quila, mouth];
        st.glass_opened = [false, false, false];
        st.belief = BoardBelief::from_dealt([mouth, quila, quila]);
        st.write_obs(&data, &mut obs);
        assert!((obs[GLOBAL_DIM + SLOT_P_BUST_OFFSET]).abs() < 1e-5);
        assert!((obs[GLOBAL_DIM + SLOT_DIM + SLOT_P_BUST_OFFSET] - 1.0 / 3.0).abs() < 1e-4);
        assert!((obs[GLOBAL_DIM + 2 * SLOT_DIM + SLOT_P_BUST_OFFSET] - 1.0 / 3.0).abs() < 1e-4);

        // 1b. Double-Fist 2nd pick deterministic pair [Water(-3), +1(open), +9]:
        // slot 0 opened (+1); picking slot 2 after first_pick=1 guarantees -3 + 9 = +6.
        let mut st_det = ChallengeState::new(&data, 11);
        st_det.phase = Phase::SelectGlass;
        st_det.fam_alcohol = 0;
        st_det.fam_alcohol_max = 20;
        st_det.double_fist_remaining = 1;
        st_det.first_player_pick = Some(1);
        st_det.double_fist_proc_pct = 0;
        st_det.glass_drinks = [mouth, water, hell];
        st_det.glass_opened = [true, false, false];
        st_det.belief = BoardBelief::from_dealt([water, mouth, hell]);
        st_det.belief.observe_original_slot(0, mouth);

        st_det.player_alcohol = 11;
        st_det.player_alcohol_max = 17;
        st_det.write_obs(&data, &mut obs);
        assert!((obs[GLOBAL_DIM + 2 * SLOT_DIM + SLOT_P_BUST_OFFSET] - 1.0).abs() < 1e-4);

        st_det.player_alcohol = 10;
        st_det.write_obs(&data, &mut obs);
        assert!(obs[GLOBAL_DIM + 2 * SLOT_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5);

        // 2. Femme's Blessing on unopened [+1, +1, +5], pl=10/22 (eff_max=12): true p_bust == 0.0.
        let mut st_fem = ChallengeState::new(&data, 12);
        st_fem.phase = Phase::SelectGlass;
        st_fem.player_alcohol = 10;
        st_fem.player_alcohol_max = 22;
        st_fem.fam_alcohol = 0;
        st_fem.fam_alcohol_max = 20;
        st_fem.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_fem.glass_drinks = [mouth, mouth, quila];
        st_fem.glass_opened = [false, false, false];
        st_fem.belief = BoardBelief::from_dealt([mouth, mouth, quila]);
        st_fem.write_obs(&data, &mut obs);
        for s in 0..3 {
            assert!(
                obs[GLOBAL_DIM + s * SLOT_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5,
                "slot {s} false femme bust"
            );
        }

        // 3. Pukey Kiss on opened [+9, +1, +1]: slot 0 redirects +9 to Fam -> 0 bust, 1.0 kill.
        let mut st_pk = ChallengeState::new(&data, 13);
        st_pk.phase = Phase::SelectGlass;
        st_pk.player_alcohol = 14;
        st_pk.player_alcohol_max = 15;
        st_pk.fam_alcohol = 1;
        st_pk.fam_alcohol_max = 6;
        st_pk.pukey_kiss_active = true;
        st_pk.glass_drinks = [hell, mouth, mouth];
        st_pk.glass_opened = [true, true, true];
        st_pk.belief = BoardBelief::from_dealt([mouth, mouth, hell]);
        st_pk.belief.observe_original_slot(0, hell);
        st_pk.write_obs(&data, &mut obs);
        assert!(obs[GLOBAL_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5);
        assert!((obs[GLOBAL_DIM + 21] - 1.0).abs() < 1e-4);

        // 4a. Fam-drinks-first alone: pl=13/15, fam=5/6, known [+1, +5, +5] -> picking slot 0 kills Fam only!
        let mut st_ff = ChallengeState::new(&data, 14);
        st_ff.phase = Phase::SelectGlass;
        st_ff.player_alcohol = 13;
        st_ff.player_alcohol_max = 15;
        st_ff.fam_alcohol = 5;
        st_ff.fam_alcohol_max = 6;
        st_ff.glass_drinks = [mouth, quila, quila];
        st_ff.glass_opened = [true, true, true];
        st_ff.belief = BoardBelief::from_dealt([mouth, quila, quila]);
        st_ff.belief.observe_original_slot(0, mouth);
        st_ff.write_obs(&data, &mut obs);
        assert!(obs[GLOBAL_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5);
        assert!((obs[GLOBAL_DIM + 21] - 1.0).abs() < 1e-4);

        // 4b. Simultaneous double-bust: pl=14/15, fam=5/6 -> Draw rematch (neither kill nor bust).
        st_ff.player_alcohol = 14;
        st_ff.write_obs(&data, &mut obs);
        assert!(obs[GLOBAL_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5);
        assert!(obs[GLOBAL_DIM + 21].abs() < 1e-5);

        // 5. Demon's Decree sign inversion: known [+9, +9, +1], fam=10/100 -> picking slot 2
        // forces Fam to drink +9, which heals Fam by -9.
        let mut st_dd = ChallengeState::new(&data, 15);
        st_dd.phase = Phase::SelectGlass;
        st_dd.fam_alcohol = 10;
        st_dd.fam_alcohol_max = 100;
        st_dd.add_active_fam_rule(FAM_DEMONS_DECREE);
        st_dd.glass_drinks = [hell, hell, mouth];
        st_dd.glass_opened = [true, true, true];
        st_dd.belief = BoardBelief::from_dealt([mouth, hell, hell]);
        st_dd.belief.observe_original_slot(2, mouth);
        st_dd.write_obs(&data, &mut obs);
        let slot2_exp_fam_net = obs[GLOBAL_DIM + 2 * SLOT_DIM + 19];
        assert!(
            (slot2_exp_fam_net - (-9.0 / 99.0)).abs() < 1e-4,
            "slot2_exp_fam_net={slot2_exp_fam_net}"
        );
        let slot0_intrinsic = obs[GLOBAL_DIM + 17];
        assert!((slot0_intrinsic - (9.0 / 99.0)).abs() < 1e-4);

        // 6. Double-Fist 1st-pick (`double_fist_remaining == 2`) on [+5, +5, +5], pl=9/15:
        // mandatory 2nd pick guarantees +10 (19 >= 15 -> 1.0 bust) and Fam drinks 1 glass (+5).
        let mut st_df1 = ChallengeState::new(&data, 16);
        st_df1.phase = Phase::SelectGlass;
        st_df1.player_alcohol = 9;
        st_df1.player_alcohol_max = 15;
        st_df1.fam_alcohol = 0;
        st_df1.fam_alcohol_max = 20;
        st_df1.double_fist_remaining = 2;
        st_df1.first_player_pick = None;
        st_df1.double_fist_proc_pct = 0;
        st_df1.glass_drinks = [quila, quila, quila];
        st_df1.belief = BoardBelief::from_dealt([quila, quila, quila]);
        st_df1.write_obs(&data, &mut obs);
        assert!((obs[GLOBAL_DIM + 18] - (10.0 / 99.0)).abs() < 1e-4);
        assert!((obs[GLOBAL_DIM + 19] - (5.0 / 99.0)).abs() < 1e-4);
        assert!((obs[GLOBAL_DIM + SLOT_P_BUST_OFFSET] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn obs_clears_stale_phase_state_and_separates_soul_channels() {
        use crate::obs::{GLOBAL_DIM, OFFER_DIM, SLOT_DIM};
        let data = GameData::load_default().unwrap();
        let mut obs = [0.0f32; OBS_DIM];

        // 1. Transitioning from Brain Fog + Trick Tax TrickPhase into DiscardExcess clears turn-local state.
        let mut st = ChallengeState::new(&data, 20);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 15;
        st.player_alcohol_max = 30;
        st.coins = 0;
        st.hand_limit = 2;
        st.add_active_fam_rule(FAM_BRAIN_FOG);
        st.add_active_fam_rule(FAM_TRICK_TAX);
        st.req_alcohol_addition = 20;
        st.trick_coin_cost = 100;
        st.double_fist_remaining = 1;
        st.glass_opened = [true, true, true];
        st.hand = HandBuf::from_slice(
            &[HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            }; 3],
        );
        st.resolve_draw_card(&data, &[], None);
        assert_eq!(st.phase, Phase::DiscardExcess);
        assert_eq!(st.req_alcohol_addition, 0);
        assert_eq!(st.trick_coin_cost, 0);
        assert_eq!(st.double_fist_remaining, 0);
        st.write_obs(&data, &mut obs);
        // Slots strictly zeroed outside board phases.
        assert!(
            obs[GLOBAL_DIM..GLOBAL_DIM + 3 * SLOT_DIM]
                .iter()
                .all(|&v| v == 0.0)
        );
        // Check is reported usable for next turn (index: phase(6)+core(32)+meta(22)+usable_off(10)+TRICK_CHECK).
        assert_eq!(obs[6 + 32 + 22 + 10 + TRICK_CHECK], 1.0);

        // 2. SoulShop separates unlock_drinks [12..24] and next_drink_boosts [24..36].
        let unlock_idx = data
            .souls
            .iter()
            .position(|s| !s.unlock_drinks.is_empty())
            .unwrap();
        let boost_idx = data
            .souls
            .iter()
            .position(|s| !s.next_drink_boosts.is_empty())
            .unwrap();
        let mut st_shop = ChallengeState::new(&data, 21);
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = false;
        st_shop.shop_searches_left = 2;
        st_shop.coins = 500;
        st_shop.shop_offers = [Some(unlock_idx), Some(boost_idx), None];
        st_shop.write_obs(&data, &mut obs);

        let o0 = GLOBAL_DIM + 3 * SLOT_DIM;
        let o1 = o0 + OFFER_DIM;
        let o2 = o1 + OFFER_DIM;
        assert!(obs[o0 + 12..o0 + 24].iter().any(|&v| v > 0.5));
        assert!(obs[o0 + 24..o0 + 36].iter().all(|&v| v == 0.0));
        assert!(obs[o1 + 12..o1 + 24].iter().all(|&v| v == 0.0));
        assert!(obs[o1 + 24..o1 + 36].iter().any(|&v| v > 0.1));
        assert_eq!(obs[o2..o2 + OFFER_DIM].iter().sum::<f32>(), 0.0);

        // 3. Buying permanent +5 Virtue vs 1-round +6 Drunkard produces distinct base_player_alcohol_max at R2 T1.
        let virtue_idx = data
            .souls
            .iter()
            .position(|s| s.passive_alcohol_max_bonus == 5 && s.category == SoulCategory::Unique)
            .unwrap();
        let drunkard_idx = data
            .souls
            .iter()
            .position(|s| s.soul_id == "SOULS_COMMON_DRUNKARD01")
            .unwrap();
        let mut st_win = ChallengeState::new(&data, 22);
        st_win.hand.push(HandCard {
            kind: CardKind::Active(TRICK_CHECK as u8),
            remain_turns: -1,
            sealed: false,
        });
        st_win.add_active_fam_rule(FAM_DOUBLE);
        st_win.fam_alcohol = 999;
        st_win.handle_fam_bust(&data, None);
        assert!(st_win.hand.is_empty());
        assert_eq!(st_win.active_fam_rules, 0);

        let mut st_perm = st_win.clone();
        st_perm.shop_offers = [Some(virtue_idx), None, None];
        st_perm.shop_searches_left = 1;
        st_perm.step(&data, Action::BuySoulOffer(0).to_index());

        let mut st_temp = st_win;
        st_temp.shop_offers = [Some(drunkard_idx), None, None];
        st_temp.shop_searches_left = 1;
        st_temp.step(&data, Action::BuySoulOffer(0).to_index());

        let mut obs_perm = [0.0f32; OBS_DIM];
        let mut obs_temp = [0.0f32; OBS_DIM];
        st_perm.write_obs(&data, &mut obs_perm);
        st_temp.write_obs(&data, &mut obs_temp);
        // base_player_alcohol_max is scalar index 9 -> obs[6 + 9]
        assert!((obs_perm[6 + 9] - 20.0 / 99.0).abs() < 1e-5);
        assert!((obs_temp[6 + 9] - 15.0 / 99.0).abs() < 1e-5);

        // 4. Lose SoulShop behaves as between-battle: exposes next_round_drink_boosts in global [170..182].
        let mut st_lose = ChallengeState::new(&data, 23);
        st_lose.round = 10;
        st_lose.lp = 1;
        st_lose.round_drink_boosts[1] = 2.0;
        st_lose.next_round_drink_boosts[1] = 3.0;
        st_lose.handle_player_bust(&data, None);
        assert_eq!(st_lose.phase, Phase::SoulShop);
        assert!(st_lose.shop_is_lose);
        st_lose.write_obs(&data, &mut obs);
        assert!((obs[170 + 1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn handle_player_bust_preserves_persistent_clears_femme_and_hand() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 30);
        st.lp = 1;
        st.player_level = 6; // row alcohol_max = 20
        st.persistent_alcohol_max_bonus = -3;
        st.round_femme_penalty = 10;
        st.player_alcohol_max = 7;
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_CHECK as u8),
            remain_turns: -1,
            sealed: true,
        }]);
        st.handle_player_bust(&data, None);
        assert_eq!(st.lp, 0);
        assert_eq!(st.base_player_alcohol_max, 17);
        assert_eq!(st.round_femme_penalty, 0);
        assert_eq!(st.player_alcohol_max, 17);
        assert!(st.hand.is_empty());
    }

    #[test]
    fn chaos_trick_only_draws_unlocked_tricks() {
        let data = GameData::load_default().unwrap();
        for seed in 0..20u64 {
            let mut st = ChallengeState::new(&data, 100 + seed);
            st.hand = HandBuf::from_slice(
                &[HandCard {
                    kind: CardKind::Active(TRICK_CHECK as u8),
                    remain_turns: -1,
                    sealed: false,
                }; 5],
            );
            st.set_pending_fam_rules(&[FAM_CHAOS_TRICK]);
            st.activate_pending_fam_rules(&data);
            for card in &st.hand {
                match card.kind {
                    CardKind::Active(idx) => {
                        let u = idx as usize;
                        assert!(
                            matches!(u, TRICK_CHECK | TRICK_DOUBLE_FIST | TRICK_COOL_OFF),
                            "unexpected locked special trick {u}"
                        );
                    }
                    other => panic!("unexpected card {other:?}"),
                }
            }
        }
    }

    #[test]
    fn step_and_transition_round_reward_match_exactly_across_win_shop_and_rounds() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mouth = 0u8;

        // Helper asserting exact parity between step().reward and transition_round_reward().
        let assert_step_matches = |pre: &mut ChallengeState, act: Action| {
            let snap = pre.clone();
            let res = pre.step(&data, act.to_index());
            let trg_r = snap.transition_round_reward(pre);
            assert!(
                (res.reward - trg_r).abs() < 1e-6,
                "reward mismatch: step={} trg={trg_r}",
                res.reward
            );
            res
        };

        // 1. Intra-round + normal round kill -> Win SoulShop (+1.0) -> LeaveSoulShop (0.0).
        let mut st = ChallengeState::new(&data, 40);
        assert_eq!(st.rounds_cleared(), 0);
        assert_step_matches(&mut st, Action::AcceptBoard);
        st.glass_drinks = [mouth, hell, hell];
        st.fam_alcohol = 5;
        st.fam_alcohol_max = 6;
        assert_step_matches(&mut st, Action::EndTrickPhase);
        let res_win = assert_step_matches(&mut st, Action::SelectGlass(0));
        assert!(res_win.round_cleared);
        assert!(!res_win.round_advanced);
        assert!((res_win.reward - 1.0).abs() < 1e-6);
        assert_eq!(st.phase, Phase::SoulShop);
        assert_eq!(st.rounds_cleared(), 1);
        assert_eq!(st.effective_turn_in_round(), 0);
        let res_exit = assert_step_matches(&mut st, Action::LeaveSoulShop);
        assert!(!res_exit.round_cleared);
        assert!(res_exit.round_advanced);
        assert!(res_exit.reward.abs() < 1e-6);
        assert_eq!(st.rounds_cleared(), 1);

        // 2. Milestone round 9 kill -> +1.0 on entering Win SoulShop, 0.0 on exiting.
        let mut st_m = ChallengeState::new(&data, 41);
        st_m.round = 9;
        st_m.phase = Phase::SelectGlass;
        st_m.fam_alcohol = 20;
        st_m.fam_alcohol_max = 23;
        st_m.glass_drinks = [mouth, hell, hell];
        let res_m = assert_step_matches(&mut st_m, Action::SelectGlass(0));
        assert!(res_m.round_cleared);
        assert!((res_m.reward - 1.0).abs() < 1e-6);
        if st_m.phase == Phase::SoulShop {
            let res_me = assert_step_matches(&mut st_m, Action::LeaveSoulShop);
            assert!(!res_me.round_cleared);
            assert!(res_me.reward.abs() < 1e-6);
        }

        // 3. Round 99 clear -> +1.0, done=true, rounds_cleared=99.
        let mut st_99 = ChallengeState::new(&data, 42);
        st_99.round = 99;
        st_99.phase = Phase::SelectGlass;
        st_99.fam_alcohol = 250;
        st_99.fam_alcohol_max = 258;
        st_99.glass_drinks = [mouth, hell, hell];
        assert_eq!(st_99.rounds_cleared(), 98);
        let res_99 = assert_step_matches(&mut st_99, Action::SelectGlass(0));
        assert!(res_99.cleared);
        assert!(res_99.done);
        assert!((res_99.reward - 1.0).abs() < 1e-6);
        assert_eq!(st_99.rounds_cleared(), 99);

        // 4. Non-fatal bust (LP=1 -> LP=0) and fatal GameOver bust -> 0.0 round reward.
        let mut st_b = ChallengeState::new(&data, 44);
        st_b.round = 10;
        st_b.phase = Phase::SelectGlass;
        st_b.lp = 1;
        st_b.max_lp = 1;
        st_b.fam_alcohol = 0;
        st_b.fam_alcohol_max = 999;
        st_b.player_alcohol = 14;
        st_b.player_alcohol_max = 15;
        st_b.glass_drinks = [hell, mouth, mouth];
        let res_b1 = assert_step_matches(&mut st_b, Action::SelectGlass(0));
        assert!(res_b1.player_busted);
        assert!(!res_b1.done);
        assert!(res_b1.reward.abs() < 1e-6);
        assert_eq!(st_b.rounds_cleared(), 9);

        st_b.phase = Phase::SelectGlass;
        st_b.fam_alcohol = 0;
        st_b.fam_alcohol_max = 999;
        st_b.player_alcohol = 14;
        st_b.player_alcohol_max = 15;
        st_b.glass_drinks = [hell, mouth, mouth];
        st_b.glass_intact = [true; 3];
        let res_b2 = assert_step_matches(&mut st_b, Action::SelectGlass(0));
        assert!(res_b2.player_busted);
        assert!(res_b2.done);
        assert!(res_b2.reward.abs() < 1e-6);
        assert_eq!(st_b.rounds_cleared(), 9);

        // 5. Fatal CoolOff END06 self-destruct -> 0.0 round reward, done=true.
        let mut st_cool = ChallengeState::new(&data, 45);
        st_cool.round = 10;
        st_cool.phase = Phase::TrickPhase;
        st_cool.total_busts = 1;
        st_cool.lp = 1;
        st_cool.max_lp = 1;
        st_cool.persistent_alcohol_max_bonus = -12; // 15 - 12 = 3 -> Lv.1 Cool Off (-3) => 0
        st_cool.recompute_player_alcohol_max(&data);
        st_cool.hand.clear();
        st_cool.hand.push(HandCard {
            kind: CardKind::Active(TRICK_COOL_OFF as u8),
            remain_turns: -1,
            sealed: false,
        });
        let res_cool = assert_step_matches(&mut st_cool, Action::UseCoolOff);
        assert!(res_cool.player_busted);
        assert!(res_cool.done);
        assert!(res_cool.reward.abs() < 1e-6);
    }

    #[test]
    fn reroll_cost_escalates_and_free_changes_refresh_per_turn_and_lose_shop() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 101);
        st.coins = 999;
        assert_eq!(st.turn_in_round, 1);

        assert_eq!(st.free_changes_left, 1);
        assert_eq!(st.reroll_count, 0);
        assert_eq!(st.current_board_reroll_cost(&data), 0);

        // Consume free reroll -> next paid reroll is 1 * 50 = 50, then 100, then 150.
        st.step(&data, Action::RerollBoard.to_index());
        assert_eq!(st.free_changes_left, 0);
        assert_eq!(st.reroll_count, 0);
        assert_eq!(st.current_board_reroll_cost(&data), 50);

        st.step(&data, Action::RerollBoard.to_index());
        assert_eq!(st.reroll_count, 1);
        assert_eq!(st.coins, 949);
        assert_eq!(st.current_board_reroll_cost(&data), 100);

        st.step(&data, Action::RerollBoard.to_index());
        assert_eq!(st.reroll_count, 2);
        assert_eq!(st.coins, 849);
        assert_eq!(st.current_board_reroll_cost(&data), 150);

        // With FAM_DOUBLE active, reroll cost doubles.
        st.add_active_fam_rule(FAM_DOUBLE);
        assert_eq!(st.current_board_reroll_cost(&data), 300);

        // New turn resets reroll_count and refreshes per-turn free_changes_left.
        st.clear_active_fam_rules();
        st.round_free_change_bonus = 1;
        st.setup_turn_board(&data, None);
        assert_eq!(st.reroll_count, 0);
        assert_eq!(st.free_changes_left, 2);
        assert_eq!(st.current_board_reroll_cost(&data), 0);

        // Lose-shop Cursed Soul applies passive_free_change_bonus immediately on retry turn.
        let cursed_idx = data
            .souls
            .iter()
            .position(|s| s.soul_id.contains("ICE01"))
            .unwrap();
        let mut st_lose = ChallengeState::new(&data, 102);
        st_lose.lp = 1;
        st_lose.passive_free_change_bonus = 0;
        st_lose.handle_player_bust(&data, None);
        assert_eq!(st_lose.phase, Phase::SoulShop);
        st_lose.shop_offers = [Some(cursed_idx), None, None];
        st_lose.step(&data, Action::BuySoulOffer(0).to_index());
        assert_eq!(st_lose.phase, Phase::BoardReroll);
        assert_eq!(
            st_lose.free_changes_left,
            1 + data.souls[cursed_idx].passive_free_change_bonus
        );
    }

    #[test]
    fn trip_death_triggers_only_on_player_overkill_and_splits_belief_analytically() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let overkill_margin = data.overkill_alcohol_margin.max(1);

        // Exactly max + margin - 1 never sets trip_death_pending.
        let mut st_safe = ChallengeState::new(&data, 200);
        st_safe.lp = 2;
        st_safe.max_lp = 2;
        st_safe.player_alcohol = st_safe.player_alcohol_max + overkill_margin - 1;
        st_safe.handle_player_bust(&data, None);
        assert!(!st_safe.trip_death_pending);
        st_safe.apply_action(&data, Action::LeaveSoulShop, None);
        assert_eq!(st_safe.phase, Phase::BoardReroll);

        // Overkill bust (>= max + 10) rolls TripDeath at ~50% ignoring remaining LP.
        let mut deaths = 0usize;
        let trials = 400usize;
        for seed in 0..trials {
            let mut st = ChallengeState::new(&data, 1000 + seed as u64);
            st.lp = 2;
            st.max_lp = 2;
            st.player_alcohol = st.player_alcohol_max + overkill_margin;
            st.handle_player_bust(&data, None);
            assert!(st.trip_death_pending);
            st.apply_action(&data, Action::LeaveSoulShop, None);
            if matches!(st.phase, Phase::Terminal { cleared: false }) {
                deaths += 1;
            } else {
                assert_eq!(st.phase, Phase::BoardReroll);
                assert!(!st.trip_death_pending);
            }
        }
        let rate = deaths as f32 / trials as f32;
        assert!(
            (rate - data.trip_death_chance).abs() < 0.08,
            "TripDeath rate={rate} expected ~{}",
            data.trip_death_chance
        );

        // Empty Lose shop in belief_select_glass_branches expands TripDeath analytically (50/50).
        let mut st_empty = ChallengeState::new(&data, 201);
        st_empty.lp = 1;
        st_empty.max_lp = 1;
        for (s_idx, soul) in data.souls.iter().enumerate() {
            if soul.appear_on == SoulAppearOn::Lose {
                st_empty.insert_owned_soul(s_idx);
            }
        }
        st_empty.fam_alcohol = 0;
        st_empty.fam_alcohol_max = 100;
        st_empty.player_alcohol = st_empty.player_alcohol_max + overkill_margin - 9; // +9 -> overkill
        st_empty.phase = Phase::SelectGlass;
        st_empty.glass_drinks = [hell, hell, hell];
        st_empty.glass_opened = [true; 3];
        st_empty.glass_intact = [true; 3];
        st_empty.belief = BoardBelief::from_dealt([hell, hell, hell]);
        let br = st_empty.belief_select_glass_branches(&data, Action::SelectGlass(0).to_index(), 7);
        assert_eq!(br.len(), 2);
        let total_w: f64 = br.iter().map(|(w, _)| *w).sum();
        assert!(total_w.is_finite() && total_w > 0.0);
        let p_dead: f64 = br
            .iter()
            .filter(|(_, s)| matches!(s.phase, Phase::Terminal { cleared: false }))
            .map(|(w, _)| *w / total_w)
            .sum();
        let p_survive: f64 = br
            .iter()
            .filter(|(_, s)| s.phase == Phase::BoardReroll && !s.trip_death_pending)
            .map(|(w, _)| *w / total_w)
            .sum();
        assert!((p_dead - 0.5).abs() < 1e-12);
        assert!((p_survive - 0.5).abs() < 1e-12);
    }

    #[test]
    fn draw_rematch_awards_base_victory_coins_without_overkill_bonus() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // +1
        let mut st = ChallengeState::new(&data, 202);
        st.coins = 100;
        st.player_alcohol = 14;
        st.player_alcohol_max = 15;
        st.fam_alcohol = st.fam_alcohol_max + 20; // huge Fam overkill must NOT add bonus on Draw
        st.round_coin_multiplier = 1.5;
        st.add_active_fam_rule(FAM_DOUBLE);
        st.glass_drinks = [mouth, mouth, mouth];
        // FAM_DOUBLE doubles mouth (+1) to +2 for both sides before computing Draw base coins.
        let expected_base = (16 + st.fam_alcohol + 2) * data.challenge.victory_coin_multiplier;
        let expected_gain = (expected_base as f64 * 1.5 * 2.0).floor() as i32;
        st.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st.phase, Phase::BoardReroll);
        assert_eq!(st.coins, (100 + expected_gain).clamp(0, data.max_coins));
    }

    #[test]
    fn fam_rule_change_is_coin_limited_only_with_no_cap_of_four() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 203);
        st.phase = Phase::FamRuleSuggest;
        st.set_pending_fam_rules(&[FAM_DOUBLE]);
        st.pending_fam_base_cost = 50;
        st.coins = 300;
        let mut mask = [false; NUM_ACTIONS];
        let chg = Action::ChangeFamRule.to_index();
        for expected_count in 1..=6u8 {
            st.pending_fam_base_cost = 50;
            st.legal_action_mask(&data, &mut mask);
            assert!(mask[chg], "change {expected_count} should be legal");
            st.apply_action(&data, Action::ChangeFamRule, None);
            assert_eq!(st.fam_change_count, expected_count);
        }
        assert_eq!(st.coins, 0);
        st.pending_fam_base_cost = 50;
        st.legal_action_mask(&data, &mut mask);
        assert!(!mask[chg]);
    }

    #[test]
    fn active_fam_rule_grants_one_extra_free_board_reroll() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 204);
        st.coins = 500;
        st.passive_free_change_bonus = 1;
        st.round_free_change_bonus = 0;
        st.clear_active_fam_rules();
        st.setup_turn_board(&data, None);
        assert_eq!(st.free_changes_left, 2); // 1 base + 1 passive

        st.add_active_fam_rule(FAM_DOUBLE);
        st.setup_turn_board(&data, None);
        assert_eq!(st.free_changes_left, 3); // 1 base + 1 active-rule + 1 passive
        st.step(&data, Action::RerollBoard.to_index());
        assert_eq!(st.free_changes_left, 2);
        assert_eq!(st.current_board_reroll_cost(&data), 0);
        st.step(&data, Action::RerollBoard.to_index());
        st.step(&data, Action::RerollBoard.to_index());
        assert_eq!(st.free_changes_left, 0);
        assert_eq!(st.current_board_reroll_cost(&data), 100); // 1 * 50 * 2 (Double)
    }

    #[test]
    fn double_and_triple_multiply_trick_tax_and_victory_coins() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 103);
        st.add_active_fam_rule(FAM_TRICK_TAX);
        st.setup_turn_board(&data, None);
        assert_eq!(st.trick_coin_cost, 100);

        st.add_active_fam_rule(FAM_DOUBLE);
        st.setup_turn_board(&data, None);
        assert_eq!(st.trick_coin_cost, 200);

        st.clear_active_fam_rules();
        st.add_active_fam_rule(FAM_TRICK_TAX);
        st.add_active_fam_rule(FAM_TRIPLE);
        st.setup_turn_board(&data, None);
        assert_eq!(st.trick_coin_cost, 300);

        // Victory coins multiply by both round_coin_multiplier and Double/Triple rule multiplier.
        let mut st_win = ChallengeState::new(&data, 104);
        st_win.coins = 0;
        st_win.round_coin_multiplier = 2.0;
        st_win.player_alcohol = 5;
        st_win.fam_alcohol = 6;
        st_win.fam_alcohol_max = 6;
        st_win.add_active_fam_rule(FAM_DOUBLE);
        st_win.handle_fam_bust(&data, None);
        // base = (5 + 6) * 2 = 22; total mult = 2.0 * 2.0 = 4.0 => 88 coins.
        assert_eq!(st_win.coins, 88);

        let mut st_tri = ChallengeState::new(&data, 105);
        st_tri.coins = 0;
        st_tri.round_coin_multiplier = 1.0;
        st_tri.player_alcohol = 4;
        st_tri.fam_alcohol = 6;
        st_tri.fam_alcohol_max = 6;
        st_tri.add_active_fam_rule(FAM_TRIPLE);
        st_tri.handle_fam_bust(&data, None);
        // base = (4 + 6) * 2 = 20; 3x => 60 coins.
        assert_eq!(st_tri.coins, 60);
    }

    #[test]
    fn femmes_blessing_compares_actual_turn_alcohol_deltas_and_skips_breakthrough() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // +1
        let quila = 1u8; // +5

        // A: Hellmouth (+1) with 3x Blessing -> turn delta +3 > Fam's +1 => NO penalty.
        let mut st_a = ChallengeState::new(&data, 106);
        st_a.fam_alcohol_max = 50;
        st_a.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_a.glass_drinks = [mouth, mouth, quila];
        st_a.glass_mult = [3, 1, 1];
        st_a.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_a.round_femme_penalty, 0);
        assert_eq!(st_a.player_alcohol_max, 15);

        // B: Hellquila (+5) with -5 Demon's Liver -> turn delta 0 <= Fam's +1 => -10 penalty!
        let mut st_b = ChallengeState::new(&data, 107);
        st_b.fam_alcohol_max = 50;
        st_b.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_b.glass_drinks = [quila, mouth, quila];
        st_b.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::DemonsLiver(3),
                remain_turns: 2,
                sealed: false,
            },
            HandCard {
                kind: CardKind::DemonsLiver(2),
                remain_turns: 2,
                sealed: false,
            },
        ]);
        st_b.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_b.round_femme_penalty, 10);
        assert_eq!(st_b.player_alcohol_max, 5);

        // C: Pukey Kiss sets PlayerTurnAlc = 0 <= Fam's +1 => -10 penalty!
        let mut st_c = ChallengeState::new(&data, 108);
        st_c.fam_alcohol_max = 50;
        st_c.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_c.pukey_kiss_active = true;
        st_c.glass_drinks = [quila, mouth, quila];
        st_c.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_c.round_femme_penalty, 10);
        assert_eq!(st_c.player_alcohol_max, 5);

        // D: Breakthrough skips player pick, yet Drink([]) still fires PlayerTurnAlc = 0:
        //    - vs Fam +5 -> 0 <= 5 => -10 Femme penalty!
        //    - vs Fam Water -3 -> 0 > -3 => NO penalty!
        let mut st_d = ChallengeState::new(&data, 109);
        st_d.fam_alcohol_max = 50;
        st_d.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_d.glass_drinks = [quila, quila, quila];
        st_d.apply_cheer_outcomes(&data, &[1], &[], false);
        assert_eq!(st_d.round_femme_penalty, 10);
        assert_eq!(st_d.player_alcohol_max, 5);

        let mut st_d_water = ChallengeState::new(&data, 110);
        let water_idx = data.water_idx as u8;
        st_d_water.fam_alcohol_max = 50;
        st_d_water.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_d_water.glass_drinks = [water_idx, water_idx, water_idx];
        st_d_water.apply_cheer_outcomes(&data, &[1], &[], false);
        assert_eq!(st_d_water.round_femme_penalty, 0);
        assert_eq!(st_d_water.player_alcohol_max, 15);
    }

    #[test]
    fn cheer_always_applies_player_drink_and_double_bust_triggers_draw_rematch_keeping_max_penalty()
    {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // +1
        let quila = 1u8; // +5

        // 1. Fam busts first (+5 -> 10 >= 6), but Player STILL drinks +1 (adds XP/coins/searches).
        let mut st_win = ChallengeState::new(&data, 110);
        st_win.coins = 0;
        st_win.player_alcohol = 9;
        st_win.run_alcohol_consumed = 9;
        st_win.player_alcohol_max = 15;
        st_win.fam_alcohol = 5;
        st_win.fam_alcohol_max = 6;
        st_win.glass_drinks = [mouth, quila, mouth];
        st_win.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_win.player_alcohol, 10);
        // Victory coins = (10 + 10) * 2 = 40; search_count = 1 + 10 / 5 = 3; total_battle_xp = 10.
        assert_eq!(st_win.coins, 40);
        assert_eq!(st_win.shop_searches_left, 3);
        assert_eq!(st_win.total_battle_xp, 10);

        // 2. Both bust on same turn -> Draw rematch (no LP loss, keeps max-alcohol penalties).
        let mut st_draw = ChallengeState::new(&data, 111);
        st_draw.round = 10;
        st_draw.turn_in_round = 3;
        st_draw.lp = 1;
        st_draw.max_lp = 1;
        st_draw.persistent_alcohol_max_bonus = -3;
        st_draw.round_femme_penalty = 10;
        st_draw.recompute_player_alcohol_max(&data); // 15 - 3 - 10 = 2
        st_draw.player_alcohol = 1;
        st_draw.fam_alcohol = 5;
        st_draw.fam_alcohol_max = 6;
        st_draw.glass_drinks = [mouth, quila, mouth];
        st_draw.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_draw.phase, Phase::BoardReroll);
        assert_eq!(st_draw.round, 10);
        assert_eq!(st_draw.turn_in_round, 1);
        assert_eq!(st_draw.lp, 1);
        assert_eq!(st_draw.total_busts, 0);
        assert_eq!(st_draw.player_alcohol, 0);
        assert_eq!(st_draw.fam_alcohol, 0);
        assert_eq!(st_draw.persistent_alcohol_max_bonus, -3);
        assert_eq!(st_draw.round_femme_penalty, 10);
        assert_eq!(st_draw.player_alcohol_max, 2);
    }

    #[test]
    fn cool_off_max_alcohol_reduction_persists_across_rounds_and_retries() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 112);
        st.phase = Phase::TrickPhase;
        st.lp = 1;
        st.max_lp = 1;
        st.player_alcohol = 5;
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_COOL_OFF as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        st.apply_action(&data, Action::UseCoolOff, None);
        assert_eq!(st.persistent_alcohol_max_bonus, -3);
        assert_eq!(st.base_player_alcohol_max, 12);
        assert_eq!(st.player_alcohol_max, 12);

        // Survives Lose-retry.
        st.handle_player_bust(&data, None);
        assert_eq!(st.persistent_alcohol_max_bonus, -3);
        assert_eq!(st.player_alcohol_max, 12);

        // Survives level-up and start_new_round.
        st.run_alcohol_consumed = 33; // Hard Lv.2 (row alcohol_max = 16)
        st.apply_battle_xp(&data);
        st.start_new_round(&data, 2, None);
        assert_eq!(st.player_level, 2);
        assert_eq!(st.persistent_alcohol_max_bonus, -3);
        assert_eq!(st.base_player_alcohol_max, 13);
        assert_eq!(st.player_alcohol_max, 13);
    }

    #[test]
    fn doping_queues_demons_liver_into_draw_card_post_cheer() {
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // +1
        let mut st = ChallengeState::new(&data, 113);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 5;
        st.player_alcohol_max = 15;
        st.hand_limit = 5;
        st.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_DOPING as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        st.glass_drinks = [mouth, mouth, mouth];

        assert!(st.has_usable_active_trick(&data, TRICK_DOPING));
        st.apply_action(&data, Action::UseDoping, None);
        // Must NOT insert Demon's Liver immediately or change current-turn hand offset.
        assert!(st.hand.is_empty());
        assert_eq!(st.hand_alcohol_offset(), 0);
        assert_eq!(st.pending_doping_casts[0], 1);

        // Resolve Cheer (+1 -> 6) -> DrawCard spawns one Demon's Liver Lv.1 with remain_turns=2.
        st.apply_action(&data, Action::EndTrickPhase, None);
        st.apply_action(&data, Action::SelectGlass(0), None);
        let livers: Vec<HandCard> = st
            .hand
            .iter()
            .copied()
            .filter(|c| matches!(c.kind, CardKind::DemonsLiver(1)))
            .collect();
        assert_eq!(livers.len(), 1);
        assert!(livers.iter().all(|c| c.remain_turns == 2));
        assert_eq!(st.pending_doping_casts, [0; 4]);
    }

    #[test]
    fn no_phantom_tp_bonus_card_and_obs_exposes_persistent_max_bonus() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mut st = ChallengeState::new(&data, 114);
        st.hand.clear();
        // Drink Hellspirytus (TP=2, special=None, additional_skills has 1 card/drink) twice -> 2 draws, no TP-3 bonus card.
        st.resolve_draw_card(&data, &[hell as usize, hell as usize], None);
        assert_eq!(st.hand.len(), 2);

        st.persistent_alcohol_max_bonus = -3;
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        assert!((obs[6 + 20] - (-3.0 / 30.0)).abs() < 1e-6);
    }

    #[test]
    fn double_fist_and_bell_roll_at_cheer_with_zero_info_leak_in_obs_and_belief() {
        let data = GameData::load_default().unwrap();
        let beelz = 7u8; // +5
        let mouth = 0u8; // +1
        let mut base = ChallengeState::new(&data, 115);
        base.phase = Phase::TrickPhase;
        base.skill_ranks[TRICK_DOUBLE_FIST] = 3; // 50% halve proc at Req >= 38
        base.skill_ranks[TRICK_BELL_OF_CONFUSION] = 0; // 50% two-glass proc at Req >= 10
        base.player_alcohol = 40;
        base.player_alcohol_max = 46; // +10 -> 50 bust, halved +5 -> 45 safe!
        base.fam_alcohol = 0;
        base.fam_alcohol_max = 50;
        base.glass_drinks = [beelz, beelz, beelz];
        base.glass_opened = [true; 3];
        base.belief = BoardBelief::from_dealt([beelz, beelz, beelz]);
        base.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_BELL_OF_CONFUSION as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);

        // Casting Double-Fist across 10 seeds gives identical obs (no early RNG leak!).
        let mut first_obs = [0.0f32; OBS_DIM];
        for seed in 0..10u64 {
            let mut st = base.clone();
            st.rng = Rng::new(seed + 1);
            st.apply_action(&data, Action::UseDoubleFist, None);
            assert_eq!(st.double_fist_proc_pct, 50);
            let mut obs = [0.0f32; OBS_DIM];
            st.write_obs(&data, &mut obs);
            assert!((obs[6 + 32 + 1] - 0.5).abs() < 1e-6);
            assert!(
                (obs[crate::obs::GLOBAL_DIM + crate::obs::SLOT_P_BUST_OFFSET] - 0.5).abs() < 1e-4
            );
            if seed == 0 {
                first_obs = obs;
            } else {
                assert_eq!(obs, first_obs);
            }
        }

        // Second-pick belief_select_glass_branches splits 50% halve (survives) vs 50% full (busts).
        let mut st_df = base.clone();
        st_df.apply_action(&data, Action::UseDoubleFist, None);
        st_df.apply_action(&data, Action::SelectGlass(0), None);
        let br_df =
            st_df.belief_select_glass_branches(&data, Action::SelectGlass(1).to_index(), 77);
        assert_eq!(br_df.len(), 2);
        let df_sum: f64 = br_df.iter().map(|b| b.0).sum();
        assert!(df_sum.is_finite() && df_sum > 0.0);
        assert!((br_df[0].0 / df_sum - 0.5).abs() < 1e-12);
        assert!((br_df[1].0 / df_sum - 0.5).abs() < 1e-12);
        assert_ne!(br_df[0].1.total_busts, br_df[1].1.total_busts);

        // Bell of Confusion at Lv.1 (50% two glasses): identical obs + 50/50 branch probs.
        let mut st_bell = base;
        st_bell.glass_drinks = [mouth, mouth, mouth];
        st_bell.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st_bell.apply_action(&data, Action::UseBellOfConfusion, None);
        assert_eq!(st_bell.bell_proc_pct, 50);
        let mut obs_bell = [0.0f32; OBS_DIM];
        st_bell.write_obs(&data, &mut obs_bell);
        assert!((obs_bell[6 + 32 + 3] - 0.5).abs() < 1e-6);
        let br_bell =
            st_bell.belief_select_glass_branches(&data, Action::SelectGlass(0).to_index(), 88);
        assert_eq!(br_bell.len(), 2);
        let sum_b: f64 = br_bell.iter().map(|b| b.0).sum();
        assert!(sum_b.is_finite() && sum_b > 0.0);
        assert!((br_bell[0].0 / sum_b - 0.5).abs() < 1e-12);
        assert!((br_bell[1].0 / sum_b - 0.5).abs() < 1e-12);
        let fam_alcs: Vec<i32> = br_bell.iter().map(|b| b.1.fam_alcohol).collect();
        assert!(fam_alcs.contains(&1) && fam_alcs.contains(&2));
    }

    #[test]
    fn win_soul_shop_obs_exposes_clean_next_round_fam_max() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 116);
        st.fam_alcohol = 6;
        st.fam_alcohol_max = 6;
        st.player_alcohol = 12;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.phase, Phase::SoulShop);
        assert!(!st.shop_is_lose);
        st.next_round_alc_bonus = 6;

        let r2_fam_max = data.challenge_fam_alcohol_max(2);
        assert_ne!(r2_fam_max, 6);
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        // player_alc = 0, player_max = 15+6 = 21, fam_alc/fam_max = 0, fam_max = r2_fam_max, fam_needed = r2_fam_max.
        assert_eq!(obs[6 + 6], 0.0);
        assert!((obs[6 + 8] - 21.0 / 99.0).abs() < 1e-6);
        assert_eq!(obs[6 + 11], 0.0);
        assert!((obs[6 + 12] - (r2_fam_max as f32) / 387.0).abs() < 1e-6);
        assert!((obs[6 + 13] - (r2_fam_max as f32) / 387.0).abs() < 1e-6);
    }

    #[test]
    fn belief_fam_accept_branches_enumerates_hangover_and_samples_prohibition() {
        let data = GameData::load_default().unwrap();

        // FAM_HANGOVER on [Check, Check, CoolOff] preserves exact ordered hands (3 unique outcomes x 4 patterns).
        let mut st_h = ChallengeState::new(&data, 117);
        st_h.phase = Phase::FamRuleSuggest;
        st_h.set_pending_fam_rules(&[FAM_HANGOVER]);
        st_h.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_CHECK as u8),
                remain_turns: -1,
                sealed: false,
            },
            HandCard {
                kind: CardKind::Active(TRICK_COOL_OFF as u8),
                remain_turns: -1,
                sealed: false,
            },
        ]);
        let br_h = st_h.belief_fam_accept_branches(&data, 1234, 0x3333);
        assert_eq!(br_h.len(), 3 * data.deck_patterns.len());
        let sum_h: f64 = br_h.iter().map(|b| b.0).sum();
        assert!(sum_h.is_finite() && sum_h > 0.0);
        assert!(br_h.iter().all(|(w, s)| {
            w.is_finite()
                && *w > 0.0
                && s.hand
                    .iter()
                    .filter(|c| c.kind == CardKind::BadBuzz)
                    .count()
                    == 1
        }));

        // FAM_PROHIBITION samples and yields finite positive weights across stratified deck patterns.
        let mut st_p = ChallengeState::new(&data, 118);
        st_p.phase = Phase::FamRuleSuggest;
        st_p.set_pending_fam_rules(&[FAM_PROHIBITION]);
        st_p.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
            remain_turns: -1,
            sealed: false,
        }]);
        let br_p = st_p.belief_fam_accept_branches(&data, 5678, 0x3333);
        let sum_p: f64 = br_p.iter().map(|b| b.0).sum();
        assert!(sum_p.is_finite() && sum_p > 0.0);
        assert!(br_p.iter().all(|(w, _)| w.is_finite() && *w > 0.0));
    }

    fn active(idx: usize) -> HandCard {
        HandCard {
            kind: CardKind::Active(idx as u8),
            remain_turns: -1,
            sealed: false,
        }
    }

    #[test]
    fn challenge_limits_and_strong_boundary() {
        let data = GameData::load_default().unwrap();
        for (round, expected) in [(1, 9), (2, 10), (9, 34), (10, 36), (99, 387)] {
            assert_eq!(data.challenge_fam_alcohol_max(round), expected);
        }
        let mut drink = data.drink(0).clone();
        drink.alcohol = 3;
        assert!(!drink.is_strong());
        drink.alcohol = 4;
        assert!(drink.is_strong());
    }

    #[test]
    fn board_bonus_matches_live_alcohol_before_coin_scaling() {
        let data = GameData::load_default().unwrap();
        for (drinks, expected) in [([1, 1, 1], 30), ([1, 1, 4], 80)] {
            let mut st = ChallengeState::new(&data, 1);
            st.glass_drinks = drinks;
            if drinks[2] == 4 {
                st.add_active_fam_rule(FAM_DOUBLE);
            }
            let before = st.coins;
            st.apply_action(&data, Action::AcceptBoard, None);
            assert_eq!(st.coins - before, expected);
        }
    }

    #[test]
    fn discard_uses_round_and_rule_multipliers() {
        let data = GameData::load_default().unwrap();

        // Normal DrawCard clears Fam rules on entry (`bEndsFamSkillOnBegin = true`) before DiscardExcess.
        let mut st_draw = ChallengeState::new(&data, 1);
        st_draw.add_active_fam_rule(FAM_DOUBLE);
        st_draw.round_coin_multiplier = 2.0;
        st_draw.hand_limit = 3;
        st_draw.hand = HandBuf::from_slice(&[active(TRICK_CHECK); 4]);
        st_draw.resolve_draw_card(&data, &[], None);
        assert_eq!(st_draw.phase, Phase::DiscardExcess);
        assert_eq!(st_draw.active_fam_rules, 0);
        let before_draw = st_draw.coins;
        st_draw.apply_action(
            &data,
            Action::DiscardCardType(active(TRICK_CHECK).kind),
            None,
        );
        assert_eq!(st_draw.coins - before_draw, 40);

        // If Double/Triple is active during DiscardExcess, scaled_coin_gain applies both multipliers.
        for (rule, mult, expected) in [
            (FAM_DOUBLE, 1.0, 40),
            (FAM_TRIPLE, 1.0, 60),
            (FAM_TRIPLE, 2.0, 120),
        ] {
            let mut st = ChallengeState::new(&data, 1);
            st.phase = Phase::DiscardExcess;
            st.add_active_fam_rule(rule);
            st.round_coin_multiplier = mult;
            st.hand_limit = 3;
            st.hand = HandBuf::from_slice(&[active(TRICK_CHECK); 4]);
            let before = st.coins;
            st.apply_action(
                &data,
                Action::DiscardCardType(active(TRICK_CHECK).kind),
                None,
            );
            assert_eq!(st.active_fam_rules, 0);
            assert_eq!(st.coins - before, expected);
        }
    }

    #[test]
    fn doping_counts_double_fist_and_skips_breakthrough_and_kiss() {
        let data = GameData::load_default().unwrap();
        for (trick, action, picks, expected_liver) in [
            (TRICK_DOUBLE_FIST, Action::UseDoubleFist, 2, 2),
            (TRICK_BREAKTHROUGH, Action::UseBreakthrough(0), 0, 0),
            (TRICK_PUKEY_KISS, Action::UsePukeyKiss, 1, 0),
        ] {
            let mut st = ChallengeState::new(&data, 3);
            st.phase = Phase::TrickPhase;
            st.player_alcohol = 5;
            st.glass_drinks = [0; 3];
            st.hand = HandBuf::from_slice(&[active(TRICK_DOPING), active(trick)]);
            st.apply_action(&data, Action::UseDoping, None);
            st.apply_action(&data, action, None);
            for i in 0..picks {
                st.apply_action(&data, Action::SelectGlass(i), None);
            }
            assert_eq!(
                st.hand
                    .iter()
                    .filter(|c| c.kind == CardKind::DemonsLiver(1))
                    .count(),
                expected_liver
            );
        }
    }

    #[test]
    fn envy_is_available_without_special_drinks_and_retry_has_free_reroll() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 2);
        let envy = data
            .souls
            .iter()
            .position(|s| s.soul_id == "SOULS_UNIQUE_ENVY01")
            .unwrap();
        assert_eq!(st.unlocked_special_drink_count(&data), 0);
        assert!(st.soul_eligible(&data, envy, false));
        st.lp = 1;
        st.handle_player_bust(&data, None);
        st.finish_shop_phase(&data, None);
        assert_eq!(st.free_changes_left, 1);
    }

    #[test]
    fn limit_rerolls_check_and_seals_before_board_setup() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::FamRuleSuggest;
        st.player_alcohol = 5;
        st.hand = HandBuf::from_slice(&[
            active(TRICK_CHECK),
            active(TRICK_CHECK),
            active(TRICK_DOPING),
        ]);
        st.set_pending_fam_rules(&[FAM_LIMIT]);
        st.rng = (0..1000)
            .map(Rng::new)
            .find(|&initial| {
                let mut r = initial;
                r.gen_range(2) == 0 && r.chance_f32(1.0 / 3.0) && r.gen_range(2) == 1
            })
            .unwrap();
        st.apply_action(&data, Action::AcceptFamRule, None);
        assert_eq!(st.locked_trick_type, Some(TRICK_DOPING as u8));
        assert!(st.hand[0].sealed && st.hand[1].sealed && !st.hand[2].sealed);
        assert!(!st.has_usable_active_trick(&data, TRICK_CHECK));
        assert!(st.has_usable_active_trick(&data, TRICK_DOPING));
    }

    #[test]
    fn limit_falls_back_when_none_usable_and_seals_resetting_shot_draws() {
        let data = GameData::load_default().unwrap();
        for rule in [FAM_BRAIN_FOG, FAM_TRICK_TAX] {
            let mut st = ChallengeState::new(&data, 2);
            st.player_alcohol = 5;
            st.coins = 99;
            st.hand = HandBuf::from_slice(&[active(TRICK_DOPING)]);
            st.set_pending_fam_rules(&[FAM_LIMIT, rule]);
            st.activate_pending_fam_rules(&data);
            // Ver.1.0.2 (`0x4dd32a4`): falls back to all unsealed active cards when 0 are usable.
            assert_eq!(st.locked_trick_type, Some(TRICK_DOPING as u8));
        }
        let mut st_fallback = ChallengeState::new(&data, 4);
        st_fallback.player_alcohol = 0;
        st_fallback.hand = HandBuf::from_slice(&[active(TRICK_CHECK), active(TRICK_DOPING)]);
        st_fallback.set_pending_fam_rules(&[FAM_LIMIT]);
        st_fallback.activate_pending_fam_rules(&data);
        let chosen = st_fallback.locked_trick_type.expect("fallback lock");
        assert!(st_fallback.hand.iter().any(|c| match c.kind {
            CardKind::Active(sk) => sk != chosen && c.sealed,
            _ => false,
        }));
        let mut st = ChallengeState::new(&data, 5);
        st.phase = Phase::FamRuleSuggest;
        st.player_alcohol = 40;
        st.skill_ranks[TRICK_RESETTING_SHOT] = 3;
        st.hand = HandBuf::from_slice(&[active(TRICK_RESETTING_SHOT); 2]);
        st.set_pending_fam_rules(&[FAM_LIMIT]);
        st.apply_action(&data, Action::AcceptFamRule, None);
        st.apply_action(&data, Action::AcceptBoard, None);
        st.apply_action(&data, Action::UseResettingShot, None);
        assert!(st.hand.len() >= 2);
        assert!(st.hand.iter().all(|c| c.sealed));
    }

    #[test]
    fn prohibition_always_seals_a_lone_check() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 10);
        for _ in 0..16 {
            st.hand = HandBuf::from_slice(&[active(TRICK_CHECK)]);
            st.set_pending_fam_rules(&[FAM_PROHIBITION]);
            st.activate_pending_fam_rules(&data);
            assert!(st.hand[0].sealed);
        }
    }

    #[test]
    fn temporary_drinks_and_water_chaser_strong_transform() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 4);
        st.add_active_fam_rule(FAM_WATER_CHASER);
        assert!((0..64).any(
            |_| st.sample_single_drink(&data, false, false, false) as usize == data.water_idx
        ));
        for seed in 0..128 {
            st.rng = Rng::new(seed);
            let expected = Rng::new(seed).chance_percent(30);
            assert_eq!(
                st.apply_drink_transforms(&data, 1) as usize == data.water_idx,
                expected
            );
        }
        st.clear_active_fam_rules();
        st.add_active_fam_rule(FAM_SUDDEN_DEATH);
        let draws: Vec<_> = (0..64)
            .map(|_| st.sample_single_drink(&data, true, true, false) as usize)
            .collect();
        assert!(draws.contains(&1) && draws.contains(&data.hellspirytus_idx));
        assert!(
            draws
                .iter()
                .all(|&i| matches!(data.drink(i).alcohol, 5 | 9))
        );
    }

    #[test]
    fn triple_preserves_gauge_for_next_suggestion() {
        let data = GameData::load_default().unwrap();
        for n in 1..=2 {
            let mut st = ChallengeState::new(&data, 9);
            st.add_active_fam_rule(FAM_TRIPLE);
            st.glass_drinks = [0; 3];
            st.hand = HandBuf::from_slice(&[]);
            st.apply_cheer_outcomes(&data, &[0, 1][..n], &[], false);
            assert_eq!(st.phase, Phase::FamRuleSuggest);
            assert_eq!(st.fam_rule_gauge, 3 * n as i32 - 3);
            if n == 2 {
                st.set_pending_fam_rules(&[FAM_LIMIT]);
                st.apply_action(&data, Action::AcceptFamRule, None);
                st.apply_cheer_outcomes(&data, &[], &[], false);
                assert_eq!(st.phase, Phase::FamRuleSuggest);
                assert_eq!(st.fam_rule_gauge, 0);
            }
        }
    }

    #[test]
    fn random_pairs_draw_independently_and_reject_conflicts() {
        for (a, b) in [
            (FAM_DOUBLE, FAM_TRIPLE),
            (FAM_SUDDEN_DEATH, FAM_ARMAGEDDON),
            (FAM_LIMIT, FAM_PROHIBITION),
            (FAM_CHAOS_TRICK, FAM_HANGOVER),
            (FAM_BRAIN_FOG, FAM_TRICK_TAX),
        ] {
            assert!(!fam_rules_compatible(a, b));
            assert_eq!(
                sample_fam_pair(&mut Rng::new(1), &[(a, 1, 1.0), (b, 1, 1.0)], 100),
                None
            );
        }
        let singles = [
            (FAM_DOUBLE, 10, 3.0),
            (FAM_TRIPLE, 20, 2.0),
            (FAM_LIMIT, 30, 1.0),
        ];
        for seed in 0..64 {
            let mut rng = Rng::new(seed);
            let mut expected = rng;
            let pair = (0..32).find_map(|_| {
                let mut draw = || singles[expected.weighted_index(3, |i| singles[i].2)].0;
                let a = draw();
                let b = draw();
                ((a == FAM_LIMIT) != (b == FAM_LIMIT)).then_some([a, b])
            });
            assert_eq!(sample_fam_pair(&mut rng, &singles, 100).map(|v| v.0), pair);
            assert_eq!(rng, expected);
        }
    }

    #[test]
    fn demons_blessing_reveals_hidden_glass_and_branches_belief() {
        let data = GameData::load_default().unwrap();
        let make_state = |drinks: [u8; 3], opened: [bool; 3], overridden: Option<(usize, u8)>| {
            let mut st = ChallengeState::new(&data, 77);
            st.phase = Phase::TrickPhase;
            st.skill_ranks[TRICK_DEMONS_BLESSING] = 1;
            st.skill_ranks[TRICK_CHECK] = 1;
            st.glass_drinks = drinks;
            st.glass_intact = [true; 3];
            st.glass_opened = opened;
            st.glass_mult = [1; 3];
            st.belief = BoardBelief::from_dealt(drinks);
            if let Some((slot, ov_drink)) = overridden {
                st.glass_drinks[slot] = ov_drink;
                st.glass_opened[slot] = true;
                st.belief.set_override(slot, ov_drink);
            }
            st.hand = HandBuf::from_slice(&[
                HandCard {
                    kind: CardKind::Active(TRICK_DEMONS_BLESSING as u8),
                    remain_turns: -1,
                    sealed: false,
                },
                HandCard {
                    kind: CardKind::Active(TRICK_CHECK as u8),
                    remain_turns: -1,
                    sealed: false,
                },
            ]);
            st
        };

        // 1. Three distinct hidden drinks: reveals slot and branches equally into 3 worlds.
        let mut st_distinct = make_state([0, 1, 2], [false; 3], None);
        let expected_mult = data.active_tricks[TRICK_DEMONS_BLESSING].primary_value[0].max(2);
        let branches = st_distinct.belief_trick_branches(
            &data,
            Action::UseDemonsBlessing(0).to_index(),
            1234,
            1,
        );
        assert_eq!(branches.len(), 3);
        let prob_sum: f64 = branches.iter().map(|(w, _)| *w).sum();
        assert!(prob_sum.is_finite() && prob_sum > 0.0);
        for &(w, ref br) in &branches {
            assert!((w / prob_sum - 1.0 / 3.0).abs() < 1e-12);
            assert_eq!(br.glass_opened, [true, false, false]);
            assert_eq!(br.glass_mult[0], expected_mult);
            let mut mask = [false; NUM_ACTIONS];
            br.legal_action_mask(&data, &mut mask);
            assert!(!mask[Action::UseCheck(0).to_index()]);
            assert_eq!(br.belief.valid_mask.count_ones(), 2);
        }
        st_distinct.apply_action(&data, Action::UseDemonsBlessing(0), None);
        assert_eq!(st_distinct.glass_opened, [true, false, false]);
        assert_eq!(st_distinct.glass_mult[0], expected_mult);
        assert_eq!(st_distinct.belief.valid_mask.count_ones(), 2);

        // 2. Duplicate hidden drinks [A, A, B]: deduplicates into 2/3 and 1/3 branches.
        let st_dup = make_state([0, 0, 1], [false; 3], None);
        let dup_branches =
            st_dup.belief_trick_branches(&data, Action::UseDemonsBlessing(0).to_index(), 1234, 1);
        assert_eq!(dup_branches.len(), 2);
        let dup_sum: f64 = dup_branches.iter().map(|(w, _)| *w).sum();
        assert!(dup_sum.is_finite() && dup_sum > 0.0);
        let mut probs: Vec<f64> = dup_branches.iter().map(|(w, _)| *w / dup_sum).collect();
        probs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!((probs[0] - 1.0 / 3.0).abs() < 1e-12);
        assert!((probs[1] - 2.0 / 3.0).abs() < 1e-12);

        // 3. Already-opened slot: 1 deterministic branch with updated mult and unchanged belief.
        let mut st_open = make_state([0, 1, 2], [true, false, false], None);
        st_open.belief.observe_original_slot(0, 0);
        let orig_mask = st_open.belief.valid_mask;
        let open_branches =
            st_open.belief_trick_branches(&data, Action::UseDemonsBlessing(0).to_index(), 1234, 1);
        assert_eq!(open_branches.len(), 1);
        assert!((open_branches[0].0 - 1.0).abs() < 1e-6);
        assert_eq!(open_branches[0].1.glass_mult[0], expected_mult);
        assert_eq!(open_branches[0].1.belief.valid_mask, orig_mask);

        // 4. Heaven or Hell overridden slot: preserves override and original remaining-slot mask.
        let st_ov = make_state([0, 1, 2], [false; 3], Some((1, 2)));
        let ov_branches =
            st_ov.belief_trick_branches(&data, Action::UseDemonsBlessing(1).to_index(), 1234, 1);
        assert_eq!(ov_branches.len(), 1);
        assert!((ov_branches[0].0 - 1.0).abs() < 1e-6);
        assert_eq!(ov_branches[0].1.glass_mult[1], expected_mult);
        assert_eq!(ov_branches[0].1.belief.overridden, [None, Some(2), None]);
        assert_eq!(ov_branches[0].1.belief.valid_mask, 0b0011_1111);
    }

    #[test]
    fn challenge_state_serde_roundtrip_ordinary_and_hand_overflow() {
        let data = GameData::load_embedded().unwrap();

        // Ordinary mid-board / shop state round-trip
        let mut st_board = ChallengeState::new(&data, 77);
        st_board.apply_action(&data, Action::AcceptBoard, None);
        let mut st_mod = st_board.clone();
        // Remove a card so dead inline padding beyond inline_len differs if unchecked.
        if !st_mod.hand.is_empty() {
            let last_idx = st_mod.hand.len() - 1;
            let last_card = st_mod.hand[last_idx];
            st_mod.hand.remove(last_idx);
            st_mod.hand.push(last_card);
        }
        let json_board = serde_json::to_string(&st_mod).unwrap();
        let restored_board: ChallengeState = serde_json::from_str(&json_board).unwrap();
        assert_eq!(restored_board, st_mod);
        let mut obs_orig = [0.0f32; OBS_DIM];
        let mut obs_rest = [0.0f32; OBS_DIM];
        st_mod.write_obs(&data, &mut obs_orig);
        restored_board.write_obs(&data, &mut obs_rest);
        assert_eq!(obs_orig, obs_rest);

        // Shop state round-trip
        let mut st_shop = ChallengeState::new(&data, 88);
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = false;
        st_shop.shop_searches_left = 2;
        st_shop.shop_offers = [
            data.find_soul_index_by_id("SOULS_UNIQUE_LUST01"),
            data.find_soul_index_by_id("SOULS_COMMON_BLESSED01"),
            None,
        ];
        let json_shop = serde_json::to_string(&st_shop).unwrap();
        let restored_shop: ChallengeState = serde_json::from_str(&json_shop).unwrap();
        assert_eq!(restored_shop, st_shop);
        st_shop.write_obs(&data, &mut obs_orig);
        restored_shop.write_obs(&data, &mut obs_rest);
        assert_eq!(obs_orig, obs_rest);

        // HandBuf overflow (> 16 cards) round-trip
        let mut st_overflow = ChallengeState::new(&data, 99);
        st_overflow.hand.clear();
        for i in 0..20usize {
            let kind = CardKind::from_type_index(i % crate::action::NUM_CARD_TYPES).unwrap();
            st_overflow.hand.push(HandCard {
                kind,
                remain_turns: if matches!(kind, CardKind::Active(_)) {
                    -1
                } else {
                    2
                },
                sealed: i % 3 == 0,
            });
        }
        assert_eq!(st_overflow.hand.len(), 20);
        let json_overflow = serde_json::to_string(&st_overflow).unwrap();
        let restored_overflow: ChallengeState = serde_json::from_str(&json_overflow).unwrap();
        let bounded_overflow =
            ChallengeState::from_json_bounded(json_overflow.as_bytes(), &data).unwrap();
        assert_eq!(restored_overflow.hand.len(), 20);
        assert_eq!(restored_overflow, st_overflow);
        assert_eq!(bounded_overflow, st_overflow);
        st_overflow.write_obs(&data, &mut obs_orig);
        restored_overflow.write_obs(&data, &mut obs_rest);
        assert_eq!(obs_orig, obs_rest);
    }

    #[test]
    fn soul_tech_trees_match_exact_embedded_chains() {
        let data = GameData::load_embedded().unwrap();
        assert_eq!(data.soul_tech_trees.len(), 9);

        let actual: Vec<(SoulAppearOn, Vec<&str>)> = data
            .soul_tech_trees
            .iter()
            .map(|t| {
                (
                    t.appearance(),
                    t.souls()
                        .iter()
                        .map(|&idx| data.souls[idx].soul_id.as_str())
                        .collect(),
                )
            })
            .collect();

        let expected = vec![
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_DAREKA01",
                    "SOULS_UNIQUE_DAREKA02",
                    "SOULS_UNIQUE_DAREKA03",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_ENVY01",
                    "SOULS_UNIQUE_ENVY02",
                    "SOULS_UNIQUE_ENVY03",
                    "SOULS_UNIQUE_ENVY04",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_GLUTTONY01",
                    "SOULS_UNIQUE_GLUTTONY02",
                    "SOULS_UNIQUE_GLUTTONY03",
                    "SOULS_UNIQUE_GLUTTONY04",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_GREED01",
                    "SOULS_UNIQUE_GREED02",
                    "SOULS_UNIQUE_GREED03",
                    "SOULS_UNIQUE_GREED04",
                ],
            ),
            (
                SoulAppearOn::Lose,
                vec![
                    "SOULS_UNIQUE_ICE01",
                    "SOULS_UNIQUE_ICE02",
                    "SOULS_UNIQUE_ICE03",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_LUST01",
                    "SOULS_UNIQUE_LUST02",
                    "SOULS_UNIQUE_LUST03",
                    "SOULS_UNIQUE_LUST04",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_PRIDE01",
                    "SOULS_UNIQUE_PRIDE02",
                    "SOULS_UNIQUE_PRIDE03",
                    "SOULS_UNIQUE_PRIDE04",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_SLOTH01",
                    "SOULS_UNIQUE_SLOTH02",
                    "SOULS_UNIQUE_SLOTH03",
                    "SOULS_UNIQUE_SLOTH04",
                ],
            ),
            (
                SoulAppearOn::Win,
                vec![
                    "SOULS_UNIQUE_WRATH01",
                    "SOULS_UNIQUE_WRATH02",
                    "SOULS_UNIQUE_WRATH03",
                    "SOULS_UNIQUE_WRATH04",
                ],
            ),
        ];
        assert_eq!(actual, expected);
    }

    #[test]
    fn unique_soul_injection_and_tech_tree_prefix_helpers() {
        let data = GameData::load_embedded().unwrap();
        let lust01 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST01").unwrap();
        let lust02 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST02").unwrap();
        let lust03 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST03").unwrap();
        let lust04 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST04").unwrap();
        let blessed = data
            .find_soul_index_by_id("SOULS_COMMON_BLESSED01")
            .unwrap();
        let gold = data.find_soul_index_by_id("SOULS_SPECIAL_GOLD01").unwrap();
        let charity = data
            .find_soul_index_by_id("SOULS_UNIQUE_CHARITY01")
            .unwrap();
        let ice01 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE01").unwrap();
        let ice02 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE02").unwrap();

        let ice03 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE03").unwrap();
        let lust_tree = data
            .soul_tech_trees
            .iter()
            .find(|t| t.root_id() == lust01)
            .unwrap();
        let ice_tree = data
            .soul_tech_trees
            .iter()
            .find(|t| t.root_id() == ice01)
            .unwrap();

        // 1. Prerequisite enforcement & rejection of Common / Special / out-of-range / unbudgeted Lose
        let mut st = ChallengeState::new(&data, 123);
        assert!(!st.apply_unique_soul(&data, lust02));
        assert!(!st.apply_unique_soul(&data, blessed));
        assert!(!st.apply_unique_soul(&data, gold));
        assert!(!st.apply_unique_soul(&data, data.souls.len()));
        assert!(!st.apply_unique_soul(&data, ice01));
        assert!(st.apply_unique_soul(&data, lust01));
        assert!(st.apply_unique_soul(&data, lust02));
        assert!(!st.apply_unique_soul(&data, lust01));

        // 2. Prefix idempotency & no passive double-count
        let applied = st.apply_tech_tree_prefix(&data, lust_tree, 4);
        assert_eq!(applied, 2);
        assert!(st.owns_soul(lust03) && st.owns_soul(lust04));
        assert_eq!(st.apply_tech_tree_prefix(&data, lust_tree, 4), 0);

        let alc_before = st.passive_alcohol_max_bonus;
        assert!(st.apply_unique_soul(&data, charity));
        assert_eq!(st.passive_alcohol_max_bonus, alc_before + 5);
        assert!(!st.apply_unique_soul(&data, charity));
        assert_eq!(st.passive_alcohol_max_bonus, alc_before + 5);

        // 3. Genuine level-3 bust (max_lp = 1, lp = 0), ICE loss budget, and post-levelup loss
        let mut st_ice = ChallengeState::new(&data, 456);
        assert_eq!(st_ice.max_lp, 0);
        assert_eq!(st_ice.lp, 0);
        assert_eq!(st_ice.apply_tech_tree_prefix(&data, ice_tree, 3), 0);
        assert!(!st_ice.owns_soul(ice01));

        // Reach genuine Lv.3 (max_lp = 1, lp = 1) via battle XP and leave Win shop if opened.
        st_ice.run_alcohol_consumed = data.challenge_xp_bounds(3).0;
        st_ice.fam_alcohol = 999;
        st_ice.handle_fam_bust(&data, None);
        if st_ice.phase == Phase::SoulShop {
            st_ice.apply_action(&data, Action::LeaveSoulShop, None);
        }
        assert_eq!(st_ice.player_level, 3);
        assert_eq!(st_ice.max_lp, 1);
        assert_eq!(st_ice.lp, 1);
        assert_eq!(st_ice.apply_tech_tree_prefix(&data, ice_tree, 3), 0);

        // Solo bust at Lv.3 -> max_lp = 1, lp = 0, non-terminal playable state.
        st_ice.handle_player_bust(&data, None);
        assert_eq!(st_ice.max_lp, 1);
        assert_eq!(st_ice.lp, 0);
        assert!(!st_ice.is_terminal());
        if st_ice.phase == Phase::SoulShop {
            st_ice.apply_action(&data, Action::LeaveSoulShop, None);
        }
        assert_eq!(st_ice.phase, Phase::BoardReroll);
        let init_free = st_ice.free_changes_left;

        // Loss budget is 1: applies only ICE01, updates free_changes_left, never debits LP.
        assert_eq!(st_ice.apply_tech_tree_prefix(&data, ice_tree, 3), 1);
        assert!(st_ice.owns_soul(ice01));
        assert!(!st_ice.owns_soul(ice02));
        assert!(!st_ice.apply_unique_soul(&data, ice02));
        assert_eq!(st_ice.lp, 0);
        assert_eq!(st_ice.free_changes_left, init_free + 1);
        assert_eq!(st_ice.passive_free_change_bonus, 1);

        // Level up to Lv.6 (max_lp = 2, lp = 1) -> loss budget remains 1 until another loss.
        st_ice.run_alcohol_consumed = data.challenge_xp_bounds(6).0 - st_ice.total_battle_xp;
        st_ice.fam_alcohol = 999;
        st_ice.handle_fam_bust(&data, None);
        if st_ice.phase == Phase::SoulShop {
            st_ice.apply_action(&data, Action::LeaveSoulShop, None);
        }
        assert_eq!(st_ice.player_level, 6);
        assert_eq!(st_ice.max_lp, 2);
        assert_eq!(st_ice.lp, 1);
        assert_eq!(st_ice.apply_tech_tree_prefix(&data, ice_tree, 3), 0);

        // Gain another solo bust after leveling up -> max_lp = 2, lp = 0, playable until next bust.
        st_ice.handle_player_bust(&data, None);
        assert_eq!(st_ice.max_lp, 2);
        assert_eq!(st_ice.lp, 0);
        assert!(!st_ice.is_terminal());
        if st_ice.phase == Phase::SoulShop {
            st_ice.apply_action(&data, Action::LeaveSoulShop, None);
        }
        assert_eq!(st_ice.phase, Phase::BoardReroll);
        let init_free_2 = st_ice.free_changes_left;
        assert_eq!(st_ice.apply_tech_tree_prefix(&data, ice_tree, 3), 1);
        assert!(st_ice.owns_soul(ice02));
        assert!(!st_ice.owns_soul(ice03));
        assert_eq!(st_ice.lp, 0);
        assert_eq!(st_ice.free_changes_left, init_free_2 + 1);
        assert_eq!(st_ice.passive_free_change_bonus, 2);

        // Next solo bust at lp == 0 terminates the run cleanly.
        st_ice.handle_player_bust(&data, None);
        assert_eq!(st_ice.phase, Phase::Terminal { cleared: false });
        assert!(!st_ice.apply_unique_soul(&data, charity));
        assert_eq!(st_ice.apply_tech_tree_prefix(&data, lust_tree, 4), 0);

        // 4. SoulShop sanitization removes newly owned offer while preserving LeaveSoulShop
        let mut st_shop = ChallengeState::new(&data, 789);
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = false;
        st_shop.shop_searches_left = 1;
        st_shop.shop_offers = [Some(lust01), Some(blessed), None];
        assert!(st_shop.apply_unique_soul(&data, lust01));
        assert_eq!(st_shop.shop_offers, [None, Some(blessed), None]);
        let mut mask = [false; NUM_ACTIONS];
        st_shop.legal_action_mask(&data, &mut mask);
        assert!(!mask[Action::BuySoulOffer(0).to_index()]);
        assert!(mask[Action::LeaveSoulShop.to_index()]);
    }

    #[test]
    fn snapshot_decode_rejects_corrupt_inputs_and_oversized_json() {
        let data = GameData::load_embedded().unwrap();
        let valid = ChallengeState::new(&data, 77);
        let valid_val = serde_json::to_value(&valid).unwrap();

        let mutate_and_reject = |mutate: fn(&mut serde_json::Value)| {
            let mut val = valid_val.clone();
            mutate(&mut val);
            let json = serde_json::to_string(&val).unwrap();
            assert!(
                serde_json::from_str::<ChallengeState>(&json).is_err(),
                "raw serde_json::from_str unexpectedly accepted {json}"
            );
            assert!(
                ChallengeState::from_json_bounded(json.as_bytes(), &data).is_err(),
                "from_json_bounded unexpectedly accepted {json}"
            );
        };

        // Out-of-range CardKind payloads
        mutate_and_reject(|v| {
            v["hand"] = serde_json::json!([
                {"kind": {"Active": 255}, "remain_turns": -1, "sealed": false}
            ]);
        });
        mutate_and_reject(|v| {
            v["hand"] = serde_json::json!([
                {"kind": {"DemonsLiver": 0}, "remain_turns": 2, "sealed": false}
            ]);
        });
        mutate_and_reject(|v| {
            v["hand"] = serde_json::json!([
                {"kind": {"DemonsLiver": 5}, "remain_turns": 2, "sealed": false}
            ]);
        });

        // pending_fam_rules_len > 2
        mutate_and_reject(|v| {
            v["pending_fam_rules_len"] = serde_json::json!(3);
        });

        // BoardBelief override == 255, multiset >= 12, valid_mask == 127, valid_mask == 0
        mutate_and_reject(|v| {
            v["belief"]["overridden"][0] = serde_json::json!(255);
        });
        mutate_and_reject(|v| {
            v["belief"]["multiset_drinks"][0] = serde_json::json!(12);
        });
        mutate_and_reject(|v| {
            v["belief"]["valid_mask"] = serde_json::json!(127);
        });
        mutate_and_reject(|v| {
            v["belief"]["valid_mask"] = serde_json::json!(0);
        });

        // Invalid LP bounds
        mutate_and_reject(|v| {
            v["lp"] = serde_json::json!(-1);
        });
        mutate_and_reject(|v| {
            v["max_lp"] = serde_json::json!(-1);
            v["lp"] = serde_json::json!(-1);
        });
        mutate_and_reject(|v| {
            v["max_lp"] = serde_json::json!(1);
            v["lp"] = serde_json::json!(2);
        });

        // Invalid phase invariants
        mutate_and_reject(|v| {
            v["phase"] = serde_json::json!("DiscardExcess");
        });
        mutate_and_reject(|v| {
            v["phase"] = serde_json::json!("FamRuleSuggest");
        });
        mutate_and_reject(|v| {
            v["phase"] = serde_json::json!("SoulShop");
        });

        // Non-finite floats (serde_json rejects NaN/Inf on f32 parse; validate also rejects mutated floats)
        let mut nan_state = valid.clone();
        nan_state.round_coin_multiplier = f32::NAN;
        assert!(nan_state.validate(&data).is_err());

        let mut inf_boost = valid.clone();
        inf_boost.round_drink_boosts[0] = f32::INFINITY;
        assert!(inf_boost.validate(&data).is_err());

        // GameData-dependent checks: out-of-range shop index, owned unique in shop, out-of-range owned_unique_souls
        let mut bad_shop = valid.clone();
        bad_shop.phase = Phase::SoulShop;
        bad_shop.shop_searches_left = 1;
        bad_shop.shop_offers = [Some(data.souls.len()), None, None];
        let bad_shop_json = serde_json::to_vec(&bad_shop).unwrap();
        assert!(ChallengeState::from_json_bounded(&bad_shop_json, &data).is_err());

        let lust01 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST01").unwrap();
        let mut owned_offer = valid.clone();
        owned_offer.phase = Phase::SoulShop;
        owned_offer.shop_searches_left = 1;
        owned_offer.insert_owned_soul(lust01);
        owned_offer.shop_offers = [Some(lust01), None, None];
        let owned_offer_json = serde_json::to_vec(&owned_offer).unwrap();
        assert!(ChallengeState::from_json_bounded(&owned_offer_json, &data).is_err());

        let mut bad_owned_bits = valid.clone();
        bad_owned_bits.owned_unique_souls |= 1u64 << data.souls.len();
        let bad_owned_json = serde_json::to_vec(&bad_owned_bits).unwrap();
        assert!(ChallengeState::from_json_bounded(&bad_owned_json, &data).is_err());

        // Oversized JSON rejected before parsing
        let mut oversized = serde_json::to_vec(&valid).unwrap();
        oversized.resize(MAX_SNAPSHOT_JSON_BYTES + 1, b' ');
        let err = ChallengeState::from_json_bounded(&oversized, &data).unwrap_err();
        assert!(err.to_string().contains("exceeds maximum size"), "{err}");
    }

    fn assert_state_and_obs_bit_identical(
        data: &GameData,
        lhs: &ChallengeState,
        rhs: &ChallengeState,
    ) {
        assert_eq!(lhs, rhs);
        assert_eq!(
            lhs.next_round_coin_mult.to_bits(),
            rhs.next_round_coin_mult.to_bits()
        );
        assert_eq!(
            lhs.round_coin_multiplier.to_bits(),
            rhs.round_coin_multiplier.to_bits()
        );
        for (a, b) in lhs
            .next_round_drink_boosts
            .iter()
            .zip(rhs.next_round_drink_boosts.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in lhs
            .round_drink_boosts
            .iter()
            .zip(rhs.round_drink_boosts.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let mut obs_l = [0.0f32; OBS_DIM];
        let mut obs_r = [0.0f32; OBS_DIM];
        lhs.write_obs(data, &mut obs_l);
        rhs.write_obs(data, &mut obs_r);
        for (i, (a, b)) in obs_l.iter().zip(obs_r.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "obs bit mismatch at {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn snapshot_roundtrip_preserves_deterministic_continuation_across_phases() {
        let data = GameData::load_embedded().unwrap();

        // 1. Pending trick phase continuation
        let mut st_trick = ChallengeState::new(&data, 2026);
        st_trick.player_alcohol = 10;
        st_trick.player_alcohol_max = 30;
        st_trick.hand = HandBuf::from_slice(&[
            active(TRICK_CHECK),
            active(TRICK_DOUBLE_FIST),
            HandCard {
                kind: CardKind::DemonsLiver(2),
                remain_turns: 2,
                sealed: false,
            },
        ]);
        st_trick.apply_action(&data, Action::AcceptBoard, None);
        assert_eq!(st_trick.phase, Phase::TrickPhase);

        let bytes_trick = serde_json::to_vec(&st_trick).unwrap();
        let mut rest_trick = ChallengeState::from_json_bounded(&bytes_trick, &data).unwrap();
        assert_state_and_obs_bit_identical(&data, &st_trick, &rest_trick);

        for act in [
            Action::UseCheck(0).to_index(),
            Action::UseDoubleFist.to_index(),
            Action::SelectGlass(1).to_index(),
            Action::SelectGlass(2).to_index(),
        ] {
            let r1 = st_trick.step(&data, act);
            let r2 = rest_trick.step(&data, act);
            assert_eq!(r1.reward.to_bits(), r2.reward.to_bits());
            assert_eq!(r1, r2);
            assert_state_and_obs_bit_identical(&data, &st_trick, &rest_trick);
        }

        // 2. DiscardExcess phase continuation
        let mut st_discard = ChallengeState::new(&data, 2027);
        st_discard.phase = Phase::DiscardExcess;
        st_discard.hand_limit = 2;
        st_discard.round_coin_multiplier = 1.5;
        st_discard.hand = HandBuf::from_slice(&[
            active(TRICK_CHECK),
            active(TRICK_COOL_OFF),
            HandCard {
                kind: CardKind::BadBuzz,
                remain_turns: 1,
                sealed: false,
            },
        ]);
        let bytes_discard = serde_json::to_vec(&st_discard).unwrap();
        let mut rest_discard = ChallengeState::from_json_bounded(&bytes_discard, &data).unwrap();
        assert_state_and_obs_bit_identical(&data, &st_discard, &rest_discard);

        let discard_act = Action::DiscardCardType(CardKind::BadBuzz).to_index();
        let r1 = st_discard.step(&data, discard_act);
        let r2 = rest_discard.step(&data, discard_act);
        assert_eq!(r1, r2);
        assert_state_and_obs_bit_identical(&data, &st_discard, &rest_discard);

        // 3. SoulShop phase continuation
        let lust01 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST01").unwrap();
        let blessed = data
            .find_soul_index_by_id("SOULS_COMMON_BLESSED01")
            .unwrap();
        let mut st_shop = ChallengeState::new(&data, 2028);
        st_shop.coins = 500;
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = false;
        st_shop.shop_searches_left = 2;
        st_shop.shop_offers = [Some(lust01), Some(blessed), None];
        let bytes_shop = serde_json::to_vec(&st_shop).unwrap();
        let mut rest_shop = ChallengeState::from_json_bounded(&bytes_shop, &data).unwrap();
        assert_state_and_obs_bit_identical(&data, &st_shop, &rest_shop);

        for act in [
            Action::BuySoulOffer(0).to_index(),
            Action::LeaveSoulShop.to_index(),
        ] {
            let r1 = st_shop.step(&data, act);
            let r2 = rest_shop.step(&data, act);
            assert_eq!(r1, r2);
            assert_state_and_obs_bit_identical(&data, &st_shop, &rest_shop);
        }
    }

    #[test]
    fn snapshot_rejects_unbounded_draw_counts_and_accepts_bounded_overflow_hand() {
        let data = GameData::load_embedded().unwrap();
        let blessed = data
            .find_soul_index_by_id("SOULS_COMMON_BLESSED01")
            .unwrap();

        let assert_both_reject = |val: &serde_json::Value| {
            let json = serde_json::to_string(val).unwrap();
            assert!(
                serde_json::from_str::<ChallengeState>(&json).is_err(),
                "raw serde_json::from_str unexpectedly accepted {json}"
            );
            assert!(
                ChallengeState::from_json_bounded(json.as_bytes(), &data).is_err(),
                "from_json_bounded unexpectedly accepted {json}"
            );
        };

        // 1. SelectGlass with pending_draw_checks = 2147483647 (and out-of-range 3)
        let mut st_select = ChallengeState::new(&data, 301);
        st_select.phase = Phase::SelectGlass;
        let mut val_pending = serde_json::to_value(&st_select).unwrap();
        val_pending["pending_draw_checks"] = serde_json::json!(i32::MAX);
        assert_both_reject(&val_pending);
        val_pending["pending_draw_checks"] = serde_json::json!(3);
        assert_both_reject(&val_pending);

        // 2. SelectGlass with active Pukey Kiss and pukey_kiss_keep_checks = 2147483647
        let mut st_kiss = st_select.clone();
        st_kiss.pukey_kiss_active = true;
        st_kiss.pukey_kiss_keep_checks = 3;
        let mut val_kiss = serde_json::to_value(&st_kiss).unwrap();
        val_kiss["pukey_kiss_keep_checks"] = serde_json::json!(i32::MAX);
        assert_both_reject(&val_kiss);
        val_kiss["pukey_kiss_keep_checks"] = serde_json::json!(4);
        assert_both_reject(&val_kiss);
        val_kiss["pukey_kiss_active"] = serde_json::json!(false);
        val_kiss["pukey_kiss_keep_checks"] = serde_json::json!(1);
        assert_both_reject(&val_kiss);

        // 3. Win SoulShop with next_round_draw_count = usize::MAX, missing soul, or > hand cap
        let mut st_shop = ChallengeState::new(&data, 302);
        st_shop.phase = Phase::SoulShop;
        st_shop.shop_is_lose = false;
        st_shop.shop_searches_left = 1;
        st_shop.next_round_draw_soul = Some(blessed as u8);
        st_shop.next_round_draw_count = 1;
        assert!(
            ChallengeState::from_json_bounded(&serde_json::to_vec(&st_shop).unwrap(), &data)
                .is_ok()
        );

        let mut val_draw_max = serde_json::to_value(&st_shop).unwrap();
        val_draw_max["next_round_draw_count"] = serde_json::json!(usize::MAX);
        assert_both_reject(&val_draw_max);

        val_draw_max["next_round_draw_count"] = serde_json::json!(3);
        assert_both_reject(&val_draw_max);

        val_draw_max["next_round_draw_count"] = serde_json::json!(1);
        val_draw_max["next_round_draw_soul"] = serde_json::Value::Null;
        assert_both_reject(&val_draw_max);

        // 4. Legitimate 20-card overflow hand succeeds through from_json_bounded
        let mut st_overflow = ChallengeState::new(&data, 303);
        st_overflow.phase = Phase::DiscardExcess;
        st_overflow.hand.clear();
        for i in 0..20usize {
            let kind = CardKind::from_type_index(i % crate::action::NUM_CARD_TYPES).unwrap();
            st_overflow.hand.push(HandCard {
                kind,
                remain_turns: if matches!(kind, CardKind::Active(_)) {
                    -1
                } else {
                    2
                },
                sealed: i % 3 == 0,
            });
        }
        let bytes = serde_json::to_vec(&st_overflow).unwrap();
        let restored = ChallengeState::from_json_bounded(&bytes, &data).unwrap();
        assert_eq!(restored.hand.len(), 20);
        assert_eq!(restored, st_overflow);
    }

    #[test]
    fn snapshot_rejects_contradictory_board_belief() {
        let data = GameData::load_embedded().unwrap();
        let mouth = 0u8;
        let quila = 1u8;
        let hell = data.hellspirytus_idx as u8;
        let water = data.water_idx as u8;

        // 1. UseCheck(0) legal in TrickPhase, belief = 3x mouth (valid_mask=63), glass_drinks[0] = quila
        let mut st = ChallengeState::new(&data, 401);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 10;
        st.player_alcohol_max = 30;
        st.hand = HandBuf::from_slice(&[active(TRICK_CHECK)]);
        st.glass_intact = [true; 3];
        st.glass_opened = [false; 3];
        st.glass_drinks = [quila, mouth, mouth];
        st.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);

        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::UseCheck(0).to_index()]);

        let json_contra = serde_json::to_vec(&st).unwrap();
        assert!(serde_json::from_slice::<ChallengeState>(&json_contra).is_err());
        assert!(ChallengeState::from_json_bounded(&json_contra, &data).is_err());
        assert!(st.validate(&data).is_err());

        // 2. Opened slot agrees with one world but disagrees with other surviving worlds
        let mut st_open_bad = st.clone();
        st_open_bad.glass_drinks = [mouth, quila, hell];
        st_open_bad.glass_opened = [true, false, false];
        st_open_bad.belief = BoardBelief::from_dealt([mouth, quila, hell]);
        let json_open_bad = serde_json::to_vec(&st_open_bad).unwrap();
        assert!(ChallengeState::from_json_bounded(&json_open_bad, &data).is_err());

        // 3. Overridden slot must be opened
        let mut st_ov_unopened = st.clone();
        st_ov_unopened.glass_drinks = [water, mouth, mouth];
        st_ov_unopened.glass_opened = [false; 3];
        st_ov_unopened.belief = BoardBelief::from_dealt([mouth, mouth, mouth]);
        st_ov_unopened.belief.set_override(0, water);
        let json_ov_unopened = serde_json::to_vec(&st_ov_unopened).unwrap();
        assert!(ChallengeState::from_json_bounded(&json_ov_unopened, &data).is_err());
    }

    #[test]
    fn snapshot_validates_progression_prerequisites_and_loss_budget() {
        let data = GameData::load_embedded().unwrap();
        let ice01 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE01").unwrap();
        let ice02 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE02").unwrap();
        let ice03 = data.find_soul_index_by_id("SOULS_UNIQUE_ICE03").unwrap();
        let lust01 = data.find_soul_index_by_id("SOULS_UNIQUE_LUST01").unwrap();
        let ice_tree = data
            .soul_tech_trees
            .iter()
            .find(|t| t.root_id() == ice01)
            .unwrap();
        let lust_tree = data
            .soul_tech_trees
            .iter()
            .find(|t| t.root_id() == lust01)
            .unwrap();

        // 1. Unearned Lose shop at level 1 (0 LP deficit) with ICE03 offered
        let mut st_unearned = ChallengeState::new(&data, 501);
        st_unearned.coins = 10;
        st_unearned.phase = Phase::SoulShop;
        st_unearned.shop_is_lose = true;
        st_unearned.shop_searches_left = 1;
        st_unearned.shop_offers = [Some(ice03), None, None];
        assert!(
            ChallengeState::from_json_bounded(&serde_json::to_vec(&st_unearned).unwrap(), &data)
                .is_err()
        );

        // 2. Forged level-1 max_lp = 1 (with lp = 0)
        let mut st_forged_lp = ChallengeState::new(&data, 502);
        st_forged_lp.max_lp = 1;
        st_forged_lp.lp = 0;
        assert!(
            ChallengeState::from_json_bounded(&serde_json::to_vec(&st_forged_lp).unwrap(), &data)
                .is_err()
        );

        // Construct genuine Lv.3 state after 1 real bust (max_lp = 1, lp = 0)
        let mut st_lv3_lost = ChallengeState::new(&data, 503);
        st_lv3_lost.run_alcohol_consumed = data.challenge_xp_bounds(3).0;
        st_lv3_lost.fam_alcohol = 999;
        st_lv3_lost.handle_fam_bust(&data, None);
        if st_lv3_lost.phase == Phase::SoulShop {
            st_lv3_lost.apply_action(&data, Action::LeaveSoulShop, None);
        }
        assert_eq!(st_lv3_lost.player_level, 3);
        assert_eq!(st_lv3_lost.max_lp, 1);
        assert_eq!(st_lv3_lost.lp, 1);
        st_lv3_lost.handle_player_bust(&data, None);
        assert_eq!(st_lv3_lost.max_lp, 1);
        assert_eq!(st_lv3_lost.lp, 0);
        assert_eq!(st_lv3_lost.phase, Phase::SoulShop);
        assert!(st_lv3_lost.shop_is_lose);
        assert_eq!(st_lv3_lost.shop_offers, [Some(ice01), None, None]);

        // 3a. Missing parent unique soul owned (ICE02 owned without ICE01) after a real loss
        let mut st_missing_owned_parent = st_lv3_lost.clone();
        st_missing_owned_parent.shop_offers = [None; 3];
        st_missing_owned_parent.insert_owned_soul(ice02);
        assert!(
            ChallengeState::from_json_bounded(
                &serde_json::to_vec(&st_missing_owned_parent).unwrap(),
                &data
            )
            .is_err()
        );

        // 3b. Missing parent unique soul offered in Lose shop (ICE02 offered without ICE01)
        let mut st_missing_offer_parent = st_lv3_lost.clone();
        st_missing_offer_parent.shop_offers = [Some(ice02), None, None];
        assert!(
            ChallengeState::from_json_bounded(
                &serde_json::to_vec(&st_missing_offer_parent).unwrap(),
                &data
            )
            .is_err()
        );

        // 3c. Lose offer exceeding loss budget (ICE01 already owned, ICE02 offered on 1-loss budget)
        let mut st_over_budget_offer = st_lv3_lost.clone();
        st_over_budget_offer.insert_owned_soul(ice01);
        st_over_budget_offer.shop_offers = [Some(ice02), None, None];
        assert!(
            ChallengeState::from_json_bounded(
                &serde_json::to_vec(&st_over_budget_offer).unwrap(),
                &data
            )
            .is_err()
        );

        // 4. Positive: empty shop after apply_tech_tree_prefix remains legal in both Lose and Win shops
        let mut st_empty_lose = st_lv3_lost.clone();
        assert_eq!(st_empty_lose.apply_tech_tree_prefix(&data, ice_tree, 3), 1);
        assert_eq!(st_empty_lose.shop_offers, [None; 3]);
        let restored_lose =
            ChallengeState::from_json_bounded(&serde_json::to_vec(&st_empty_lose).unwrap(), &data)
                .unwrap();
        assert_eq!(restored_lose, st_empty_lose);

        let mut st_empty_win = ChallengeState::new(&data, 504);
        st_empty_win.phase = Phase::SoulShop;
        st_empty_win.shop_is_lose = false;
        st_empty_win.shop_searches_left = 1;
        st_empty_win.shop_offers = [Some(lust01), None, None];
        assert_eq!(st_empty_win.apply_tech_tree_prefix(&data, lust_tree, 1), 1);
        assert_eq!(st_empty_win.shop_offers, [None; 3]);
        let restored_win =
            ChallengeState::from_json_bounded(&serde_json::to_vec(&st_empty_win).unwrap(), &data)
                .unwrap();
        assert_eq!(restored_win, st_empty_win);
    }

    #[test]
    fn final_round_terminal_victories_clear_turn_local_state_and_roundtrip_bounded() {
        let data = GameData::load_embedded().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let final_round = data.challenge.rounds.len();

        let assert_turn_local_clean = |st: &ChallengeState| {
            assert_eq!(st.double_fist_remaining, 0);
            assert_eq!(st.double_fist_proc_pct, 0);
            assert_eq!(st.first_player_pick, None);
            assert!(!st.bell_of_confusion_active);
            assert_eq!(st.bell_proc_pct, 0);
            assert!(!st.skip_player_pick);
            assert!(!st.pukey_kiss_active);
            assert_eq!(st.pukey_kiss_keep_checks, 0);
            assert_eq!(st.pending_draw_checks, 0);
            assert_eq!(st.pending_doping_casts, [0; 4]);
            assert_eq!(st.locked_trick_type, None);
            assert_eq!(st.req_alcohol_addition, 0);
            assert_eq!(st.trick_coin_cost, 0);
        };

        let assert_legal_step = |st: &mut ChallengeState, act: Action| -> StepResult {
            let mut mask = [false; NUM_ACTIONS];
            st.legal_action_mask(&data, &mut mask);
            let idx = act.to_index();
            assert!(
                mask[idx],
                "expected action {act:?} to be legal in {:?}",
                st.phase
            );
            st.step(&data, idx)
        };

        // 1. Round 99 Pukey Kiss -> glass selection -> shifted drink triggers solo Fam bust -> Phase::Terminal
        let mouth = 0u8;
        let mut st_kiss = ChallengeState::new(&data, 601);
        st_kiss.round = final_round;
        st_kiss.fam_alcohol_max = data.challenge_fam_alcohol_max(final_round);
        let mouth_alc = st_kiss.preview_fam_drink_delta(data.drink(mouth as usize), 1, 1);
        let hell_alc = st_kiss.preview_fam_drink_delta(data.drink(hell as usize), 1, 1);
        assert!(hell_alc > mouth_alc);
        st_kiss.fam_alcohol = (st_kiss.fam_alcohol_max - mouth_alc - 1).max(0);
        st_kiss.player_alcohol = (st_kiss.player_alcohol_max - 1).max(0);
        st_kiss.glass_drinks = [hell, mouth, mouth];
        st_kiss.glass_opened = [false; 3];
        st_kiss.belief = BoardBelief::from_dealt([hell, mouth, mouth]);
        st_kiss.hand = HandBuf::from_slice(&[active(TRICK_PUKEY_KISS)]);
        st_kiss.skill_ranks[TRICK_PUKEY_KISS] = 2;
        st_kiss.validate(&data).unwrap();

        assert_legal_step(&mut st_kiss, Action::AcceptBoard);
        assert_eq!(st_kiss.phase, Phase::TrickPhase);

        assert_legal_step(&mut st_kiss, Action::UsePukeyKiss);
        assert_eq!(st_kiss.phase, Phase::SelectGlass);
        assert!(st_kiss.pukey_kiss_active);
        assert!(st_kiss.pukey_kiss_keep_checks > 0);

        let res_kiss = assert_legal_step(&mut st_kiss, Action::SelectGlass(0));
        assert!(res_kiss.done);
        assert!(res_kiss.cleared);
        assert_eq!(st_kiss.phase, Phase::Terminal { cleared: true });
        assert_turn_local_clean(&st_kiss);
        st_kiss.validate(&data).unwrap();

        let bytes_kiss = serde_json::to_vec(&st_kiss).unwrap();
        let restored_kiss = ChallengeState::from_json_bounded(&bytes_kiss, &data).unwrap();
        assert_eq!(restored_kiss, st_kiss);

        // 2. Round 99 Breakthrough proc -> Fam glass selection -> solo Fam bust -> Phase::Terminal
        let mut st_bt = (602u64..800)
            .map(|seed| {
                let mut st = ChallengeState::new(&data, seed);
                st.round = final_round;
                st.fam_alcohol_max = data.challenge_fam_alcohol_max(final_round);
                st.fam_alcohol = st.fam_alcohol_max - 1;
                st.skill_ranks[TRICK_BREAKTHROUGH] = 1;
                st.player_alcohol = st.effective_threshold(&data, TRICK_BREAKTHROUGH, 1);
                assert!(st.player_alcohol < st.player_alcohol_max);
                st.glass_drinks = [hell, hell, hell];
                st.glass_opened = [false; 3];
                st.belief = BoardBelief::from_dealt([hell, hell, hell]);
                st.hand = HandBuf::from_slice(&[active(TRICK_BREAKTHROUGH)]);
                st.step(&data, Action::AcceptBoard.to_index());
                st
            })
            .find(|st| {
                let eff = st.effective_rank(&data, TRICK_BREAKTHROUGH) as usize;
                let def = &data.active_tricks[TRICK_BREAKTHROUGH];
                let mut probe = st.rng;
                eff >= 1
                    && def.secondary_value[eff] > 0
                    && probe.chance_percent(def.proc_percent[eff])
            })
            .expect("expected a seed where Breakthrough procs");

        assert_eq!(st_bt.phase, Phase::TrickPhase);
        st_bt.validate(&data).unwrap();

        let res_bt = assert_legal_step(&mut st_bt, Action::UseBreakthrough(0));
        assert!(res_bt.done);
        assert!(res_bt.cleared);
        assert_eq!(st_bt.phase, Phase::Terminal { cleared: true });
        assert_turn_local_clean(&st_bt);
        st_bt.validate(&data).unwrap();

        let bytes_bt = serde_json::to_vec(&st_bt).unwrap();
        let restored_bt = ChallengeState::from_json_bounded(&bytes_bt, &data).unwrap();
        assert_eq!(restored_bt, st_bt);
    }

    #[test]
    fn hard_modifiers_astaquila_ignores_fam_alcohol_pct_and_doubles_combo_weight() {
        let data = GameData::load_embedded().unwrap();
        assert!(data.hard_fam_ignores_alcohol_cond(FAM_ASTAQUILA));
        assert!(
            (data.hard_fam_combo_weight_mult(FAM_DEMONS_DECREE, FAM_ASTAQUILA) - 2.0).abs()
                <= 1.0e-6
        );

        let mut st = ChallengeState::new(&data, 7);
        st.round = 55;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 15;
        assert_eq!(st.effective_fam_table_level(&data), 3);

        // Without Drink 120 unlocked, Astaquila remains ineligible and never rolled.
        st.unlocked_drinks &= !(1u16 << data.astaquila_idx);
        assert!(!st.fam_rule_eligible(&data, FAM_ASTAQUILA));
        for seed in 0..64u64 {
            let mut roll_st = st.clone();
            roll_st.rng = Rng::new(seed + 1);
            roll_st.roll_fam_suggestion(&data, false, None);
            assert!(
                !roll_st.pending_fam_rules[..roll_st.pending_fam_rules_len as usize]
                    .contains(&(FAM_ASTAQUILA as u8))
            );
        }

        // With Drink 120 unlocked, HardModifiers ignores the 50% fam_alcohol gate even at 0
        // in both eligibility and roll_fam_suggestion.
        st.unlocked_drinks |= 1u16 << data.astaquila_idx;
        assert!(st.fam_rule_eligible(&data, FAM_ASTAQUILA));
        let rolled_asta = (0..128u64).any(|seed| {
            let mut roll_st = st.clone();
            roll_st.rng = Rng::new(seed + 1);
            roll_st.roll_fam_suggestion(&data, false, None);
            roll_st.pending_fam_rules[..roll_st.pending_fam_rules_len as usize]
                == [FAM_ASTAQUILA as u8]
        });
        assert!(
            rolled_asta,
            "expected roll_fam_suggestion at fam_alcohol=0 to suggest FAM_ASTAQUILA"
        );

        // Remove random_pair from Level 3 combos so (13,6) vs (2,12) verifies exact 2.0 ratio
        // in belief_fam_change_branches without random_pair variance.
        let mut exact_data = data.clone();
        exact_data.fam_tables[2].combos.retain(|c| !c.random_pair);
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 10;
        st.unlocked_drinks = (1u16 << NUM_DRINKS) - 1;
        let branches = st.belief_fam_change_branches(&exact_data, 42);

        let mut prob_asta_combo = 0.0f64;
        let mut prob_base_combo = 0.0f64;
        let a_bits = (1u32 << FAM_DEMONS_DECREE) | (1u32 << FAM_ASTAQUILA);
        let b_bits = (1u32 << FAM_TRIPLE) | (1u32 << FAM_LIMIT);
        for (p, _, next) in &branches {
            if next.pending_fam_rules_len == 2 {
                let mask =
                    (1u32 << next.pending_fam_rules[0]) | (1u32 << next.pending_fam_rules[1]);
                if mask == a_bits {
                    prob_asta_combo += *p;
                } else if mask == b_bits {
                    prob_base_combo += *p;
                }
            }
        }
        assert!(
            prob_base_combo > 0.0,
            "expected Triple+Limit combo in Level 3"
        );
        assert!(
            (prob_asta_combo - 2.0 * prob_base_combo).abs() <= 1.0e-5,
            "prob_asta_combo={prob_asta_combo}, prob_base_combo={prob_base_combo}"
        );
    }

    #[test]
    fn hard_modifiers_zero_sum_fallback_extreme_finite_and_33rd_combo() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let base_data = GameData::load_embedded().unwrap();

        let mut base_st = ChallengeState::new(&base_data, 17);
        base_st.round = 55;
        base_st.phase = Phase::FamRuleSuggest;
        base_st.fam_alcohol = 10;
        base_st.fam_alcohol_max = 15;
        base_st.unlocked_drinks = (1u16 << NUM_DRINKS) - 1;

        // 1. All-zero single multipliers fall back to positive base weights in both roll & belief.
        let mut zero_single_data = base_data.clone();
        zero_single_data.hard_fam_skill_weight_mult = [0.0; NUM_FAM_SKILLS];
        let branches_zero_s = base_st.belief_fam_change_branches(&zero_single_data, 42);
        assert!(
            branches_zero_s
                .iter()
                .any(|(p, _, st)| st.pending_fam_rules_len == 1 && *p > 0.0),
            "expected single fallback branches when all single mults are 0"
        );
        let mut roll_zero_s = base_st.clone();
        roll_zero_s.roll_fam_suggestion(&zero_single_data, false, None);
        assert!(roll_zero_s.pending_fam_rules_len >= 1);

        // 2. All-zero combo multipliers (without random_pair) fall back to positive base combo weights.
        let mut zero_combo_data = base_data.clone();
        zero_combo_data.fam_tables[2]
            .combos
            .retain(|c| !c.random_pair);
        zero_combo_data.hard_fam_skill_combo_weight_mult = [0.0; NUM_FAM_SKILLS];
        let branches_zero_c = base_st.belief_fam_change_branches(&zero_combo_data, 42);
        let a_bits = (1u32 << FAM_DEMONS_DECREE) | (1u32 << FAM_ASTAQUILA);
        let b_bits = (1u32 << FAM_TRIPLE) | (1u32 << FAM_LIMIT);
        let p_a: f64 = branches_zero_c
            .iter()
            .filter(|(_, _, s)| {
                s.pending_fam_rules_len == 2
                    && ((1u32 << s.pending_fam_rules[0]) | (1u32 << s.pending_fam_rules[1]))
                        == a_bits
            })
            .map(|(p, _, _)| *p)
            .sum();
        let p_b: f64 = branches_zero_c
            .iter()
            .filter(|(_, _, s)| {
                s.pending_fam_rules_len == 2
                    && ((1u32 << s.pending_fam_rules[0]) | (1u32 << s.pending_fam_rules[1]))
                        == b_bits
            })
            .map(|(p, _, _)| *p)
            .sum();
        assert!(
            p_a > 0.0 && (p_a - p_b).abs() <= 1.0e-5,
            "p_a={p_a}, p_b={p_b}"
        );

        // 3. Nontrivial single multiplier (3.0) scales single probability by 3x relative to unscaled.
        let mut single3_data = base_data.clone();
        single3_data.fam_tables[2].skills = vec![
            FamTableEntry {
                skill_idx: FAM_TRIPLE,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 60,
            },
            FamTableEntry {
                skill_idx: FAM_ASTAQUILA,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 80,
            },
        ];
        single3_data.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        single3_data.hard_fam_skill_weight_mult[FAM_ASTAQUILA] = 3.0;
        let mut st_single3 = base_st.clone();
        st_single3.fam_alcohol = 0; // p_combo == 0
        let branches_s3 = st_single3.belief_fam_change_branches(&single3_data, 42);
        let p_triple: f64 = branches_s3
            .iter()
            .filter(|(_, _, s)| {
                s.pending_fam_rules[..s.pending_fam_rules_len as usize] == [FAM_TRIPLE as u8]
            })
            .map(|(p, _, _)| *p)
            .sum();
        let p_asta: f64 = branches_s3
            .iter()
            .filter(|(_, _, s)| {
                s.pending_fam_rules[..s.pending_fam_rules_len as usize] == [FAM_ASTAQUILA as u8]
            })
            .map(|(p, _, _)| *p)
            .sum();
        assert!(
            p_triple > 0.0 && (p_asta - 3.0 * p_triple).abs() <= 1.0e-5,
            "p_asta={p_asta}, p_triple={p_triple}"
        );

        // 4. Extreme 1.0e20 single + combo multipliers on a compatible pair stay finite and sum to 1.0.
        let mut extreme_data = base_data.clone();
        extreme_data.fam_tables[2].combos.retain(|c| !c.random_pair);
        extreme_data.fam_tables[2].combo_base_chance = 1.0;
        extreme_data.hard_fam_skill_weight_mult[FAM_DEMONS_DECREE] = 1.0e20;
        extreme_data.hard_fam_skill_weight_mult[FAM_ASTAQUILA] = 1.0e20;
        extreme_data.hard_fam_skill_combo_weight_mult[FAM_DEMONS_DECREE] = 1.0e20;
        extreme_data.hard_fam_skill_combo_weight_mult[FAM_ASTAQUILA] = 1.0e20;

        let mut st_extreme = base_st.clone();
        st_extreme.fam_alcohol = st_extreme.fam_alcohol_max;
        st_extreme.roll_fam_suggestion(&extreme_data, false, None);
        assert_eq!(
            ((1u32 << st_extreme.pending_fam_rules[0]) | (1u32 << st_extreme.pending_fam_rules[1])),
            a_bits
        );
        let branches_extreme = st_extreme.belief_fam_change_branches(&extreme_data, 42);
        assert!(!branches_extreme.is_empty());
        let sum_extreme: f64 = branches_extreme
            .iter()
            .map(|(w, _, _)| {
                assert!(w.is_finite() && *w > 0.0, "invalid weight {w}");
                *w
            })
            .sum();
        assert!(
            sum_extreme.is_finite() && sum_extreme > 0.0,
            "sum={sum_extreme}"
        );

        // 5. 33rd eligible combo after 32 zeroed-out eligible combos is not truncated.
        let mut uncapped_data = base_data.clone();
        uncapped_data.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        uncapped_data.hard_fam_skill_combo_weight_mult[FAM_TRIPLE] = 0.0;
        let zeroed_combo = FamComboEntry {
            skill_a: Some(FAM_TRIPLE),
            skill_b: Some(FAM_LIMIT),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 100,
        };
        let target_combo = FamComboEntry {
            skill_a: Some(FAM_DEMONS_DECREE),
            skill_b: Some(FAM_ASTAQUILA),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 120,
        };
        uncapped_data.fam_tables[2].combos = vec![zeroed_combo; 32];
        uncapped_data.fam_tables[2].combos.push(target_combo);
        uncapped_data.fam_tables[2].combo_base_chance = 1.0;

        let table3 = &uncapped_data.fam_tables[2];
        let singles3 = base_st.collect_eligible_fam_singles(&uncapped_data, 15, 15, table3);
        let combos3 =
            base_st.collect_eligible_fam_combos(&uncapped_data, 15, 15, table3, &singles3);
        assert_eq!(combos3.len(), 1, "expected 33rd combo only: {combos3:?}");
        assert_eq!(combos3[0].0, 32);
        assert!(combos3[0].1.is_finite() && combos3[0].1 > 0.0);

        let mut st_33 = base_st.clone();
        st_33.fam_alcohol = 15;
        st_33.roll_fam_suggestion(&uncapped_data, false, None);
        assert_eq!(
            ((1u32 << st_33.pending_fam_rules[0]) | (1u32 << st_33.pending_fam_rules[1])),
            a_bits
        );
    }

    #[test]
    fn step_crn_resyncs_next_round_and_shop_across_divergent_rng_consumption() {
        let data = GameData::load_embedded().unwrap();
        let base = (0u64..100)
            .map(|seed| {
                let mut st = ChallengeState::new(&data, seed);
                st.start_new_round(&data, 2, None);
                st.coins = 1000;
                st.fam_alcohol = st.fam_alcohol_max - 1;
                st
            })
            .find(|st| {
                let has_lethal_other = |s: &ChallengeState| {
                    (1..=2).all(|slot| data.drink(s.glass_drinks[slot] as usize).alcohol >= 1)
                };
                if !has_lethal_other(st) {
                    return false;
                }
                let mut probe = st.clone();
                probe.step(&data, Action::RerollBoard.to_index());
                has_lethal_other(&probe)
            })
            .expect("expected a Round 2 state where both pre- and post-reroll boards defeat Fam");

        let mut s1 = base.clone();
        let mut s2 = base;
        let mut clk1 = CrnClock::new(12345);
        let mut clk2 = CrnClock::new(12345);

        s1.step_crn(&data, Action::RerollBoard.to_index(), &mut clk1);
        assert_ne!(s1.rng, s2.rng);

        for (st, clk) in [(&mut s1, &mut clk1), (&mut s2, &mut clk2)] {
            st.step_crn(&data, Action::AcceptBoard.to_index(), clk);
            st.step_crn(&data, Action::EndTrickPhase.to_index(), clk);
            let res = st.step_crn(&data, Action::SelectGlass(0).to_index(), clk);
            assert!(res.round_cleared);
            assert_eq!(st.phase, Phase::SoulShop);
            assert!(!st.shop_is_lose);
        }

        assert!(s1.shop_offers.iter().any(|o| o.is_some()));
        assert_eq!(s1.shop_offers, s2.shop_offers);

        s1.step_crn(&data, Action::LeaveSoulShop.to_index(), &mut clk1);
        s2.step_crn(&data, Action::LeaveSoulShop.to_index(), &mut clk2);

        assert_eq!(s1.round, 3);
        assert_eq!(s2.round, 3);
        assert_eq!(s1.turn_in_round, 1);
        assert_eq!(s2.turn_in_round, 1);
        assert_eq!(s1.hand, s2.hand);
        assert_eq!(s1.glass_drinks, s2.glass_drinks);
        assert_eq!(s1.rng, s2.rng);
    }

    #[test]
    fn step_crn_double_bust_rematch_increments_rematch_seq_and_avoids_identical_loop() {
        let data = GameData::load_embedded().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mut st = ChallengeState::new(&data, 7);
        let mut clock = CrnClock::new(98765);

        st.fam_alcohol = st.fam_alcohol_max - 1;
        st.glass_drinks = [0, hell, hell];
        st.belief = BoardBelief::from_dealt([0, hell, hell]);
        st.step_crn(&data, Action::AcceptBoard.to_index(), &mut clock);
        st.step_crn(&data, Action::EndTrickPhase.to_index(), &mut clock);
        st.step_crn(&data, Action::SelectGlass(0).to_index(), &mut clock);
        if st.phase == Phase::SoulShop {
            st.step_crn(&data, Action::LeaveSoulShop.to_index(), &mut clock);
        }

        assert_eq!(st.round, 2);
        assert_eq!(st.turn_in_round, 1);
        assert_eq!(clock.rematch_seq(), 0);
        let pre_rematch_rng = st.rng;

        st.player_alcohol = st.player_alcohol_max - 1;
        st.fam_alcohol = st.fam_alcohol_max - 1;
        st.glass_drinks = [hell, hell, hell];
        st.belief = BoardBelief::from_dealt([hell, hell, hell]);
        st.step_crn(&data, Action::AcceptBoard.to_index(), &mut clock);
        st.step_crn(&data, Action::EndTrickPhase.to_index(), &mut clock);
        let res = st.step_crn(&data, Action::SelectGlass(0).to_index(), &mut clock);

        assert!(!res.done);
        assert!(!res.round_cleared);
        assert!(!res.player_busted);
        assert_eq!(st.round, 2);
        assert_eq!(st.turn_in_round, 1);
        assert_eq!(st.effective_turn_in_round(), 2);
        assert_eq!(st.phase, Phase::BoardReroll);
        assert_eq!(clock.rematch_seq(), 1);
        assert_ne!(st.rng, pre_rematch_rng);
    }

    #[test]
    fn step_crn_resets_rematch_seq_on_win_shop_next_round_and_player_bust_retry() {
        let data = GameData::load_embedded().unwrap();
        let hell = data.hellspirytus_idx as u8;

        let mut st_a = ChallengeState::new(&data, 7);
        let mut clk_a = CrnClock::new(98765);
        st_a.fam_alcohol = st_a.fam_alcohol_max - 1;
        st_a.glass_drinks = [0, hell, hell];
        st_a.belief = BoardBelief::from_dealt([0, hell, hell]);
        st_a.step_crn(&data, Action::AcceptBoard.to_index(), &mut clk_a);
        st_a.step_crn(&data, Action::EndTrickPhase.to_index(), &mut clk_a);
        st_a.step_crn(&data, Action::SelectGlass(0).to_index(), &mut clk_a);
        if st_a.phase == Phase::SoulShop {
            st_a.step_crn(&data, Action::LeaveSoulShop.to_index(), &mut clk_a);
        }
        assert_eq!(st_a.round, 2);
        assert_eq!(clk_a.rematch_seq(), 0);

        let mut st_b = st_a.clone();
        let mut clk_b = clk_a;
        let pre_rematch_rng = st_b.rng;

        st_b.player_alcohol = st_b.player_alcohol_max - 1;
        st_b.fam_alcohol = st_b.fam_alcohol_max - 1;
        st_b.glass_drinks = [hell, hell, hell];
        st_b.belief = BoardBelief::from_dealt([hell, hell, hell]);
        st_b.step_crn(&data, Action::AcceptBoard.to_index(), &mut clk_b);
        st_b.step_crn(&data, Action::EndTrickPhase.to_index(), &mut clk_b);
        let rematch_res = st_b.step_crn(&data, Action::SelectGlass(0).to_index(), &mut clk_b);
        assert!(!rematch_res.done && !rematch_res.round_cleared && !rematch_res.player_busted);
        assert_eq!(clk_b.rematch_seq(), 1);
        assert_ne!(st_b.rng, pre_rematch_rng);

        for (st, clk) in [(&mut st_a, &mut clk_a), (&mut st_b, &mut clk_b)] {
            st.player_alcohol = 0;
            st.fam_alcohol = st.fam_alcohol_max - 1;
            st.glass_drinks = [0, hell, hell];
            st.belief = BoardBelief::from_dealt([0, hell, hell]);
            st.step_crn(&data, Action::AcceptBoard.to_index(), clk);
            st.step_crn(&data, Action::EndTrickPhase.to_index(), clk);
            let win_res = st.step_crn(&data, Action::SelectGlass(0).to_index(), clk);
            assert!(win_res.round_cleared);
            assert_eq!(st.phase, Phase::SoulShop);
            assert!(!st.shop_is_lose);
        }

        assert_eq!(clk_a.rematch_seq(), 0);
        assert_eq!(clk_b.rematch_seq(), 0);
        assert_eq!(st_a.rng, st_b.rng);
        assert_eq!(st_a.shop_offers, st_b.shop_offers);

        st_a.step_crn(&data, Action::LeaveSoulShop.to_index(), &mut clk_a);
        st_b.step_crn(&data, Action::LeaveSoulShop.to_index(), &mut clk_b);
        assert_eq!(st_a.round, 3);
        assert_eq!(st_b.round, 3);
        assert_eq!(clk_a.rematch_seq(), 0);
        assert_eq!(clk_b.rematch_seq(), 0);
        assert_eq!(st_a.rng, st_b.rng);
        assert_eq!(st_a.glass_drinks, st_b.glass_drinks);
        assert_eq!(st_a.hand, st_b.hand);

        let mut retry_a = st_a.clone();
        let mut retry_clk_a = clk_a;
        let mut retry_b = st_b.clone();
        let mut retry_clk_b = clk_b;

        retry_b.player_alcohol = retry_b.player_alcohol_max - 1;
        retry_b.fam_alcohol = retry_b.fam_alcohol_max - 1;
        retry_b.glass_drinks = [hell, hell, hell];
        retry_b.belief = BoardBelief::from_dealt([hell, hell, hell]);
        retry_b.step_crn(&data, Action::AcceptBoard.to_index(), &mut retry_clk_b);
        retry_b.step_crn(&data, Action::EndTrickPhase.to_index(), &mut retry_clk_b);
        retry_b.step_crn(&data, Action::SelectGlass(0).to_index(), &mut retry_clk_b);
        assert_eq!(retry_clk_b.rematch_seq(), 1);

        for (st, clk) in [
            (&mut retry_a, &mut retry_clk_a),
            (&mut retry_b, &mut retry_clk_b),
        ] {
            st.lp = st.lp.max(1);
            st.player_alcohol = st.player_alcohol_max - 1;
            st.fam_alcohol = 0;
            st.glass_drinks = [hell, 0, 0];
            st.belief = BoardBelief::from_dealt([hell, 0, 0]);
            st.step_crn(&data, Action::AcceptBoard.to_index(), clk);
            st.step_crn(&data, Action::EndTrickPhase.to_index(), clk);
            let bust_res = st.step_crn(&data, Action::SelectGlass(0).to_index(), clk);
            assert!(bust_res.player_busted);
            assert!(!bust_res.done);
            assert_eq!(clk.rematch_seq(), 0);
            if st.phase == Phase::SoulShop {
                st.step_crn(&data, Action::LeaveSoulShop.to_index(), clk);
            }
        }
        assert_eq!(retry_a.round, 3);
        assert_eq!(retry_b.round, 3);
        assert_eq!(retry_a.total_busts, retry_b.total_busts);
        assert_eq!(retry_clk_a.rematch_seq(), 0);
        assert_eq!(retry_clk_b.rematch_seq(), 0);
        assert_eq!(retry_a.rng, retry_b.rng);
        assert_eq!(retry_a.glass_drinks, retry_b.glass_drinks);
    }

    #[test]
    fn step_crn_reaches_terminal_with_valid_states() {
        let data = GameData::load_embedded().unwrap();
        for seed in [1u64, 7, 42, 99, 123, 456, 789, 2025] {
            let mut st = ChallengeState::new(&data, seed);
            let mut clock = CrnClock::new(seed ^ 0x55aa_55aa_55aa_55aa);
            let mut pick_rng = Rng::new(seed.wrapping_add(1));
            let mut mask = [false; NUM_ACTIONS];

            for step_idx in 0..10_000 {
                if st.is_terminal() {
                    break;
                }
                st.legal_action_mask(&data, &mut mask);
                let legal: Vec<usize> = mask
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &ok)| ok.then_some(i))
                    .collect();
                assert!(
                    !legal.is_empty(),
                    "seed {seed} step {step_idx}: no legal actions in {:?}",
                    st.phase
                );
                let act = legal[pick_rng.gen_range(legal.len())];
                let res = st.step_crn(&data, act, &mut clock);
                st.validate(&data).unwrap();
                if res.done {
                    break;
                }
            }
            assert!(st.is_terminal(), "seed {seed} did not reach terminal");
        }
    }

    #[test]
    fn round_elapsed_turns_is_monotonic_across_draw_rematch() {
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mut st = ChallengeState::new(&data, 13);
        st.turn_in_round = 5;
        st.round_elapsed_turns = 5;
        st.player_alcohol = st.player_alcohol_max - 1;
        st.fam_alcohol = st.fam_alcohol_max - 1;
        st.glass_drinks = [hell, hell, hell];
        st.belief = BoardBelief::from_dealt([hell, hell, hell]);
        st.phase = Phase::SelectGlass;
        st.step(&data, Action::SelectGlass(0).to_index());
        assert_eq!(st.round, 1);
        assert_eq!(st.turn_in_round, 1);
        assert_eq!(st.round_elapsed_turns, 6);
        assert_eq!(st.effective_turn_in_round(), 6);
    }

    #[test]
    fn obs_v12_exposes_both_bust_player_overkill_and_femme_promotion() {
        use crate::obs::{
            GLOBAL_DIM, SLOT_DIM, SLOT_P_BOTH_BUST_OFFSET, SLOT_P_BUST_OFFSET,
            SLOT_P_FAM_KILL_OFFSET, SLOT_P_PLAYER_OVERKILL_OFFSET,
        };
        let data = GameData::load_default().unwrap();
        let hell = data.hellspirytus_idx as u8;
        let mut obs = [0.0f32; OBS_DIM];

        // 1. Guaranteed double-bust: p_both_bust == 1, p_player_bust == 0, p_fam_kill == 0.
        let mut st_both = ChallengeState::new(&data, 1);
        st_both.phase = Phase::SelectGlass;
        st_both.player_alcohol = st_both.player_alcohol_max - 1;
        st_both.fam_alcohol = st_both.fam_alcohol_max - 1;
        st_both.glass_drinks = [hell, hell, hell];
        st_both.glass_opened = [true; 3];
        st_both.belief = BoardBelief::from_dealt([hell, hell, hell]);
        st_both.write_obs(&data, &mut obs);
        let b0 = GLOBAL_DIM;
        assert!((obs[b0 + SLOT_P_BOTH_BUST_OFFSET] - 1.0).abs() < 1e-5);
        assert!(obs[b0 + SLOT_P_BUST_OFFSET].abs() < 1e-5);
        assert!(obs[b0 + SLOT_P_FAM_KILL_OFFSET].abs() < 1e-5);

        // 2. Direct overkill bust: player 15/15 + 10 >= 15 + 10.
        let quila = 1u8;
        let mouth = 0u8;
        let mut st_ok = ChallengeState::new(&data, 2);
        st_ok.phase = Phase::SelectGlass;
        st_ok.player_alcohol = 16;
        st_ok.player_alcohol_max = 15;
        st_ok.fam_alcohol = 0;
        st_ok.fam_alcohol_max = 50;
        st_ok.glass_drinks = [hell, mouth, mouth];
        st_ok.glass_opened = [true; 3];
        st_ok.belief = BoardBelief::from_dealt([hell, mouth, mouth]);
        st_ok.belief.observe_original_slot(0, hell);
        st_ok.belief.observe_original_slot(1, mouth);
        st_ok.write_obs(&data, &mut obs);
        assert!((obs[b0 + SLOT_P_BUST_OFFSET] - 1.0).abs() < 1e-5);
        assert!((obs[b0 + SLOT_P_PLAYER_OVERKILL_OFFSET] - 1.0).abs() < 1e-5);

        // 3. Femme's Blessing -10 penalty promotes a regular bust into overkill bust.
        let mut st_fem = ChallengeState::new(&data, 3);
        st_fem.phase = Phase::SelectGlass;
        st_fem.player_alcohol = 19;
        st_fem.player_alcohol_max = 20;
        st_fem.fam_alcohol = 0;
        st_fem.fam_alcohol_max = 50;
        st_fem.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st_fem.glass_drinks = [mouth, quila, quila];
        st_fem.glass_opened = [true; 3];
        st_fem.belief = BoardBelief::from_dealt([mouth, quila, quila]);
        st_fem.belief.observe_original_slot(0, mouth);
        st_fem.belief.observe_original_slot(1, quila);
        st_fem.write_obs(&data, &mut obs);
        assert!((obs[b0 + SLOT_P_BUST_OFFSET] - 1.0).abs() < 1e-5);
        assert!((obs[b0 + SLOT_P_PLAYER_OVERKILL_OFFSET] - 1.0).abs() < 1e-5);
        assert!((obs[b0 + SLOT_DIM + SLOT_P_PLAYER_OVERKILL_OFFSET] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn obs_v12_double_fist_first_pick_uses_optimal_partner() {
        use crate::obs::{GLOBAL_DIM, SLOT_DIM, SLOT_P_BUST_OFFSET};
        let data = GameData::load_default().unwrap();
        let mouth = 0u8; // +1
        let quila = 1u8; // +5
        let mut st = ChallengeState::new(&data, 42);
        st.phase = Phase::SelectGlass;
        st.double_fist_remaining = 2;
        st.first_player_pick = None;
        st.double_fist_proc_pct = 0;
        st.player_alcohol = 10;
        st.player_alcohol_max = 15; // +1+1=12 safe, +1+5=16 bust
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 50;
        st.glass_drinks = [mouth, mouth, quila];
        st.glass_opened = [true; 3];
        st.belief = BoardBelief::from_dealt([mouth, mouth, quila]);
        st.belief.observe_original_slot(0, mouth);
        st.belief.observe_original_slot(1, mouth);
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        assert!(obs[GLOBAL_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5);
        assert!(obs[GLOBAL_DIM + SLOT_DIM + SLOT_P_BUST_OFFSET].abs() < 1e-5);
        assert!((obs[GLOBAL_DIM + 2 * SLOT_DIM + SLOT_P_BUST_OFFSET] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn obs_v12_shop_and_board_global_features() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 77);
        st.phase = Phase::BoardReroll;
        st.free_changes_left = 2;
        st.round = 1;
        st.skill_ranks[TRICK_DEMONS_BLESSING] = 3;
        let expected_bonus = st.calc_board_accept_bonus(&data) as f32 / 200.0;
        let expected_paid = st.next_paid_board_reroll_cost(&data) as f32 / 300.0;
        assert!(expected_paid > 0.0);
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        assert!((obs[182] - expected_bonus.clamp(0.0, 2.0)).abs() < 1e-5);
        assert!((obs[183] - expected_paid.clamp(0.0, 2.0)).abs() < 1e-5);
        assert!((obs[191] - 1.0).abs() < 1e-5);
        assert!((obs[192] - 1.0).abs() < 1e-5);

        let virtue_idx = data
            .souls
            .iter()
            .position(|s| {
                s.category == SoulCategory::Unique
                    && s.appear_on == SoulAppearOn::Win
                    && s.passive_alcohol_max_bonus > 0
            })
            .expect("virtue soul exists");
        st.insert_owned_soul(virtue_idx);
        st.player_alcohol = 10;
        st.phase = Phase::SoulShop;
        st.shop_is_lose = false;
        st.write_obs(&data, &mut obs);
        // SoulShop zeroes effective_rank[10] (offset 6+32+22+20 = 80) while keeping skill_ranks[10] (90).
        let eff_base = 6 + 32 + 22 + 20;
        let perm_base = 6 + 32 + 22 + 30;
        assert_eq!(obs[eff_base + TRICK_DEMONS_BLESSING], 0.0);
        assert!((obs[perm_base + TRICK_DEMONS_BLESSING] - 1.0).abs() < 1e-5);
        assert!(obs[191] < 1.0);
        assert!(obs[192] < 1.0);
    }

    #[test]
    fn obs_v12_zero_max_overkill_headroom_and_extreme_counters() {
        use crate::obs::OBS_DIM;

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 2027);
        st.phase = Phase::BoardReroll;
        st.player_alcohol = 0;
        st.player_alcohol_max = 0;
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        assert!(
            (obs[189] - (data.overkill_alcohol_margin.max(1) as f32 / 99.0)).abs() < 1e-6,
            "expected exact overkill headroom 10/99 at 0/0, got {}",
            obs[189]
        );

        st.player_level = 1;
        st.total_battle_xp = i32::MAX;
        st.run_alcohol_consumed = 1000;
        st.reroll_count = i32::MAX;
        st.write_obs(&data, &mut obs);
        assert_eq!(obs[183], 2.0);
        assert_eq!(obs[190], -1.0);
        assert!(obs.iter().all(|v| v.is_finite()));
    }

    fn issue2_duel(data: &GameData, drinks: [i32; 3], me: i32) -> ChallengeState {
        let mut st = ChallengeState::new(data, 7);
        let idx = drinks.map(|id| {
            (0..NUM_DRINKS)
                .find(|&i| data.drink(i).id == id)
                .expect("drink id exists") as u8
        });
        st.phase = Phase::SelectGlass;
        st.hand.clear();
        st.player_alcohol = me;
        st.player_alcohol_max = 80;
        st.fam_alcohol = 20;
        st.fam_alcohol_max = 200;
        st.glass_drinks = idx;
        st.glass_opened = [true; 3];
        st.glass_intact = [true; 3];
        st.glass_mult = [1; 3];
        let mut belief = BoardBelief::from_dealt(idx);
        for (slot, &d) in idx.iter().enumerate() {
            belief.observe_original_slot(slot, d);
        }
        st.belief = belief;
        st
    }

    fn push_temp_card(st: &mut ChallengeState, kind: CardKind) {
        st.hand.push(HandCard {
            kind,
            remain_turns: 2,
            sealed: false,
        });
    }

    #[test]
    fn repro_1_retry_table_draw_rematch_and_next_milestone() {
        let data = GameData::load_default().unwrap();

        // First attempt at Round 9 uses Level 4 table; loss retry drops to normal Level 1.
        let mut st = ChallengeState::new(&data, 7);
        st.start_new_round(&data, 9, None);
        assert_eq!(st.effective_fam_table_level(&data), 4, "first attempt");
        st.lp = 1;
        st.max_lp = 1;
        st.handle_player_bust(&data, None);
        assert!(!st.is_level4_milestone(&data), "cleared on non-draw loss");
        if st.phase == Phase::SoulShop {
            st.step(&data, Action::LeaveSoulShop.to_index());
        }
        assert_eq!((st.round, st.lp), (9, 0));
        assert_eq!(st.effective_fam_table_level(&data), 1, "retry after a loss");

        // Draw rematch preserves Level 4 table.
        let mut st_draw = ChallengeState::new(&data, 8);
        st_draw.start_new_round(&data, 9, None);
        assert_eq!(st_draw.effective_fam_table_level(&data), 4);
        st_draw.handle_both_bust(&data, None);
        assert_eq!(st_draw.round, 9);
        assert!(!st_draw.milestone_retry_cleared);
        assert_eq!(st_draw.effective_fam_table_level(&data), 4);

        // Win clears milestone flag for WinShop, then advancing to R10 -> R18 restores Level 4.
        st_draw.fam_alcohol = st_draw.fam_alcohol_max;
        st_draw.handle_fam_bust(&data, None);
        assert!(st_draw.milestone_retry_cleared);
        assert!(!st_draw.is_level4_milestone(&data));
        st_draw.start_new_round(&data, 10, None);
        assert!(!st_draw.milestone_retry_cleared);
        assert_eq!(st_draw.effective_fam_table_level(&data), 1);
        st_draw.start_new_round(&data, 18, None);
        assert_eq!(st_draw.effective_fam_table_level(&data), 4);
    }

    #[test]
    fn repro_2_water_multipliers_hoh_override_and_obs_belief_parity() {
        use crate::obs::{GLOBAL_DIM, OBS_DIM, SLOT_DIM, SLOT_EXP_ALC_OFFSET};

        let data = GameData::load_default().unwrap();

        // 2a: Water (-3) blessed x4, no active rule -> -12 (36 -> 24).
        let mut st_a = issue2_duel(&data, [30, 10, 10], 36);
        st_a.glass_mult[0] = 4;
        st_a.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_a.player_alcohol, 24);

        // 2b: Unblessed Water under Double -> -6 (41 -> 35).
        let mut st_b = issue2_duel(&data, [30, 10, 10], 41);
        st_b.add_active_fam_rule(FAM_DOUBLE);
        st_b.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_b.player_alcohol, 35);

        // 2c: Water blessed x3 under Double -> -18 (31 -> 13).
        let mut st_c = issue2_duel(&data, [30, 10, 10], 31);
        st_c.add_active_fam_rule(FAM_DOUBLE);
        st_c.glass_mult[0] = 3;
        st_c.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_c.player_alcohol, 13);

        // HoH-overridden Water / Hellspirytus under Double/Triple bypass rule mult but keep Blessing.
        let water_idx = data.water_idx as u8;
        let hell_idx = data.hellspirytus_idx as u8;
        let mut st_hoh_w = issue2_duel(&data, [10, 10, 10], 36);
        st_hoh_w.add_active_fam_rule(FAM_DOUBLE);
        st_hoh_w.glass_drinks[0] = water_idx;
        st_hoh_w.belief.set_override(0, water_idx);
        st_hoh_w.glass_mult[0] = 4;
        st_hoh_w.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_hoh_w.player_alcohol, 24); // -3 * 4, not -3 * 2 * 4

        let mut st_hoh_h = issue2_duel(&data, [10, 10, 10], 10);
        st_hoh_h.add_active_fam_rule(FAM_TRIPLE);
        st_hoh_h.glass_drinks[0] = hell_idx;
        st_hoh_h.belief.set_override(0, hell_idx);
        st_hoh_h.glass_mult[0] = 2;
        st_hoh_h.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_hoh_h.player_alcohol, 28); // +9 * 2, not +9 * 3 * 2

        // CalcDrinkDeckBonus includes Double on Water: [Water(-3*2), Hellmouth(1*2), Hellmouth(1*2)] -> (-6+2+2) = -2 -> pair *1.5 = -3 -> clamped 0.
        let mut st_bonus = issue2_duel(&data, [30, 10, 10], 0);
        st_bonus.add_active_fam_rule(FAM_DOUBLE);
        assert_eq!(st_bonus.calc_board_accept_bonus(&data), 0);

        // Belief symmetry guard & obs parity: slot 1 (dealt Water under Double = -6) vs slot 2 (HoH Water = -3) must stay distinct.
        let mut st_asym = issue2_duel(&data, [10, 30, 30], 40);
        st_asym.add_active_fam_rule(FAM_DOUBLE);
        st_asym.belief.set_override(2, water_idx);
        st_asym.glass_drinks = [0, water_idx, water_idx];
        let mut obs = [0.0f32; OBS_DIM];
        st_asym.write_obs(&data, &mut obs);
        let s1_base = GLOBAL_DIM + SLOT_DIM;
        let s2_base = GLOBAL_DIM + 2 * SLOT_DIM;
        assert!((obs[s1_base + SLOT_EXP_ALC_OFFSET] - (-6.0 / 99.0)).abs() < 1e-6);
        assert!((obs[s2_base + SLOT_EXP_ALC_OFFSET] - (-3.0 / 99.0)).abs() < 1e-6);
        assert!((obs[s1_base + 18] - (-6.0 / 99.0)).abs() < 1e-6);
        assert!((obs[s2_base + 18] - (-3.0 / 99.0)).abs() < 1e-6);

        let br = st_asym.belief_select_glass_branches(&data, Action::SelectGlass(0).to_index(), 7);
        assert_eq!(
            br.len(),
            2,
            "HoH Water and dealt Water under Double must not merge"
        );
        let mut fam_deltas: Vec<i32> = br.iter().map(|(_, s)| s.fam_alcohol - 20).collect();
        fam_deltas.sort_unstable();
        assert_eq!(fam_deltas, vec![-6, -3]);
    }

    #[test]
    fn repro_3_per_glass_liver_and_bad_buzz_with_obs_parity() {
        use crate::obs::{GLOBAL_DIM, OBS_DIM};

        let data = GameData::load_default().unwrap();

        // 3a: Liver -3 on +1 glass floors at 0 (41 -> 41).
        let mut st_a = issue2_duel(&data, [10, 20, 20], 41);
        push_temp_card(&mut st_a, CardKind::DemonsLiver(3));
        assert_eq!(st_a.hand_alcohol_offset(), -3);
        st_a.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_a.player_alcohol, 41);

        // 3b: Liver -1 on Water (-3) is ignored (16 -> 13).
        let mut st_b = issue2_duel(&data, [30, 10, 20], 16);
        push_temp_card(&mut st_b, CardKind::DemonsLiver(1));
        st_b.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_b.player_alcohol, 13);

        // Water + Bad Buzz (+1) applies (-3 -> -2).
        let mut st_wb = issue2_duel(&data, [30, 10, 20], 16);
        push_temp_card(&mut st_wb, CardKind::BadBuzz);
        st_wb.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_wb.player_alcohol, 14);

        // Water + Liver(-1) + Bad Buzz(+1) ignores Liver and applies Bad Buzz (-3 -> -2).
        let mut st_wlb = issue2_duel(&data, [30, 10, 20], 16);
        push_temp_card(&mut st_wlb, CardKind::DemonsLiver(1));
        push_temp_card(&mut st_wlb, CardKind::BadBuzz);
        st_wlb.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_wlb.player_alcohol, 14);

        // 3c: Double-Fist applies Bad Buzz (+1) per glass: two +1 glasses -> (+2) + (+2) = +4 (7 -> 11).
        let mut st_c = issue2_duel(&data, [40, 60, 60], 7);
        st_c.belief = BoardBelief::from_dealt(st_c.glass_drinks);
        push_temp_card(&mut st_c, CardKind::BadBuzz);
        assert_eq!(st_c.hand_alcohol_offset(), 1);
        st_c.apply_cheer_outcomes(&data, &[0], &[1, 2], false);
        assert_eq!(st_c.player_alcohol, 11);

        // Double-Fist halve applies AFTER per-glass sum: (+2 + +2) / 2 = +2 (7 -> 9).
        let mut st_c_halve = issue2_duel(&data, [40, 60, 60], 7);
        push_temp_card(&mut st_c_halve, CardKind::BadBuzz);
        st_c_halve.apply_cheer_outcomes(&data, &[0], &[1, 2], true);
        assert_eq!(st_c_halve.player_alcohol, 9);

        // obs.rs slot expectation matches per-glass floor and Water positive-only semantics.
        let mut obs = [0.0f32; OBS_DIM];
        st_a = issue2_duel(&data, [10, 20, 20], 41);
        push_temp_card(&mut st_a, CardKind::DemonsLiver(3));
        st_a.write_obs(&data, &mut obs);
        assert!((obs[GLOBAL_DIM + 18] - 0.0).abs() < 1e-6);

        st_wlb = issue2_duel(&data, [30, 10, 20], 16);
        push_temp_card(&mut st_wlb, CardKind::DemonsLiver(1));
        push_temp_card(&mut st_wlb, CardKind::BadBuzz);
        st_wlb.write_obs(&data, &mut obs);
        assert!((obs[GLOBAL_DIM + 18] - (-2.0 / 99.0)).abs() < 1e-6);
    }

    #[test]
    fn repro_4_shop_purchases_do_not_consume_search_count() {
        let data = GameData::load_default().unwrap();
        let common_idx = data
            .souls
            .iter()
            .position(|s| s.category == SoulCategory::Common)
            .expect("common soul exists");

        let mut st = ChallengeState::new(&data, 7);
        st.coins = 300;
        st.player_alcohol = 0;
        st.fam_alcohol = st.fam_alcohol_max;
        st.handle_fam_bust(&data, None);
        assert_eq!(st.phase, Phase::SoulShop);
        assert_eq!(st.shop_searches_left, 1);

        st.shop_offers = [Some(common_idx), Some(common_idx), Some(common_idx)];
        let start_coins = st.coins;
        let cost = data.souls[common_idx].required_coin;
        st.step(&data, Action::BuySoulOffer(0).to_index());
        assert_eq!(st.phase, Phase::SoulShop, "shop stays open after buy 1");
        assert_eq!(st.shop_searches_left, 1);
        assert_eq!(st.coins, start_coins - cost);

        st.step(&data, Action::BuySoulOffer(1).to_index());
        assert_eq!(st.phase, Phase::SoulShop, "shop stays open after buy 2");
        assert_eq!(st.shop_searches_left, 1);
        assert_eq!(st.coins, start_coins - 2 * cost);

        st.step(&data, Action::BuySoulOffer(2).to_index());
        assert_eq!(
            st.phase,
            Phase::BoardReroll,
            "shop closes automatically when all 3 offers are bought"
        );
        assert_eq!(st.round, 2);
        assert_eq!(st.coins, start_coins - 3 * cost);
    }

    #[test]
    fn last_call_and_pukey_kiss_defer_reset_and_bust_until_transfer() {
        use crate::obs::{GLOBAL_DIM, OBS_DIM, SLOT_P_FAM_KILL_OFFSET};

        let data = GameData::load_default().unwrap();
        // R54 Fam max = 192: Fam 191 + glass(+5) + Kiss(+10) => 206 overkill win (+70 bonus).
        let mut st = issue2_duel(&data, [20, 20, 20], 40);
        st.round = 54;
        st.fam_alcohol_max = 192;
        st.fam_alcohol = 191;
        st.add_active_fam_rule(FAM_LAST_CALL);
        st.pukey_kiss_active = true;
        st.glass_mult[0] = 2; // +10 shifted via Kiss
        st.coins = 0;

        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        assert!((obs[GLOBAL_DIM + SLOT_P_FAM_KILL_OFFSET] - 1.0).abs() < 1e-6);

        let br = st.belief_select_glass_branches(&data, Action::SelectGlass(0).to_index(), 7);
        assert_eq!(br.len(), 1);
        assert_eq!(br[0].1.phase, Phase::SoulShop);
        assert_eq!(br[0].1.fam_alcohol, 206);
        assert_eq!(br[0].1.coins, (40 + 206) * 2 + 14 * 5);

        st.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st.phase, Phase::SoulShop);
        assert_eq!(st.fam_alcohol, 206);

        // Fam 19/20 + glass(+5) + Kiss(+9) => 33 overkill win.
        let mut st2 = issue2_duel(&data, [40, 20, 20], 20);
        st2.fam_alcohol_max = 20;
        st2.fam_alcohol = 19;
        st2.add_active_fam_rule(FAM_LAST_CALL);
        st2.pukey_kiss_active = true;
        st2.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st2.phase, Phase::SoulShop);
        assert_eq!(st2.fam_alcohol, 33);

        // Fam 191/192 + glass(+5) + Kiss(0 from Water) => final Last Call resets once to 186.
        let mut st3 = issue2_duel(&data, [30, 20, 20], 20);
        st3.fam_alcohol_max = 192;
        st3.fam_alcohol = 191;
        st3.add_active_fam_rule(FAM_LAST_CALL);
        st3.pukey_kiss_active = true;
        st3.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st3.phase, Phase::BoardReroll);
        assert_eq!(st3.fam_alcohol, 186);
    }

    #[test]
    fn combo_change_forces_combo_pool_in_step_and_belief() {
        let data = GameData::load_default().unwrap();

        // Round 27 starts as an L4 milestone before loss retry; Round 28 uses L2 directly.
        let mut st_r27 = ChallengeState::new(&data, 1);
        st_r27.round = 27;
        assert_eq!(st_r27.effective_fam_table_level(&data), 4);

        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        assert_eq!(st.effective_fam_table_level(&data), 2);
        st.fam_alcohol = 1; // tiny p_combo normally
        st.coins = 999;
        st.phase = Phase::FamRuleSuggest;
        st.set_pending_fam_rules(&[FAM_SUDDEN_DEATH, FAM_DOUBLE]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&data, 42);
        assert!(!br.is_empty());
        assert!(br.iter().all(|(_, _, s)| s.pending_fam_rules_len == 2));

        for seed in 1..30u64 {
            let mut s = st.clone();
            s.rng = Rng::new(seed);
            s.step(&data, Action::ChangeFamRule.to_index());
            assert_eq!(s.pending_fam_rules_len, 2, "seed={seed}");
        }

        // Force `sample_fam_pair` to fail 32 random draws on a skewed L2 table: with a fixed
        // combo available, `force_combo` must remove `random_pair` and pick the fixed combo.
        let keep_combo = data.fam_tables[1]
            .combos
            .iter()
            .find(|c| !c.random_pair)
            .expect("L2 fixed combo");
        let keep_a = keep_combo.skill_a.unwrap();
        let keep_b = keep_combo.skill_b.unwrap();
        let mut skewed = data.clone();
        skewed.fam_tables[1].skills = vec![
            crate::data::FamTableEntry {
                skill_idx: keep_a,
                weight: 1.0e6,
                scaling: crate::data::WeightScaling::None,
                change_cost: 100,
            },
            crate::data::FamTableEntry {
                skill_idx: keep_b,
                weight: 1.0e-4,
                scaling: crate::data::WeightScaling::None,
                change_cost: 100,
            },
        ];
        skewed.fam_tables[1].combos = vec![
            crate::data::FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 1000.0,
                scaling: crate::data::WeightScaling::None,
                change_cost: 0,
            },
            crate::data::FamComboEntry {
                skill_a: Some(keep_a),
                skill_b: Some(keep_b),
                random_pair: false,
                weight: 1.0,
                scaling: crate::data::WeightScaling::None,
                change_cost: 210,
            },
        ];
        let mut s_ex = st.clone();
        s_ex.fam_alcohol = s_ex.fam_alcohol_max;
        s_ex.set_pending_fam_rules(&[keep_a, keep_b]);
        s_ex.rng = Rng::new(99);
        s_ex.step(&skewed, Action::ChangeFamRule.to_index());
        assert_eq!(s_ex.pending_fam_rules_len, 2);
        assert!(s_ex.pending_fam_rules[..2].contains(&(keep_a as u8)));
        assert!(s_ex.pending_fam_rules[..2].contains(&(keep_b as u8)));

        // When only the failing `random_pair` exists, forced combo falls back to a single rule.
        skewed.fam_tables[1].combos.truncate(1);
        let mut s_single = st.clone();
        s_single.fam_alcohol = s_single.fam_alcohol_max;
        s_single.set_pending_fam_rules(&[keep_a, keep_b]);
        s_single.rng = Rng::new(100);
        s_single.step(&skewed, Action::ChangeFamRule.to_index());
        assert_eq!(s_single.pending_fam_rules_len, 1);
    }

    #[test]
    fn resetting_shot_under_limit_without_lock_seals_bonus_check() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 23);
        st.phase = Phase::TrickPhase;
        st.add_active_fam_rule(FAM_LIMIT);
        st.locked_trick_type = None;
        st.player_alcohol = 50;
        st.player_alcohol_max = 80;
        st.skill_ranks[TRICK_RESETTING_SHOT] = 3; // 100% bonus Check
        st.hand = HandBuf::from_slice(&[active(TRICK_RESETTING_SHOT)]);

        st.apply_action(&data, Action::UseResettingShot, None);
        assert_eq!(st.locked_trick_type, Some(TRICK_RESETTING_SHOT as u8));
        assert_eq!(st.hand.len(), 1);
        assert_eq!(st.hand[0].kind, CardKind::Active(TRICK_CHECK as u8));
        assert!(st.hand[0].sealed);
    }

    #[test]
    fn blessed_soul_ignores_offset_mode_pukey_kiss_but_applies_to_fixed_tricks() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 7);
        st.phase = Phase::TrickPhase;
        st.player_alcohol_max = 20;
        st.player_alcohol = 16;
        st.round_req_alcohol_offset = -3;
        st.skill_ranks[TRICK_PUKEY_KISS] = 3;
        st.skill_ranks[TRICK_CHECK] = 1;
        st.hand = HandBuf::from_slice(&[active(TRICK_PUKEY_KISS), active(TRICK_CHECK)]);

        // Offset mode: max 20 + rank_val [-4,-3,-2,-1] = [16,17,18,19] (Blessed -3 ignored).
        assert_eq!(st.effective_threshold(&data, TRICK_PUKEY_KISS, 0), 16);
        assert_eq!(st.effective_threshold(&data, TRICK_PUKEY_KISS, 1), 17);
        assert_eq!(st.effective_rank(&data, TRICK_PUKEY_KISS), 0);

        st.player_alcohol = 15;
        assert!(!st.has_usable_active_trick(&data, TRICK_PUKEY_KISS));

        // Fixed mode still applies Blessed -3: Check rank 1 threshold 13 - 3 = 10.
        assert_eq!(st.effective_threshold(&data, TRICK_CHECK, 1), 10);
        assert_eq!(st.effective_rank(&data, TRICK_CHECK), 1);
    }

    #[test]
    fn double_fist_second_draw_uses_pre_draw_hand_counts() {
        let data = GameData::load_default().unwrap();
        let mut second_double_fist = 0usize;
        let trials = 4000usize;
        for seed in 0..trials {
            let mut st = ChallengeState::new(&data, 5000 + seed as u64);
            st.phase = Phase::SelectGlass;
            st.hand.clear();
            st.glass_drinks = [0, 0, 0];
            st.apply_cheer_outcomes(&data, &[0], &[1, 2], false);
            let df_cnt = st
                .hand
                .iter()
                .filter(|c| c.kind == CardKind::Active(TRICK_DOUBLE_FIST as u8))
                .count();
            if df_cnt == 2 {
                second_double_fist += 1;
            }
        }
        // Pre-draw decay => P(DF, DF) = 0.2 * 0.2 = 0.04 (~160/4000), vs buggy 0.2 * 14/94 ≈ 0.0298 (~119/4000).
        let rate = second_double_fist as f64 / trials as f64;
        assert!(rate > 0.033 && rate < 0.050, "unexpected P(DF,DF)={rate}");
    }

    #[test]
    fn sole_resetting_shot_is_usable_and_sudden_death_filters_special_pool() {
        use crate::obs::OBS_DIM;

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 9);
        st.phase = Phase::TrickPhase;
        st.player_alcohol = 40;
        st.skill_ranks[TRICK_RESETTING_SHOT] = 3;
        st.hand = HandBuf::from_slice(&[active(TRICK_RESETTING_SHOT)]);
        assert!(st.has_usable_active_trick(&data, TRICK_RESETTING_SHOT));
        let mut mask = [false; NUM_ACTIONS];
        st.legal_action_mask(&data, &mut mask);
        assert!(mask[Action::UseResettingShot.to_index()]);
        let mut obs = [0.0f32; OBS_DIM];
        st.write_obs(&data, &mut obs);
        // usable flags start at phase(6)+scalars(32)+meta(22)+active_counts(10) = 70.
        assert_eq!(obs[6 + 32 + 22 + 10 + TRICK_RESETTING_SHOT], 1.0);

        st.step(&data, Action::UseResettingShot.to_index());
        assert_eq!(st.hand.len(), 1);
        assert_eq!(st.hand[0].kind, CardKind::Active(TRICK_CHECK as u8));

        // Unlock all special drinks and enable Sudden Death: ABV-1 specials (HoH/Bell/Kiss) excluded.
        let mut st_sd = ChallengeState::new(&data, 10);
        for d_idx in 0..NUM_DRINKS {
            st_sd.set_drink_unlocked(d_idx);
        }
        st_sd.add_active_fam_rule(FAM_SUDDEN_DEATH);
        for _ in 0..500 {
            let sk = st_sd.draw_random_active_from_pool(&data);
            assert!(
                !matches!(
                    sk,
                    TRICK_HEAVEN_OR_HELL | TRICK_BELL_OF_CONFUSION | TRICK_PUKEY_KISS
                ),
                "Sudden Death drew excluded ABV-1 special trick {sk}"
            );
        }
    }

    #[test]
    fn hangover_astaquila_bust_both_blessing_cap_and_no_turn_limit_in_sim() {
        let data = GameData::load_default().unwrap();

        // P2-2: Hangover excludes existing BadBuzz(201).
        let mut st_h = ChallengeState::new(&data, 11);
        st_h.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::BadBuzz,
                remain_turns: 1,
                sealed: false,
            },
            active(TRICK_CHECK),
        ]);
        st_h.set_pending_fam_rules(&[FAM_HANGOVER]);
        st_h.activate_pending_fam_rules(&data);
        assert_eq!(st_h.hand[0].kind, CardKind::BadBuzz);
        assert_eq!(st_h.hand[0].remain_turns, 1);
        assert_eq!(st_h.hand[1].kind, CardKind::BadBuzz);
        assert_eq!(st_h.hand[1].remain_turns, 2);

        // Belief Hangover skips BadBuzz(201) and assigns 100% weight to remaining eligible card.
        let mut st_hb = ChallengeState::new(&data, 12);
        st_hb.phase = Phase::FamRuleSuggest;
        st_hb.hand = HandBuf::from_slice(&[
            HandCard {
                kind: CardKind::BadBuzz,
                remain_turns: 1,
                sealed: false,
            },
            active(TRICK_CHECK),
        ]);
        st_hb.set_pending_fam_rules(&[FAM_HANGOVER]);
        let hb_br = st_hb.belief_fam_accept_branches(&data, 5, 7);
        assert!(
            hb_br
                .iter()
                .all(|(_, s)| s.hand[0].remain_turns == 1 && s.hand[1].kind == CardKind::BadBuzz)
        );

        // P2-4: Astaquila locks fam_alcohol at Cheer start (11 stays 11 even after Fam drinks +1).
        let asta_idx = (0..NUM_DRINKS)
            .find(|&i| data.drink(i).alcohol_follows_bartender)
            .expect("Astaquila") as u8;
        let mut st_a = issue2_duel(&data, [10, 120, 10], 0);
        st_a.fam_alcohol = 11;
        st_a.glass_drinks = [0, asta_idx, 0];
        st_a.apply_cheer_outcomes(&data, &[0], &[1], false);
        assert_eq!(st_a.fam_alcohol, 12);
        assert_eq!(st_a.player_alcohol, 11);

        // P2-5: BustBoth ticks 1-turn passive lifetimes before draw rematch.
        let mut st_bb = issue2_duel(&data, [20, 20, 20], 11);
        st_bb.player_alcohol_max = 15;
        st_bb.fam_alcohol = 15;
        st_bb.fam_alcohol_max = 20;
        st_bb.hand = HandBuf::from_slice(&[HandCard {
            kind: CardKind::DemonsLiver(1),
            remain_turns: 1,
            sealed: false,
        }]);
        st_bb.apply_cheer_outcomes(&data, &[1], &[0], false);
        assert_eq!(st_bb.phase, Phase::BoardReroll);
        assert!(st_bb.hand.is_empty());

        // P2-7: Demon's Blessing multiplier is not capped at 125.
        let mut st_bl = ChallengeState::new(&data, 13);
        st_bl.phase = Phase::TrickPhase;
        st_bl.player_alcohol = 50;
        st_bl.player_alcohol_max = 80;
        st_bl.skill_ranks[TRICK_DEMONS_BLESSING] = 2; // x4
        st_bl.glass_mult[0] = 64;
        st_bl.hand = HandBuf::from_slice(&[active(TRICK_DEMONS_BLESSING)]);
        st_bl.apply_action(&data, Action::UseDemonsBlessing(0), None);
        assert_eq!(st_bl.glass_mult[0], 256);

        // P2-6: Pure pukey-sim does NOT force defeat at turn 80.
        let mut st_80 = ChallengeState::new(&data, 14);
        st_80.phase = Phase::DiscardExcess;
        st_80.turn_in_round = 80;
        st_80.hand_limit = 2;
        st_80.hand = HandBuf::from_slice(&[active(TRICK_CHECK); 3]);
        st_80.apply_action(
            &data,
            Action::DiscardCardType(CardKind::Active(TRICK_CHECK as u8)),
            None,
        );
        assert_eq!(st_80.phase, Phase::BoardReroll);
        assert_eq!(st_80.turn_in_round, 81);
        assert_eq!(st_80.total_busts, 0);
    }

    #[test]
    fn belief_fam_accept_preserves_hand_order_for_hangover_and_rng_hand() {
        let data = GameData::load_default().unwrap();
        let make_card = |kind, remain_turns| HandCard {
            kind,
            remain_turns,
            sealed: false,
        };

        // [Check, Check, CoolOff] has 3 distinct ordered post-Hangover hands.
        let mut st_h = ChallengeState::new(&data, 201);
        st_h.phase = Phase::FamRuleSuggest;
        st_h.set_pending_fam_rules(&[FAM_HANGOVER]);
        st_h.hand = HandBuf::from_slice(&[
            make_card(CardKind::Active(TRICK_CHECK as u8), -1),
            make_card(CardKind::Active(TRICK_CHECK as u8), -1),
            make_card(CardKind::Active(TRICK_COOL_OFF as u8), -1),
        ]);
        let br_h = st_h.belief_fam_accept_branches(&data, 1234, 0x3333);
        let pat_n = data.deck_patterns.len();
        assert_eq!(br_h.len(), 3 * pat_n);
        let sum_h: f64 = br_h.iter().map(|(w, _)| *w).sum();
        assert!(sum_h.is_finite() && sum_h > 0.0, "sum_h={sum_h}");
        assert!(br_h.iter().all(|(w, _)| w.is_finite() && *w > 0.0));
        let mut positions: Vec<usize> = br_h
            .iter()
            .map(|(_, s)| {
                s.hand
                    .iter()
                    .position(|c| c.kind == CardKind::BadBuzz)
                    .unwrap()
            })
            .collect();
        positions.sort_unstable();
        positions.dedup();
        assert_eq!(positions, vec![0, 1, 2]);

        // [BadBuzz, Liver1] vs [Liver1, BadBuzz] remain distinct under Hangover (only Liver1 eligible,
        // resulting hands keep opposite order).
        let mut st_a = ChallengeState::new(&data, 202);
        st_a.phase = Phase::FamRuleSuggest;
        st_a.set_pending_fam_rules(&[FAM_HANGOVER]);
        st_a.hand = HandBuf::from_slice(&[
            make_card(CardKind::BadBuzz, 1),
            make_card(CardKind::DemonsLiver(1), 2),
        ]);
        let mut st_b = st_a.clone();
        st_b.hand = HandBuf::from_slice(&[
            make_card(CardKind::DemonsLiver(1), 2),
            make_card(CardKind::BadBuzz, 1),
        ]);
        let ba = st_a.belief_fam_accept_branches(&data, 11, 22);
        let bb = st_b.belief_fam_accept_branches(&data, 11, 22);
        assert_eq!(ba[0].1.hand[0].remain_turns, 1);
        assert_eq!(ba[0].1.hand[1].remain_turns, 2);
        assert_eq!(bb[0].1.hand[0].remain_turns, 2);
        assert_eq!(bb[0].1.hand[1].remain_turns, 1);

        // FAM_LIMIT keeps exact order across the K = 3 samples.
        let mut st_lim = ChallengeState::new(&data, 203);
        st_lim.phase = Phase::FamRuleSuggest;
        st_lim.set_pending_fam_rules(&[FAM_LIMIT]);
        st_lim.hand = HandBuf::from_slice(&[
            make_card(CardKind::Active(TRICK_DOPING as u8), -1),
            make_card(CardKind::Active(TRICK_COOL_OFF as u8), -1),
        ]);
        let br_lim = st_lim.belief_fam_accept_branches(&data, 777, 0x3333);
        let sum_lim: f64 = br_lim.iter().map(|(w, _)| *w).sum();
        assert!(sum_lim.is_finite() && sum_lim > 0.0, "sum_lim={sum_lim}");
        assert!(br_lim.iter().all(|(w, _)| w.is_finite() && *w > 0.0));
        for (_, s) in &br_lim {
            assert_eq!(s.hand[0].kind, CardKind::Active(TRICK_DOPING as u8));
            assert_eq!(s.hand[1].kind, CardKind::Active(TRICK_COOL_OFF as u8));
        }
    }

    #[test]
    fn belief_fam_change_preserves_all_eligible_singles_without_truncation() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 301);
        st.round = 55;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 0; // combo_chance == 0
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(55);
        st.unlocked_drinks = 2035;
        assert_eq!(st.effective_fam_table_level(&data), 3);

        let table = &data.fam_tables[2];
        let expected_singles = st.collect_eligible_fam_singles(&data, 0, st.fam_alcohol_max, table);
        assert!(
            expected_singles.len() > 6,
            "need >6 singles to verify no truncation"
        );
        let branches = st.belief_fam_change_branches(&data, 42);
        assert_eq!(branches.len(), expected_singles.len());
        let total: f64 = branches.iter().map(|(w, _, _)| *w).sum();
        assert!(total.is_finite() && total > 0.0, "total={total}");
        assert!(branches.iter().all(|(w, _, _)| w.is_finite() && *w > 0.0));
    }

    #[test]
    fn breakthrough_empty_lose_shop_overkill_splits_trip_death_analytically() {
        let mut data = GameData::load_default().unwrap();
        data.trip_death_chance = 0.5;
        data.overkill_alcohol_margin = 5;
        let d10 = data.find_drink_index_by_id(10).unwrap() as u8;

        let mut st = ChallengeState::new(&data, 401);
        st.round = 10;
        st.phase = Phase::TrickPhase;
        st.lp = 1;
        st.max_lp = 1;
        st.player_alcohol = st.player_alcohol_max - 1;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = 200;
        st.glass_drinks = [d10, d10, d10];
        st.glass_intact = [true, true, true];
        st.glass_opened = [true, true, true];
        st.glass_mult = [1, 1, 1];
        st.belief = BoardBelief::from_dealt([d10, d10, d10]);
        st.add_active_fam_rule(FAM_FEMMES_BLESSING);
        st.hand = HandBuf::from_slice(&[active(TRICK_BREAKTHROUGH)]);
        // Exhaust all Lose-category souls so Lose-Shop is empty on overkill bust.
        st.owned_unique_souls = 0;
        for (i, s) in data.souls.iter().enumerate() {
            if s.appear_on == SoulAppearOn::Lose && i < 64 {
                st.insert_owned_soul(i);
            }
        }
        assert!(st.validate_structural().is_ok());

        let branches =
            st.belief_trick_branches(&data, Action::UseBreakthrough(0).to_index(), 99, 4);
        let sum: f64 = branches.iter().map(|(w, _)| *w).sum();
        assert!(sum.is_finite() && sum > 0.0, "sum={sum}");
        let p_dead: f64 = branches
            .iter()
            .filter(|(_, s)| matches!(s.phase, Phase::Terminal { cleared: false }))
            .map(|(w, _)| *w / sum)
            .sum();
        let p_surv: f64 = branches
            .iter()
            .filter(|(_, s)| s.phase == Phase::BoardReroll && !s.trip_death_pending)
            .map(|(w, _)| *w / sum)
            .sum();
        assert!(
            (p_dead - 0.5).abs() < 1e-12 && (p_surv - 0.5).abs() < 1e-12,
            "expected 0.5/0.5 TripDeath split, got dead={p_dead} surv={p_surv} len={}",
            branches.len()
        );
    }

    #[test]
    fn belief_fam_change_analytically_enumerates_random_pairs_and_is_seed_invariant() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[7, 0]); // 1-based IDs [8, 1]
        st.pending_fam_base_cost = 140;

        let b1 = st.belief_fam_change_branches(&data, 42);
        let b2 = st.belief_fam_change_branches(&data, 99999);
        assert_eq!(b1.len(), b2.len());
        let sum: f64 = b1.iter().map(|(w, _, _)| *w).sum();
        assert!(sum.is_finite() && sum > 0.0, "sum={sum}");
        for ((w1, lo1, s1), (w2, lo2, s2)) in b1.iter().zip(b2.iter()) {
            assert_eq!(w1.to_bits(), w2.to_bits(), "seed changed proposal weight");
            assert_eq!(
                lo1.to_bits(),
                lo2.to_bits(),
                "seed changed proposal weight_lo"
            );
            assert_eq!(s1.pending_fam_rules_slice(), s2.pending_fam_rules_slice());
            assert_eq!(s1.pending_fam_base_cost, s2.pending_fam_base_cost);
        }

        // Compute exact expected probability for random pairs [0, 2] (IDs [1, 3]) and [0, 8] (IDs [1, 9]).
        let table = &data.fam_tables[st.effective_fam_table_level(&data) - 1];
        let singles =
            st.collect_eligible_fam_singles(&data, st.fam_alcohol, st.fam_alcohol_max, table);
        let sum_s: f64 = singles.iter().map(|s| s.2).sum();
        let mut q_compat = 0.0f64;
        for &(a, _, wa) in &singles {
            for &(b, _, wb) in &singles {
                if fam_rules_compatible(a, b) {
                    q_compat += (wa / sum_s) * (wb / sum_s);
                }
            }
        }
        let p_fail = (1.0 - q_compat).clamp(0.0, 1.0).powi(32);
        let w_of = |idx: usize| -> f64 { singles.iter().find(|s| s.0 == idx).unwrap().2 / sum_s };
        let combo_pool = st.collect_eligible_fam_combos(
            &data,
            st.fam_alcohol,
            st.fam_alcohol_max,
            table,
            &singles,
        );
        let w_rand: f64 = combo_pool
            .iter()
            .filter(|&&(ci, _)| table.combos[ci].random_pair)
            .map(|&(_, w)| w)
            .sum();
        let w_tot: f64 = combo_pool.iter().map(|&(_, w)| w).sum();
        let exp_p_1_3 = (w_rand / w_tot) * (1.0 - p_fail) * (w_of(0) * w_of(2) / q_compat);
        let exp_p_1_9 = (w_rand / w_tot) * (1.0 - p_fail) * (w_of(0) * w_of(8) / q_compat);

        let prob_of = |rules: &[u8]| -> Option<f64> {
            b1.iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == rules)
                .map(|(w, _, _)| *w / sum)
        };
        let p_1_3 = prob_of(&[0, 2]).expect("proposal [1, 3] missing");
        let p_1_9 = prob_of(&[0, 8]).expect("proposal [1, 9] missing");
        assert!(
            (p_1_3 - exp_p_1_3).abs() < 1e-5,
            "p_1_3={p_1_3} expected={exp_p_1_3}"
        );
        assert!(
            (p_1_9 - exp_p_1_9).abs() < 1e-5,
            "p_1_9={p_1_9} expected={exp_p_1_9}"
        );
        let c_1_3 = b1
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [0, 2])
            .unwrap()
            .2
            .pending_fam_base_cost;
        assert_eq!(c_1_3, 105);
    }

    #[test]
    fn validate_rejects_double_fist_two_picks_with_single_intact_glass() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.phase = Phase::SelectGlass;
        st.glass_intact = [true, false, false];
        st.double_fist_remaining = 2;
        st.first_player_pick = None;
        assert!(
            st.validate(&data).is_err(),
            "double_fist_remaining == 2 with only 1 intact glass must fail validate()"
        );
    }

    #[test]
    fn double_fist_requires_two_intact_glasses_in_usability_mask_and_obs() {
        const ACTIVE_USABLE_IDX: usize = 6 + 32 + 22 + 10 + TRICK_DOUBLE_FIST;
        let base_data = GameData::load_default().unwrap();
        let df_act = Action::UseDoubleFist.to_index();
        let mut mask = [false; NUM_ACTIONS];
        let mut obs = [0.0f32; OBS_DIM];

        for req_unopened in [false, true] {
            let mut data = base_data.clone();
            data.active_tricks[TRICK_DOUBLE_FIST].requires_unopened_glass = req_unopened;
            let mut st = ChallengeState::new(&data, 1);
            st.phase = Phase::TrickPhase;
            st.player_alcohol = 2;
            st.hand = HandBuf::from_slice(&[HandCard {
                kind: CardKind::Active(TRICK_DOUBLE_FIST as u8),
                remain_turns: -1,
                sealed: false,
            }]);

            for (intact, opened, expected) in [
                ([true, false, false], [false; 3], false),
                ([true, true, false], [true, true, false], !req_unopened),
                ([true, true, false], [true, false, false], true),
            ] {
                st.glass_intact = intact;
                st.glass_opened = opened;
                st.legal_action_mask(&data, &mut mask);
                st.write_obs(&data, &mut obs);
                assert_eq!(
                    st.has_usable_active_trick(&data, TRICK_DOUBLE_FIST),
                    expected,
                    "req_unopened={req_unopened} intact={intact:?} opened={opened:?}"
                );
                assert_eq!(
                    mask[df_act], expected,
                    "mask mismatch req_unopened={req_unopened} intact={intact:?} opened={opened:?}"
                );
                assert_eq!(
                    obs[ACTIVE_USABLE_IDX],
                    if expected { 1.0 } else { 0.0 },
                    "obs[{ACTIVE_USABLE_IDX}] mismatch req_unopened={req_unopened} intact={intact:?} opened={opened:?}"
                );
            }
        }
    }

    #[test]
    fn force_combo_with_many_in_memory_random_pairs_is_o1_and_normalized() {
        use crate::data::FamComboEntry;
        let base_data = GameData::load_default().unwrap();
        let mut data_rand_only = base_data.clone();
        let fixed_entry = data_rand_only.fam_tables[1]
            .combos
            .iter()
            .find(|c| !c.random_pair)
            .cloned()
            .unwrap();
        data_rand_only.fam_tables[1].combos = (0..12)
            .map(|_| FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 1.0,
                scaling: crate::data::WeightScaling::None,
                change_cost: 0,
            })
            .collect();

        let mut st = ChallengeState::new(&data_rand_only, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = data_rand_only.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[7, 0]);
        st.pending_fam_base_cost = 140;
        let b_rand = st.belief_fam_change_branches(&data_rand_only, 42);
        let sum_rand: f64 = b_rand.iter().map(|(w, _, _)| *w).sum();
        assert!(
            sum_rand.is_finite() && sum_rand > 0.0,
            "rand-only force_combo mass={sum_rand}"
        );
        assert!(b_rand.iter().all(|(w, _, _)| w.is_finite() && *w > 0.0));

        let mut data_mixed = data_rand_only;
        data_mixed.fam_tables[1].combos.push(fixed_entry);
        let b_mixed = st.belief_fam_change_branches(&data_mixed, 42);
        let sum_mixed: f64 = b_mixed.iter().map(|(w, _, _)| *w).sum();
        assert!(
            sum_mixed.is_finite() && sum_mixed > 0.0,
            "mixed force_combo mass={sum_mixed}"
        );
        assert!(b_mixed.iter().all(|(w, _, _)| w.is_finite() && *w > 0.0));
    }

    #[test]
    fn belief_fam_change_preserves_f64_precision_and_extreme_ratios() {
        use crate::data::{FamTableEntry, WeightScaling};

        // 1. Default Round 28 Level 2 table: eligible IDs [1, 3, 8, 19, 9] preserve raw weights
        // [1.0, 0.5, 1.5, 1.5, 1.5] (sum 6.0) -> (w(1) + w(3)) / total == 0.25 == w(8) / total.
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 0;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0]);
        st.pending_fam_base_cost = 100;
        st.validate(&data).unwrap();

        let br = st.belief_fam_change_branches(&data, 42);
        let total: f64 = br.iter().map(|(w, _, _)| *w).sum();
        assert_eq!(total, 6.0);
        let w_of = |skill_idx: usize| -> f64 {
            br.iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == [skill_idx as u8])
                .map(|(w, _, _)| *w)
                .unwrap()
        };
        assert_eq!(w_of(0), 1.0);
        assert_eq!(w_of(2), 0.5);
        assert_eq!(w_of(7), 1.5);
        assert_eq!((w_of(0) + w_of(2)) / total, 0.25);
        assert_eq!(w_of(7) / total, 0.25);

        // 2. Extreme weight ratio [1e-20, 1e30] stays finite and preserves both branches in f64.
        let mut extreme = data.clone();
        extreme.fam_tables[1].combos.clear();
        extreme.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: 1.0e-20,
                scaling: WeightScaling::None,
                change_cost: 50,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0e30,
                scaling: WeightScaling::None,
                change_cost: 50,
            },
        ];
        extreme.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        let br_ex = st.belief_fam_change_branches(&extreme, 42);
        assert_eq!(br_ex.len(), 2);
        let total_ex: f64 = br_ex.iter().map(|(w, _, _)| *w).sum();
        assert!(total_ex.is_finite() && total_ex > 0.0);
        let w_small = br_ex
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [0])
            .unwrap()
            .0;
        let w_large = br_ex
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [7])
            .unwrap()
            .0;
        let p_small = w_small / total_ex;
        let p_large = w_large / total_ex;
        assert!(p_small.is_finite() && p_small > 0.0 && p_small < 1.0e-49);
        assert!(p_large.is_finite() && (p_large - 1.0).abs() < 1.0e-15);
    }

    #[test]
    fn force_combo_extreme_fixed_weights_preserve_redraw_ratio_and_match_analytical() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut table_data = GameData::load_default().unwrap();
        table_data.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        table_data.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        table_data.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: 1023.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        table_data.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(7),
                skill_b: Some(8),
                random_pair: false,
                weight: 2.0f32.powi(-70),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: 7.0 * 2.0f32.powi(-70),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 2.0f32.powi(100),
                scaling: WeightScaling::None,
                change_cost: 0,
            },
        ];

        let mut st = ChallengeState::new(&table_data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = table_data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[7, 0]);
        st.pending_fam_base_cost = 140;

        // Fixed seed 12 fails all 32 random draws and must redraw [0, 18] (weight 7) rather than
        // falling back to uniform [7, 8] (weight 1).
        let mut s12 = st.clone();
        s12.rng = Rng::new(12);
        s12.step(&table_data, Action::ChangeFamRule.to_index());
        assert_eq!(s12.pending_fam_rules_slice(), &[0, 18]);

        let br = st.belief_fam_change_branches(&table_data, 42);
        let total: f64 = br.iter().map(|(w, _, _)| *w).sum();
        assert!(total.is_finite() && total > 0.0);
        let p_of = |rules: &[u8]| -> f64 {
            br.iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == rules)
                .map(|(w, _, _)| *w / total)
                .unwrap()
        };
        let p_first = p_of(&[7, 8]);
        let p_second = p_of(&[0, 18]);
        assert!((p_first - 0.11742664).abs() < 1e-6, "p_first={p_first}");
        assert!((p_second - 0.82198646).abs() < 1e-6, "p_second={p_second}");
        assert!((p_second - 7.0 * p_first).abs() < 1e-12);

        let mut fixed0 = 0usize;
        let mut fixed1 = 0usize;
        for seed in 1..=1000u64 {
            let mut s = st.clone();
            s.rng = Rng::new(seed);
            s.step(&table_data, Action::ChangeFamRule.to_index());
            match s.pending_fam_rules_slice() {
                [7, 8] => fixed0 += 1,
                [0, 18] => fixed1 += 1,
                _ => {}
            }
        }
        assert!(
            fixed0 > 0 && fixed1 > 4 * fixed0,
            "expected ~1:7 redraw ratio, got fixed0={fixed0} fixed1={fixed1}"
        );
    }

    #[test]
    fn belief_fam_change_rare_compatible_pair_keeps_positive_success_mass() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut table_data = GameData::load_default().unwrap();
        table_data.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        table_data.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        table_data.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: 2.0f32.powi(-60),
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        table_data.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];

        let mut st = ChallengeState::new(&table_data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = table_data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[7, 0]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&table_data, 42);
        assert_eq!(br.len(), 4);
        let total: f64 = br.iter().map(|(w, _, _)| *w).sum();
        assert!(total.is_finite() && total > 0.0);
        let exp_pair = 2.7755575615628914e-17f64;
        for pair in [&[0u8, 7u8][..], &[7u8, 0u8][..]] {
            let w = br
                .iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == pair)
                .expect("missing rare compatible pair branch")
                .0;
            let p = w / total;
            assert!(
                p > 0.0 && (p - exp_pair).abs() < 1e-26,
                "pair={pair:?} p={p} exp={exp_pair}"
            );
        }

        // Real step with seed 0xffff_ffff_ffff_fffe produces ordered pair [0, 7] at cost 140.
        let mut s_real = st.clone();
        s_real.rng = Rng::new(0xffff_ffff_ffff_fffe);
        s_real.step(&table_data, Action::ChangeFamRule.to_index());
        assert_eq!(s_real.pending_fam_rules_slice(), &[0, 7]);
        assert_eq!(s_real.pending_fam_base_cost, 140);

        // Incompatible pair (q == 0): zero pair branches, 100% mass on singles.
        let mut incompat_data = table_data;
        incompat_data.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: FAM_DOUBLE,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: FAM_TRIPLE,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        let br_inc = st.belief_fam_change_branches(&incompat_data, 42);
        assert_eq!(br_inc.len(), 2);
        assert!(br_inc.iter().all(|(_, _, s)| s.pending_fam_rules_len == 1));
    }

    #[test]
    fn sample_single_drink_large_finite_boost_preserves_heaviest_special() {
        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.set_drink_unlocked(4);
        st.set_drink_unlocked(5);
        st.round_drink_boosts[5] = 2.0f32.powi(123);
        st.validate(&data).unwrap();
        st.rng = Rng::new(1);
        st.step(&data, 1);
        let ids: Vec<i32> = st
            .glass_drinks
            .iter()
            .map(|&idx| data.drink(idx as usize).id)
            .collect();
        assert_eq!(ids, vec![60, 60, 60]);

        // Empty base-pool branch must also keep the heaviest finite boosted special drink.
        let mut no_base_data = data.clone();
        for d in &mut no_base_data.drinks {
            if !d.is_special && !d.is_strong() {
                d.is_enabled = false;
            }
        }
        let mut st_no_base = ChallengeState::new(&no_base_data, 1);
        st_no_base.set_drink_unlocked(4);
        st_no_base.set_drink_unlocked(5);
        st_no_base.round_drink_boosts[5] = 2.0f32.powi(123);
        st_no_base.rng = Rng::new(1);
        let picked = st_no_base.sample_single_drink(&no_base_data, false, false, false);
        assert_eq!(no_base_data.drink(picked as usize).id, 60);
    }

    #[test]
    fn hand_count_draw_decay_preserves_ratios_under_f32_underflow() {
        let mut custom_data = GameData::load_default().unwrap();
        let tiny_decay = 2.0f32.powi(-80);
        for sk in [TRICK_CHECK, TRICK_DOUBLE_FIST, TRICK_COOL_OFF] {
            custom_data.active_tricks[sk].hand_count_draw_decay = tiny_decay;
        }

        let mut st = ChallengeState::new(&custom_data, 1);
        st.hand_limit = 7;
        st.pukey_kiss_active = false;
        st.hand.clear();
        for sk in [TRICK_CHECK, TRICK_DOUBLE_FIST, TRICK_COOL_OFF] {
            for _ in 0..2 {
                st.hand.push(HandCard {
                    kind: CardKind::Active(sk as u8),
                    remain_turns: -1,
                    sealed: false,
                });
            }
        }

        let mut st_draw = st.clone();
        st_draw.rng = Rng::new(5);
        st_draw.resolve_draw_card(&custom_data, &[0], None);
        assert_eq!(st_draw.hand.len(), 7);
        assert_eq!(st_draw.hand[6].kind, CardKind::Active(TRICK_CHECK as u8));

        let mut st_init = st;
        st_init.set_drink_unlocked(0);
        st_init.set_drink_unlocked(1);
        st_init.rng = Rng::new(2);
        assert_eq!(
            st_init.draw_random_trick_from_unlocked_base(&custom_data),
            Some(TRICK_CHECK)
        );
    }

    #[test]
    fn fam_combo_entry_matches_f64_threshold_across_boundaries() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let data = GameData::load_default().unwrap();
        let mut st = ChallengeState::new(&data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 32;
        st.fam_alcohol_max = data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0]);
        st.pending_fam_base_cost = 100;
        st.validate(&data).unwrap();

        let mut st_edge = st.clone();
        st_edge.rng = Rng::new(1_166_860);
        st_edge.step(&data, Action::ChangeFamRule.to_index());
        assert_eq!(st_edge.pending_fam_rules_slice(), &[7, 0]);

        let mut tiny_data = data;
        tiny_data.fam_tables[1].combo_base_chance = f32::from_bits(1);
        tiny_data.fam_tables[1].skills = vec![FamTableEntry {
            skill_idx: 0,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 100,
        }];
        tiny_data.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: Some(7),
            skill_b: Some(8),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 140,
        }];
        let mut st_tiny = st;
        st_tiny.fam_alcohol = 1;
        st_tiny.rng = Rng::new(0xffff_ffff_ffff_fffe);
        let br = st_tiny.belief_fam_change_branches(&tiny_data, 42);
        let total: f64 = br.iter().map(|(w, _, _)| *w).sum();
        let combo_w = br
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [7, 8])
            .expect("expected tiny combo branch")
            .0;
        let expected_p = f64::from(f32::from_bits(1)) * (1.0 / 94.0);
        assert!(
            combo_w > 0.0 && ((combo_w / total) - expected_p).abs() < 1e-60,
            "combo_p={} expected={expected_p}",
            combo_w / total
        );

        st_tiny.step(&tiny_data, Action::ChangeFamRule.to_index());
        assert_eq!(st_tiny.pending_fam_rules_slice(), &[7, 8]);
    }

    #[test]
    fn belief_fam_change_ultra_rare_ordered_pairs_preserve_exact_subnormal_mass() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut table_data = GameData::load_default().unwrap();
        table_data.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        table_data.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let tiny = f32::from_bits(128);
        let huge = 2.0f32.powi(127);
        table_data.hard_fam_skill_weight_mult[0] = tiny;
        table_data.hard_fam_skill_weight_mult[7] = tiny;
        table_data.hard_fam_skill_weight_mult[8] = huge;
        table_data.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 8,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        table_data.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];

        let mut st = ChallengeState::new(&table_data, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = table_data.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0, 8]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&table_data, 42);
        assert_eq!(br.len(), 9);
        for pair in [&[0u8, 7u8][..], &[7u8, 0u8][..]] {
            let w = br
                .iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == pair)
                .expect("missing ultra-rare ordered pair branch")
                .0;
            assert_eq!(w.to_bits(), 8, "pair={pair:?} bits={}", w.to_bits());
        }
    }

    #[test]
    fn belief_fam_change_duplicate_rows_are_order_independent() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        fn for_each_perm<T>(items: &mut [T], k: usize, f: &mut impl FnMut(&[T])) {
            if k == 1 {
                f(items);
                return;
            }
            for_each_perm(items, k - 1, f);
            for i in 0..k - 1 {
                if k.is_multiple_of(2) {
                    items.swap(i, k - 1);
                } else {
                    items.swap(0, k - 1);
                }
                for_each_perm(items, k - 1, f);
            }
        }

        let eps = 2.0f32.powi(-53);
        let expected_w = 1.0f64 + 2.0f64.powi(-52);
        let base_data = GameData::load_default().unwrap();

        // Duplicate fixed combo rows under forced combo (no random pair).
        let mut st_combo = ChallengeState::new(&base_data, 1);
        st_combo.round = 28;
        st_combo.phase = Phase::FamRuleSuggest;
        st_combo.fam_alcohol = 1;
        st_combo.fam_alcohol_max = base_data.challenge_fam_alcohol_max(28);
        st_combo.coins = 999;
        st_combo.set_pending_fam_rules(&[7, 0]);
        st_combo.pending_fam_base_cost = 140;

        let mut combo_rows = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: eps,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(18),
                random_pair: false,
                weight: eps,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(7),
                skill_b: Some(8),
                random_pair: false,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
        ];
        let mut c_perms = 0usize;
        let clen = combo_rows.len();
        for_each_perm(&mut combo_rows, clen, &mut |perm| {
            let mut d = base_data.clone();
            d.fam_tables[1].combos = perm.to_vec();
            let br = st_combo.belief_fam_change_branches(&d, 42);
            assert_eq!(br.len(), 2);
            let w = br
                .iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == [0, 18])
                .unwrap()
                .0;
            assert_eq!(w.to_bits(), expected_w.to_bits());
            c_perms += 1;
        });
        assert_eq!(c_perms, 24);

        // Duplicate single rows with no combos.
        let mut st_single = st_combo;
        st_single.fam_alcohol = 0;
        st_single.set_pending_fam_rules(&[0]);
        st_single.pending_fam_base_cost = 100;
        let mut single_rows = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 0,
                weight: eps,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 0,
                weight: eps,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        let mut s_perms = 0usize;
        let slen = single_rows.len();
        for_each_perm(&mut single_rows, slen, &mut |perm| {
            let mut d = base_data.clone();
            d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.fam_tables[1].combos.clear();
            d.fam_tables[1].skills = perm.to_vec();
            let br = st_single.belief_fam_change_branches(&d, 42);
            assert_eq!(br.len(), 2);
            let w = br
                .iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == [0])
                .unwrap()
                .0;
            assert_eq!(w.to_bits(), expected_w.to_bits());
            s_perms += 1;
        });
        assert_eq!(s_perms, 24);
    }

    #[test]
    fn belief_fam_change_extreme_fixed_combo_preserves_min_subnormal_branch() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let hi_mult = 2.0f32.powi(100);
        let lo_mult = 2.0f32.powi(-115);
        for sk in [0usize, 2, 8] {
            d.hard_fam_skill_weight_mult[sk] = hi_mult;
            d.hard_fam_skill_combo_weight_mult[sk] = hi_mult;
        }
        for sk in [7usize, 18] {
            d.hard_fam_skill_weight_mult[sk] = lo_mult;
            d.hard_fam_skill_combo_weight_mult[sk] = lo_mult;
        }
        d.fam_tables[1].combo_base_chance = 1.0;
        d.fam_tables[1].skills = vec![FamTableEntry {
            skill_idx: 0,
            weight: 2.0f32.powi(-100),
            scaling: WeightScaling::None,
            change_cost: 100,
        }];
        d.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(2),
                random_pair: false,
                weight: 1.5 * 2.0f32.powi(100),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(8),
                random_pair: false,
                weight: 1.5 * 2.0f32.powi(100),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(2),
                skill_b: Some(8),
                random_pair: false,
                weight: 1.5 * 2.0f32.powi(100),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(7),
                skill_b: Some(18),
                random_pair: false,
                weight: 2.375 * 2.0f32.powi(-114),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
        ];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 93;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0]);
        st.pending_fam_base_cost = 100;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 5);
        let rare_w = br
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [7, 18])
            .expect("missing extreme fixed combo [7, 18]")
            .0;
        assert_eq!(rare_w.to_bits(), 1, "rare_w bits={}", rare_w.to_bits());
    }

    #[test]
    fn belief_fam_change_merged_cost_ultra_rare_pairs_preserve_min_subnormal_mass() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let tiny = f32::from_bits(64);
        let huge = 2.0f32.powi(127);
        d.hard_fam_skill_weight_mult[0] = tiny;
        d.hard_fam_skill_weight_mult[7] = tiny;
        d.hard_fam_skill_weight_mult[8] = huge;
        d.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 0,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 101,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 8,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        d.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0, 8]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 10);
        for pair in [&[0u8, 7u8][..], &[7u8, 0u8][..]] {
            let w = br
                .iter()
                .find(|(_, _, s)| {
                    s.pending_fam_rules_slice() == pair && s.pending_fam_base_cost == 140
                })
                .expect("missing merged-cost ultra-rare pair branch")
                .0;
            assert_eq!(w.to_bits(), 1, "pair={pair:?} bits={}", w.to_bits());
        }
    }

    #[test]
    fn belief_fam_change_large_distinct_cost_table_avoids_quadratic_compat_storage() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.fam_tables[1].skills = (0..8192)
            .map(|cost| FamTableEntry {
                skill_idx: 0,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: cost,
            })
            .chain((0..8192).map(|cost| FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: cost,
            }))
            .collect();
        d.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: Some(7),
            skill_b: Some(0),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 140,
        }];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[7, 0]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 1);
        assert_eq!(br[0].2.pending_fam_rules_slice(), &[7, 0]);

        // Verify ID-aggregated `compat_sum` matches exact `q = 0.5` on distinct-cost rows.
        d.fam_tables[1].skills = (0..128)
            .map(|cost| FamTableEntry {
                skill_idx: 0,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: cost,
            })
            .chain((0..128).map(|cost| FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: cost,
            }))
            .collect();
        d.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];
        let br_rand = st.belief_fam_change_branches(&d, 42);
        let pair_mass: f64 = br_rand
            .iter()
            .filter(|(_, _, s)| s.pending_fam_rules_len == 2)
            .map(|(w, _, _)| *w)
            .sum();
        let expected_pair_mass = 1.0 - 0.5f64.powi(32);
        assert!(
            (pair_mass - expected_pair_mass).abs() < 1e-12,
            "pair_mass={pair_mass} expected={expected_pair_mass}"
        );
    }

    #[test]
    fn belief_fam_change_zero_mass_rand_pair_skips_quadratic_allocation() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let huge = 2.0f32.powi(127);
        let tiny = f32::from_bits(64);
        d.hard_fam_skill_weight_mult[0] = huge;
        d.hard_fam_skill_weight_mult[7] = tiny;
        d.hard_fam_skill_weight_mult[8] = huge;
        d.hard_fam_skill_combo_weight_mult[0] = huge;
        d.hard_fam_skill_combo_weight_mult[8] = huge;
        d.fam_tables[1].skills = (0..8192)
            .map(|cost| FamTableEntry {
                skill_idx: 0,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: cost,
            })
            .chain((0..8192).map(|cost| FamTableEntry {
                skill_idx: 7,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: cost,
            }))
            .collect();
        d.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(8),
                random_pair: false,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 0,
            },
        ];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0, 8]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 1);
        assert_eq!(br[0].2.pending_fam_rules_slice(), &[0, 8]);
    }

    #[test]
    fn belief_fam_change_and_sampling_large_pair_cost_avoid_i32_overflow() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        assert_eq!(fam_random_pair_cost(20_000_000, 20_000_000, 70), 28_000_000);
        assert_eq!(fam_random_pair_cost(20_000_001, 20_000_000, 70), 28_000_000);
        assert_eq!(fam_random_pair_cost(i32::MAX, i32::MAX, 100), i32::MAX);
        assert_eq!(
            scale_by_pow2(f64::from_bits(0x3fe0_0000_0000_0001), -1074).to_bits(),
            1
        );

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let tiny = f32::from_bits(64);
        let huge = 2.0f32.powi(127);
        d.hard_fam_skill_weight_mult[0] = tiny;
        d.hard_fam_skill_weight_mult[7] = tiny;
        d.hard_fam_skill_weight_mult[8] = huge;
        d.fam_tables[1].combo_base_chance = 1.0;
        d.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 20_000_000,
            },
            FamTableEntry {
                skill_idx: 0,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 20_000_001,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 20_000_000,
            },
            FamTableEntry {
                skill_idx: 8,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        d.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 93;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[8]);
        st.pending_fam_base_cost = 100;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 10);
        for (_, _, next) in &br {
            next.validate(&d).unwrap();
        }
        for pair in [&[0u8, 7u8][..], &[7u8, 0u8][..]] {
            let (w_hi, _, next) = br
                .iter()
                .find(|(_, _, s)| s.pending_fam_rules_slice() == pair)
                .expect("missing large-cost ultra-rare pair branch");
            assert_eq!(next.pending_fam_base_cost, 28_000_000);
            assert_eq!(w_hi.to_bits(), 1, "pair={pair:?} bits={}", w_hi.to_bits());
        }
    }

    #[test]
    fn belief_fam_change_tiny_rand_pair_overlapping_fixed_key_survives() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let p120 = 2.0f32.powi(120);
        let m120 = 2.0f32.powi(-120);
        d.hard_fam_skill_weight_mult[0] = p120;
        d.hard_fam_skill_combo_weight_mult[0] = p120;
        d.hard_fam_skill_weight_mult[8] = p120;
        d.hard_fam_skill_combo_weight_mult[8] = p120;
        d.hard_fam_skill_weight_mult[7] = 2.0f32.powi(-121);
        d.hard_fam_skill_combo_weight_mult[7] = 2.0f32.powi(-117);
        d.hard_fam_skill_weight_mult[18] = 1.0;
        d.hard_fam_skill_combo_weight_mult[18] = 2.0f32.powi(-117);
        d.fam_tables[1].combo_base_chance = 1.0;
        d.fam_tables[1].random_pair_cost_pct = 70;
        d.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 7,
                weight: 0.75 * m120,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: p120,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        d.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(8),
                random_pair: false,
                weight: p120,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(7),
                skill_b: Some(18),
                random_pair: false,
                weight: 0.875 * 2.0f32.powi(-119),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: m120,
                scaling: WeightScaling::None,
                change_cost: 0,
            },
        ];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 47;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[18]);
        st.pending_fam_base_cost = 100;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 4);
        let (w_hi, _, _) = br
            .iter()
            .find(|(_, _, s)| {
                s.pending_fam_rules_slice() == [7, 18] && s.pending_fam_base_cost == 140
            })
            .expect("missing [7, 18] branch recovered by overlapping rand-pair mass");
        assert_eq!(w_hi.to_bits(), 1, "w_hi bits={}", w_hi.to_bits());
    }

    #[test]
    fn dd_unboost_rounds_all_subnormal_midpoints_and_preserves_r11_02() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let db = 2.0f64.powi(-562);
        let eps = 2.0f64.powi(-623);
        let mid_cases = [
            (Dd(0.5 * db, eps), 0u64, 1u64),
            (Dd(0.5 * db, 0.0), 0, 0),
            (Dd(1.5 * db, -eps), 1, 1),
            (Dd(1.5 * db, 0.0), 1, 2),
            (Dd(2.5 * db, eps), 2, 3),
            (Dd(2.5 * db, 0.0), 2, 2),
            (Dd(3.5 * db, -eps), 3, 3),
            (Dd(3.5 * db, 0.0), 3, 4),
            (
                Dd(((1u64 << 52) as f64 - 0.5) * db, eps),
                (1u64 << 52) - 1,
                1u64 << 52,
            ),
            (
                Dd(((1u64 << 52) as f64 - 0.5) * db, -eps),
                (1u64 << 52) - 1,
                (1u64 << 52) - 1,
            ),
        ];
        for (dd, expected_k_lo, resolved_bits) in mid_cases {
            let mut called = false;
            let got = dd_unboost_with_exact(dd, |k_lo| {
                called = true;
                assert_eq!(k_lo, expected_k_lo, "dd={dd:?}");
                resolved_bits
            });
            assert!(called, "expected exact callback for dd={dd:?}");
            assert_eq!(got.0.to_bits(), resolved_bits, "dd={dd:?}");
        }
        for (dd, expected_bits) in [
            (Dd(0.25 * db, 0.0), 0u64),
            (Dd(0.75 * db, 0.0), 1),
            (Dd(1.25 * db, 0.0), 1),
            (Dd(1.75 * db, 0.0), 2),
        ] {
            let got = dd_unboost_with_exact(dd, |_| panic!("unexpected exact callback for {dd:?}"));
            assert_eq!(got.0.to_bits(), expected_bits, "dd={dd:?}");
        }
        assert_eq!(
            scale_by_pow2(-f64::MIN_POSITIVE, -1023).to_bits(),
            (-0.0f64).to_bits()
        );

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let p120 = 2.0f32.powi(120);
        d.hard_fam_skill_weight_mult[0] = p120;
        d.hard_fam_skill_combo_weight_mult[0] = p120;
        d.hard_fam_skill_weight_mult[8] = p120;
        d.hard_fam_skill_combo_weight_mult[8] = p120;
        d.hard_fam_skill_weight_mult[7] = 2.0f32.powi(-121);
        d.hard_fam_skill_combo_weight_mult[7] = 2.0f32.powi(-117);
        d.hard_fam_skill_weight_mult[18] = 1.0;
        d.hard_fam_skill_combo_weight_mult[18] = 2.0f32.powi(-117);
        d.fam_tables[1].combo_base_chance = 1.0;
        d.fam_tables[1].skills = vec![FamTableEntry {
            skill_idx: 18,
            weight: p120,
            scaling: WeightScaling::None,
            change_cost: 100,
        }];
        let h = 49.0f32 / 32.0f32;
        d.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(8),
                random_pair: false,
                weight: h * p120,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(8),
                skill_b: Some(0),
                random_pair: false,
                weight: 2.0f32.powi(60),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: Some(7),
                skill_b: Some(18),
                random_pair: false,
                weight: 3.0 * h * 2.0f32.powi(-119),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
        ];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 47;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[18]);
        st.pending_fam_base_cost = 100;

        let br = st.belief_fam_change_branches(&d, 42);
        let (w_hi, _, _) = br
            .iter()
            .find(|(_, _, s)| {
                s.pending_fam_rules_slice() == [7, 18] && s.pending_fam_base_cost == 140
            })
            .expect("missing [7, 18] branch");
        assert_eq!(w_hi.to_bits(), 1, "w_hi bits={}", w_hi.to_bits());
    }

    #[test]
    fn belief_fam_change_distinct_cost_zero_mass_directions_skip_and_stream_bounded() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let huge = 2.0f32.powi(127);
        let tiny = f32::from_bits(64);
        d.hard_fam_skill_weight_mult[0] = huge;
        d.hard_fam_skill_weight_mult[7] = tiny;
        d.hard_fam_skill_weight_mult[8] = huge;
        d.hard_fam_skill_combo_weight_mult[0] = huge;
        d.hard_fam_skill_combo_weight_mult[8] = huge;
        d.fam_tables[1].skills = (0..8192)
            .map(|i| FamTableEntry {
                skill_idx: 0,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 16_384 * i,
            })
            .chain((0..8192).map(|j| FamTableEntry {
                skill_idx: 7,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 2 * j,
            }))
            .collect();
        d.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(8),
                random_pair: false,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 2.0f32.powi(94),
                scaling: WeightScaling::None,
                change_cost: 0,
            },
        ];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0, 8]);
        st.pending_fam_base_cost = 140;

        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), 1);
        assert_eq!(br[0].2.pending_fam_rules_slice(), &[0, 8]);

        // Case 2 streaming K-way heap path: direction total > 0.5*delta while each unique cost
        // key stays < 0.5*delta and is discarded immediately after unboosting.
        d.fam_tables[1].skills = (0..64)
            .map(|i| FamTableEntry {
                skill_idx: 0,
                weight: huge,
                scaling: WeightScaling::None,
                change_cost: 16_384 * i,
            })
            .chain((0..64).map(|j| FamTableEntry {
                skill_idx: 7,
                weight: tiny,
                scaling: WeightScaling::None,
                change_cost: 2 * j,
            }))
            .collect();
        d.fam_tables[1].combos[1].weight = 2.0f32.powi(100);
        let br_stream = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br_stream.len(), 1);
        assert_eq!(br_stream[0].2.pending_fam_rules_slice(), &[0, 8]);
    }

    #[test]
    fn belief_fam_change_symmetric_pair_mass_preserves_both_directions_r12_01() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let p120 = 2.0f32.powi(120);
        let m120 = 2.0f32.powi(-120);
        d.hard_fam_skill_weight_mult[0] = p120;
        d.hard_fam_skill_combo_weight_mult[0] = p120;
        d.hard_fam_skill_weight_mult[8] = p120;
        d.hard_fam_skill_combo_weight_mult[8] = p120;
        d.hard_fam_skill_weight_mult[7] = m120;
        d.hard_fam_skill_weight_mult[18] = 2.0f32.powi(115);
        d.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 7,
                weight: 1.25 * 2.0f32.powi(-10),
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 2.0f32.powi(-116),
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: 1.5 * 2.0f32.powi(115),
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        d.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(8),
                random_pair: false,
                weight: 1.25 * p120,
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 1.5 * m120,
                scaling: WeightScaling::None,
                change_cost: 0,
            },
        ];

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0, 8]);
        st.pending_fam_base_cost = 140;

        for pct in [70, 0, -70, i32::MIN, i32::MAX] {
            d.fam_tables[1].random_pair_cost_pct = pct;
            let expected_cost = fam_random_pair_cost(100, 100, pct);
            let br = st.belief_fam_change_branches(&d, 42);
            assert_eq!(br.len(), 3, "pct={pct}");
            let fwd = br
                .iter()
                .find(|(_, _, s)| {
                    s.pending_fam_rules_slice() == [7, 18]
                        && s.pending_fam_base_cost == expected_cost
                })
                .expect("missing [7, 18]");
            let rev = br
                .iter()
                .find(|(_, _, s)| {
                    s.pending_fam_rules_slice() == [18, 7]
                        && s.pending_fam_base_cost == expected_cost
                })
                .expect("missing [18, 7]");
            assert_eq!(fwd.0.to_bits(), 1, "pct={pct}");
            assert_eq!(rev.0.to_bits(), 1, "pct={pct}");
            assert_eq!(fwd.0.to_bits(), rev.0.to_bits(), "pct={pct}");
            assert_eq!(fwd.1.to_bits(), rev.1.to_bits(), "pct={pct}");
        }

        // Verify multi-row n_u == n_v == 2 directions emit bit-identical cost buckets.
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 2.0,
                scaling: WeightScaling::None,
                change_cost: 200,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: 3.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: 5.0,
                scaling: WeightScaling::None,
                change_cost: 200,
            },
        ];
        d.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];
        for pct in [70, -70] {
            d.fam_tables[1].random_pair_cost_pct = pct;
            let br = st.belief_fam_change_branches(&d, 42);
            let fwd: Vec<(i32, u64, u64)> = br
                .iter()
                .filter(|(_, _, s)| s.pending_fam_rules_slice() == [7, 18])
                .map(|&(hi, lo, ref s)| (s.pending_fam_base_cost, hi.to_bits(), lo.to_bits()))
                .collect();
            let rev: Vec<(i32, u64, u64)> = br
                .iter()
                .filter(|(_, _, s)| s.pending_fam_rules_slice() == [18, 7])
                .map(|&(hi, lo, ref s)| (s.pending_fam_base_cost, hi.to_bits(), lo.to_bits()))
                .collect();
            assert_eq!(fwd.len(), if pct > 0 { 3 } else { 1 }, "pct={pct}");
            assert_eq!(fwd, rev, "pct={pct}");
        }
    }

    #[test]
    fn belief_fam_change_many_fixed_costs_linear_merge_and_heap_stream_r12_02() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let mut d = GameData::load_default().unwrap();
        d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let p127 = 2.0f32.powi(127);
        // `2.0f32.powi(-143)` underflows to 0.0 because `2^143` overflows `f32` before reciprocal.
        let m143 = f32::from_bits(64);
        let n = 8192usize;
        d.hard_fam_skill_weight_mult[0] = p127;
        d.hard_fam_skill_combo_weight_mult[0] = p127;
        d.hard_fam_skill_weight_mult[8] = p127;
        d.hard_fam_skill_combo_weight_mult[8] = p127;
        d.hard_fam_skill_weight_mult[7] = m143;
        d.fam_tables[1].random_pair_cost_pct = 100;
        d.fam_tables[1].skills = (0..n)
            .map(|i| FamTableEntry {
                skill_idx: 0,
                weight: p127,
                scaling: WeightScaling::None,
                change_cost: (2 * i) as i32,
            })
            .chain(std::iter::once(FamTableEntry {
                skill_idx: 7,
                weight: m143,
                scaling: WeightScaling::None,
                change_cost: 0,
            }))
            .collect();
        d.fam_tables[1].combos = std::iter::once(FamComboEntry {
            skill_a: Some(0),
            skill_b: Some(8),
            random_pair: false,
            weight: p127,
            scaling: WeightScaling::None,
            change_cost: 140,
        })
        .chain((0..n).map(|k| FamComboEntry {
            skill_a: Some(0),
            skill_b: Some(7),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: (2 * k + 1) as i32,
        }))
        .chain(std::iter::once(FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }))
        .collect();

        let mut st = ChallengeState::new(&d, 1);
        st.round = 28;
        st.phase = Phase::FamRuleSuggest;
        st.fam_alcohol = 1;
        st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
        st.coins = 999;
        st.set_pending_fam_rules(&[0, 8]);
        st.pending_fam_base_cost = 140;

        // 8192 x 1 linear single-pass merge against 8192 non-matching odd fixed costs.
        let br = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br.len(), n + 1);

        // 2 x 8192 heap streaming merge (`scan_work > heap_work`) against 8192 odd fixed costs.
        d.fam_tables[1].skills.push(FamTableEntry {
            skill_idx: 7,
            weight: m143,
            scaling: WeightScaling::None,
            change_cost: 2,
        });
        let br_heap = st.belief_fam_change_branches(&d, 42);
        assert_eq!(br_heap.len(), n + 1);

        // Verify matching fixed cost recovery on a 1 x 1024 table with 1024 odd distractors.
        let mut d_rec = GameData::load_default().unwrap();
        d_rec.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d_rec.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let p120 = 2.0f32.powi(120);
        let m120 = 2.0f32.powi(-120);
        d_rec.hard_fam_skill_weight_mult[0] = p120;
        d_rec.hard_fam_skill_combo_weight_mult[0] = p120;
        d_rec.hard_fam_skill_weight_mult[8] = p120;
        d_rec.hard_fam_skill_combo_weight_mult[8] = p120;
        d_rec.hard_fam_skill_weight_mult[7] = 2.0f32.powi(-121);
        d_rec.hard_fam_skill_combo_weight_mult[7] = 2.0f32.powi(-117);
        d_rec.hard_fam_skill_weight_mult[18] = 1.0;
        d_rec.hard_fam_skill_combo_weight_mult[18] = 2.0f32.powi(-117);
        d_rec.fam_tables[1].combo_base_chance = 1.0;
        d_rec.fam_tables[1].random_pair_cost_pct = 100;
        d_rec.fam_tables[1].skills = std::iter::once(FamTableEntry {
            skill_idx: 7,
            weight: 0.75 * m120,
            scaling: WeightScaling::None,
            change_cost: 100,
        })
        .chain(std::iter::once(FamTableEntry {
            skill_idx: 18,
            weight: p120,
            scaling: WeightScaling::None,
            change_cost: 40,
        }))
        .chain((0..1023).map(|k| FamTableEntry {
            skill_idx: 18,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 100 + 2 * k,
        }))
        .collect();
        d_rec.fam_tables[1].combos = std::iter::once(FamComboEntry {
            skill_a: Some(0),
            skill_b: Some(8),
            random_pair: false,
            weight: p120,
            scaling: WeightScaling::None,
            change_cost: 140,
        })
        .chain(std::iter::once(FamComboEntry {
            skill_a: Some(7),
            skill_b: Some(18),
            random_pair: false,
            weight: 0.875 * 2.0f32.powi(-119),
            scaling: WeightScaling::None,
            change_cost: 140,
        }))
        .chain((0..1024).map(|k| FamComboEntry {
            skill_a: Some(7),
            skill_b: Some(18),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 2 * k + 1,
        }))
        .chain(std::iter::once(FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: m120,
            scaling: WeightScaling::None,
            change_cost: 0,
        }))
        .collect();
        let mut st_rec = ChallengeState::new(&d_rec, 1);
        st_rec.round = 28;
        st_rec.phase = Phase::FamRuleSuggest;
        st_rec.fam_alcohol = 47;
        st_rec.fam_alcohol_max = d_rec.challenge_fam_alcohol_max(28);
        st_rec.coins = 999;
        st_rec.set_pending_fam_rules(&[18]);
        st_rec.pending_fam_base_cost = 100;
        let br_rec = st_rec.belief_fam_change_branches(&d_rec, 42);
        let recovered = br_rec
            .iter()
            .find(|(_, _, s)| {
                s.pending_fam_rules_slice() == [7, 18] && s.pending_fam_base_cost == 140
            })
            .expect("missing recovered [7, 18] branch");
        assert_eq!(recovered.0.to_bits(), 1, "bits={}", recovered.0.to_bits());

        // Direct bit-for-bit parity between stream_rand_pairs_by_cost,
        // accumulate_rand_pairs_for_cost, and brute-force enumeration.
        let pair_scale = Dd(1.25, 2.0f64.powi(-54));
        for (a_len, b_len) in [(1usize, 16usize), (2, 16), (4, 6)] {
            let a_singles: Vec<(usize, i32, Dd)> = (0..a_len)
                .map(|i| (7, (i as i32) * 10, Dd(1.0 + i as f64 * 0.25, 0.0)))
                .collect();
            let b_singles: Vec<(usize, i32, Dd)> = (0..b_len)
                .map(|j| (18, (j as i32) * 5, Dd(2.0 + j as f64 * 0.125, 0.0)))
                .collect();
            let a_sw: Vec<Dd> = a_singles.iter().map(|s| s.2).collect();
            let b_sw: Vec<Dd> = b_singles.iter().map(|s| s.2).collect();
            for pct in [100, 70, -70] {
                let mut brute = std::collections::BTreeMap::<i32, Dd>::new();
                for p in 0..a_len {
                    let i = if pct > 0 { p } else { a_len - 1 - p };
                    for q in 0..b_len {
                        let j = if pct > 0 { q } else { b_len - 1 - q };
                        let c = fam_random_pair_cost(a_singles[i].1, b_singles[j].1, pct);
                        let m = dd_pair_mass(pair_scale, a_sw[i], b_sw[j]);
                        brute
                            .entry(c)
                            .and_modify(|e| *e = dd_add(*e, m))
                            .or_insert(m);
                    }
                }
                let mut targets: Vec<i32> = vec![-10, 0, 1, 7, 15, 25, 35, 50, 75, 100, 999];
                for (idx, &k) in brute.keys().enumerate() {
                    if idx % 2 == 0 {
                        targets.push(k);
                    }
                }
                targets.sort_unstable();
                targets.dedup();
                let mut streamed = std::collections::BTreeMap::<i32, Dd>::new();
                stream_rand_pairs_by_cost(
                    (&a_singles, &a_sw),
                    (&b_singles, &b_sw),
                    pct,
                    pair_scale,
                    Some(&targets),
                    |c, acc| {
                        streamed.insert(c, acc);
                    },
                );
                let mut two_ptr = std::collections::BTreeMap::<i32, Dd>::new();
                for &t in &targets {
                    let mut acc = Dd(0.0, 0.0);
                    accumulate_rand_pairs_for_cost(
                        (&a_singles, &a_sw),
                        (&b_singles, &b_sw),
                        pct,
                        t,
                        pair_scale,
                        &mut acc,
                    );
                    if acc.0 != 0.0 || acc.1 != 0.0 {
                        two_ptr.insert(t, acc);
                    }
                }
                let expected: std::collections::BTreeMap<i32, (u64, u64)> = targets
                    .iter()
                    .filter_map(|&t| brute.get(&t).map(|&d| (t, (d.0.to_bits(), d.1.to_bits()))))
                    .collect();
                let got_stream: std::collections::BTreeMap<i32, (u64, u64)> = streamed
                    .into_iter()
                    .map(|(k, d)| (k, (d.0.to_bits(), d.1.to_bits())))
                    .collect();
                let got_two_ptr: std::collections::BTreeMap<i32, (u64, u64)> = two_ptr
                    .into_iter()
                    .map(|(k, d)| (k, (d.0.to_bits(), d.1.to_bits())))
                    .collect();
                assert_eq!(got_stream, expected, "a={a_len} b={b_len} pct={pct}");
                assert_eq!(got_two_ptr, expected, "a={a_len} b={b_len} pct={pct}");
            }
        }
    }

    #[test]
    fn belief_fam_change_single_cost_fast_path_matches_streaming_and_half_total_r13_01() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let p120 = 2.0f32.powi(120);
        let m120 = 2.0f32.powi(-120);
        let p115 = 2.0f32.powi(115);

        let make_state = |d: &GameData| {
            let mut st = ChallengeState::new(d, 1);
            st.round = 28;
            st.phase = Phase::FamRuleSuggest;
            st.fam_alcohol = 1;
            st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
            st.coins = 999;
            st.set_pending_fam_rules(&[0, 8]);
            st.pending_fam_base_cost = 140;
            st
        };

        for (xi, yi) in [(43u32, 51u32), (59, 60), (34, 50), (41, 47)] {
            let x = xi as f32 / 32.0;
            let y = yi as f32 / 32.0;
            let mut d = GameData::load_default().unwrap();
            d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_weight_mult[0] = p120;
            d.hard_fam_skill_combo_weight_mult[0] = p120;
            d.hard_fam_skill_weight_mult[8] = p120;
            d.hard_fam_skill_combo_weight_mult[8] = p120;
            d.hard_fam_skill_weight_mult[7] = m120;
            d.hard_fam_skill_weight_mult[18] = p115;
            d.fam_tables[1].skills = vec![
                FamTableEntry {
                    skill_idx: 7,
                    weight: 2.0f32.powi(-14),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 7,
                    weight: (x - 0.0625) * 2.0f32.powi(-10),
                    scaling: WeightScaling::None,
                    change_cost: 101,
                },
                FamTableEntry {
                    skill_idx: 18,
                    weight: y * p115,
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 18,
                    weight: 2.0f32.powi(10),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
            ];
            d.fam_tables[1].combos = vec![
                FamComboEntry {
                    skill_a: Some(0),
                    skill_b: Some(8),
                    random_pair: false,
                    weight: x * p120,
                    scaling: WeightScaling::None,
                    change_cost: 140,
                },
                FamComboEntry {
                    skill_a: None,
                    skill_b: None,
                    random_pair: true,
                    weight: y * m120,
                    scaling: WeightScaling::None,
                    change_cost: 0,
                },
            ];
            let st = make_state(&d);
            for pct in [70, 0] {
                d.fam_tables[1].random_pair_cost_pct = pct;
                let br = st.belief_fam_change_branches(&d, 42);
                assert_eq!(br.len(), 1, "x={xi}/32 y={yi}/32 pct={pct}");
                assert_eq!(br[0].2.pending_fam_rules_slice(), &[0, 8]);
            }

            if (xi, yi) == (43, 51) {
                d.fam_tables[1].random_pair_cost_pct = 70;
                // Point 5 control: same irrelevant tiny row at cost 100 (fast path) vs 200 (heap).
                d.fam_tables[1].skills.push(FamTableEntry {
                    skill_idx: 18,
                    weight: m120,
                    scaling: WeightScaling::None,
                    change_cost: 100,
                });
                let br_fast = st.belief_fam_change_branches(&d, 42);
                assert_eq!(br_fast.len(), 1);
                d.fam_tables[1].skills.last_mut().unwrap().change_cost = 200;
                let br_heap = st.belief_fam_change_branches(&d, 42);
                assert_eq!(br_heap.len(), 1);
            }
        }

        // 3-rule tie-break control from R13 report: identical bit-for-bit buckets in both directions.
        let mut d_tie = GameData::load_default().unwrap();
        d_tie.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d_tie.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        d_tie.fam_tables[1].random_pair_cost_pct = 100;
        d_tie.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 200,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 300,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: 5.0,
                scaling: WeightScaling::None,
                change_cost: 200,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: 2.0,
                scaling: WeightScaling::None,
                change_cost: 300,
            },
        ];
        d_tie.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];
        let st_tie = make_state(&d_tie);
        let br_tie = st_tie.belief_fam_change_branches(&d_tie, 42);
        let fwd: Vec<(i32, u64, u64)> = br_tie
            .iter()
            .filter(|(_, _, s)| s.pending_fam_rules_slice() == [7, 18])
            .map(|&(hi, lo, ref s)| (s.pending_fam_base_cost, hi.to_bits(), lo.to_bits()))
            .collect();
        let rev: Vec<(i32, u64, u64)> = br_tie
            .iter()
            .filter(|(_, _, s)| s.pending_fam_rules_slice() == [18, 7])
            .map(|&(hi, lo, ref s)| (s.pending_fam_base_cost, hi.to_bits(), lo.to_bits()))
            .collect();
        assert!(fwd.iter().any(|&(c, _, _)| c == 400));
        assert_eq!(fwd, rev);

        // 3-rule `wu_wv < MIN_FULL_DD_NORMAL` fallback: `wu * wv = 2^-1044 < 2^-969` while
        // `random_pair` dominates so both `[7, 18]` and `[18, 7]` survive identically.
        let mut d_sub = GameData::load_default().unwrap();
        d_sub.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d_sub.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        let p127 = 2.0f32.powi(127);
        let m143 = f32::from_bits(64);
        let m125 = 2.0f32.powi(-125);
        d_sub.hard_fam_skill_weight_mult[0] = p127;
        d_sub.hard_fam_skill_weight_mult[7] = m143;
        d_sub.hard_fam_skill_weight_mult[18] = m125;
        d_sub.fam_tables[1].random_pair_cost_pct = 100;
        d_sub.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: p127,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: m143,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: m125,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        d_sub.fam_tables[1].combos = vec![FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 0,
        }];
        let st_sub = make_state(&d_sub);
        let br_sub = st_sub.belief_fam_change_branches(&d_sub, 42);
        let sub_fwd = br_sub
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [7, 18])
            .expect("missing [7, 18] in subnormal fallback");
        let sub_rev = br_sub
            .iter()
            .find(|(_, _, s)| s.pending_fam_rules_slice() == [18, 7])
            .expect("missing [18, 7] in subnormal fallback");
        assert!(sub_fwd.0.is_finite() && sub_fwd.0 > 0.0);
        assert_eq!(sub_fwd.0.to_bits(), sub_rev.0.to_bits());
        assert_eq!(sub_fwd.1.to_bits(), sub_rev.1.to_bits());
    }

    #[test]
    fn belief_fam_change_exact_midpoint_streaming_and_boundary_r14_01_02() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let make_state = |d: &GameData, pending: &[usize]| {
            let mut st = ChallengeState::new(d, 1);
            st.round = 28;
            st.phase = Phase::FamRuleSuggest;
            st.fam_alcohol = 1;
            st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
            st.coins = 999;
            st.set_pending_fam_rules(pending);
            st.pending_fam_base_cost = 140;
            st
        };

        // Direct exact round-to-even checks across p_shift and k_lo boundaries.
        for &p_shift in &[0usize, 50, 1075, 1100] {
            for &k_lo in &[0u64, 1, 2, (1u64 << 52) - 1] {
                let den = BigUint::from_u64(3);
                let exact_mid = den.mul_u64(2 * k_lo + 1);
                let (mid_num, eff_den) = if p_shift <= 1075 {
                    (exact_mid, den.shl(1075 - p_shift))
                } else {
                    (exact_mid.shl(p_shift - 1075), den.clone())
                };
                let even_target = if (k_lo & 1) == 1 { k_lo + 1 } else { k_lo };
                assert_eq!(
                    exact_round_subnormal(&mid_num, &eff_den, p_shift, k_lo),
                    even_target,
                    "tie p_shift={p_shift} k_lo={k_lo}"
                );
                let above = mid_num.add(&BigUint::from_u64(1));
                assert_eq!(
                    exact_round_subnormal(&above, &eff_den, p_shift, k_lo),
                    k_lo + 1,
                    "above p_shift={p_shift} k_lo={k_lo}"
                );
                let below = mid_num.sub(&BigUint::from_u64(1));
                assert_eq!(
                    exact_round_subnormal(&below, &eff_den, p_shift, k_lo),
                    k_lo,
                    "below p_shift={p_shift} k_lo={k_lo}"
                );
            }
        }

        // R14-01: actual linear streaming (3x1), K-way heap (3x2), and (34, 50) variant.
        let p120 = 2.0f32.powi(120);
        let m120 = 2.0f32.powi(-120);
        let p115 = 2.0f32.powi(115);
        let build_r13_table = |xi: u32, yi: u32, with_id18_2_10: bool| {
            let x = xi as f32 / 32.0;
            let y = yi as f32 / 32.0;
            let mut d = GameData::load_default().unwrap();
            d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_weight_mult[0] = p120;
            d.hard_fam_skill_combo_weight_mult[0] = p120;
            d.hard_fam_skill_weight_mult[8] = p120;
            d.hard_fam_skill_combo_weight_mult[8] = p120;
            d.hard_fam_skill_weight_mult[7] = m120;
            d.hard_fam_skill_weight_mult[18] = p115;
            d.fam_tables[1].random_pair_cost_pct = 70;
            d.fam_tables[1].skills = vec![
                FamTableEntry {
                    skill_idx: 7,
                    weight: 2.0f32.powi(-14),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 7,
                    weight: (x - 0.0625) * 2.0f32.powi(-10),
                    scaling: WeightScaling::None,
                    change_cost: 101,
                },
                FamTableEntry {
                    skill_idx: 18,
                    weight: y * p115,
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
            ];
            if with_id18_2_10 {
                d.fam_tables[1].skills.push(FamTableEntry {
                    skill_idx: 18,
                    weight: 2.0f32.powi(10),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                });
            }
            d.fam_tables[1].combos = vec![
                FamComboEntry {
                    skill_a: Some(0),
                    skill_b: Some(8),
                    random_pair: false,
                    weight: x * p120,
                    scaling: WeightScaling::None,
                    change_cost: 140,
                },
                FamComboEntry {
                    skill_a: None,
                    skill_b: None,
                    random_pair: true,
                    weight: y * m120,
                    scaling: WeightScaling::None,
                    change_cost: 0,
                },
            ];
            d
        };

        let mut d14_01 = build_r13_table(43, 51, true);
        d14_01.fam_tables[1].skills.push(FamTableEntry {
            skill_idx: 7,
            weight: 2.0f32.powi(-40),
            scaling: WeightScaling::None,
            change_cost: 200,
        });
        let st14_01 = make_state(&d14_01, &[0, 8]);
        let br_lin = st14_01.belief_fam_change_branches(&d14_01, 42);
        assert_eq!(br_lin.len(), 1);
        assert_eq!(br_lin[0].2.pending_fam_rules_slice(), &[0, 8]);

        d14_01.fam_tables[1].skills.push(FamTableEntry {
            skill_idx: 18,
            weight: m120,
            scaling: WeightScaling::None,
            change_cost: 200,
        });
        let br_heap = st14_01.belief_fam_change_branches(&d14_01, 42);
        assert_eq!(br_heap.len(), 1);
        assert_eq!(br_heap[0].2.pending_fam_rules_slice(), &[0, 8]);

        let mut d34_50 = build_r13_table(34, 50, true);
        d34_50.fam_tables[1].skills.push(FamTableEntry {
            skill_idx: 7,
            weight: 2.0f32.powi(-100),
            scaling: WeightScaling::None,
            change_cost: 200,
        });
        let st34_50 = make_state(&d34_50, &[0, 8]);
        let br34_50 = st34_50.belief_fam_change_branches(&d34_50, 42);
        assert_eq!(br34_50.len(), 1);
        assert_eq!(br34_50[0].2.pending_fam_rules_slice(), &[0, 8]);

        // sign_lo = 0 control: removing the 2^10 row leaves true mass strictly below 0.5*delta.
        for (xi, yi) in [(43u32, 51u32), (34, 50), (59, 60)] {
            let d0 = build_r13_table(xi, yi, false);
            let st0 = make_state(&d0, &[0, 8]);
            let br0 = st0.belief_fam_change_branches(&d0, 42);
            assert_eq!(br0.len(), 1, "sign_lo=0 x={xi}/32 y={yi}/32");
        }

        // R14-02: exact Z = 2^-969 boundary (k in [-1, 0, 1]) and (85/64) * 2^-969 variant.
        let p127 = 2.0f32.powi(127);
        for k in [-1i32, 0, 1] {
            let mut d14_02 = GameData::load_default().unwrap();
            d14_02.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
            d14_02.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
            d14_02.hard_fam_skill_weight_mult[0] = p127;
            d14_02.hard_fam_skill_weight_mult[7] = 2.0f32.powi(-115);
            d14_02.hard_fam_skill_weight_mult[18] = 2.0f32.powi(-118);
            d14_02.fam_tables[1].random_pair_cost_pct = 100;
            d14_02.fam_tables[1].skills = vec![
                FamTableEntry {
                    skill_idx: 0,
                    weight: (9.0 / 8.0) * p127,
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 7,
                    weight: 2.0f32.powi(-110),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 18,
                    weight: 2.0f32.powi(-118 + k),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
            ];
            d14_02.fam_tables[1].combos = vec![
                FamComboEntry {
                    skill_a: Some(0),
                    skill_b: Some(7),
                    random_pair: false,
                    weight: 2.0f32.powi(99 + k),
                    scaling: WeightScaling::None,
                    change_cost: 140,
                },
                FamComboEntry {
                    skill_a: None,
                    skill_b: None,
                    random_pair: true,
                    weight: 81.0 / 64.0,
                    scaling: WeightScaling::None,
                    change_cost: 0,
                },
            ];
            let st14_02 = make_state(&d14_02, &[0, 7]);
            let br14_02 = st14_02.belief_fam_change_branches(&d14_02, 42);
            assert_eq!(br14_02.len(), 5, "k={k}");
            assert!(
                !br14_02
                    .iter()
                    .any(|(_, _, s)| { matches!(s.pending_fam_rules_slice(), [7, 18] | [18, 7]) }),
                "unexpected [7, 18]/[18, 7] for k={k}"
            );
        }

        let mut d85 = GameData::load_default().unwrap();
        d85.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d85.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        d85.hard_fam_skill_weight_mult[0] = p127;
        d85.hard_fam_skill_weight_mult[7] = 2.0f32.powi(-115);
        d85.hard_fam_skill_weight_mult[18] = 2.0f32.powi(-115);
        d85.fam_tables[1].random_pair_cost_pct = 100;
        d85.fam_tables[1].skills = vec![
            FamTableEntry {
                skill_idx: 0,
                weight: p127,
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 7,
                weight: (17.0 / 16.0) * 2.0f32.powi(-115),
                scaling: WeightScaling::None,
                change_cost: 100,
            },
            FamTableEntry {
                skill_idx: 18,
                weight: (5.0 / 4.0) * 2.0f32.powi(-116),
                scaling: WeightScaling::None,
                change_cost: 100,
            },
        ];
        d85.fam_tables[1].combos = vec![
            FamComboEntry {
                skill_a: Some(0),
                skill_b: Some(7),
                random_pair: false,
                weight: (85.0 / 64.0) * 2.0f32.powi(99),
                scaling: WeightScaling::None,
                change_cost: 140,
            },
            FamComboEntry {
                skill_a: None,
                skill_b: None,
                random_pair: true,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 0,
            },
        ];
        let st85 = make_state(&d85, &[0, 7]);
        let br85 = st85.belief_fam_change_branches(&d85, 42);
        assert_eq!(br85.len(), 5);
        assert!(
            !br85
                .iter()
                .any(|(_, _, s)| matches!(s.pending_fam_rules_slice(), [7, 18] | [18, 7]))
        );
    }

    #[test]
    fn belief_fam_change_exact_total_and_cursor_scaling_r15_01_02() {
        use crate::data::{FamComboEntry, FamTableEntry, WeightScaling};

        let make_state = |d: &GameData, pending: &[usize], fam_alc: i32, base_cost: i32| {
            let mut st = ChallengeState::new(d, 1);
            st.round = 28;
            st.phase = Phase::FamRuleSuggest;
            st.fam_alcohol = fam_alc;
            st.fam_alcohol_max = d.challenge_fam_alcohol_max(28);
            st.coins = 999;
            st.set_pending_fam_rules(pending);
            st.pending_fam_base_cost = base_cost;
            st
        };

        // R15-01: scaling all raw weights by `lambda` must keep identical keys and scaled ratios.
        let p120 = 2.0f32.powi(120);
        let m120 = 2.0f32.powi(-120);
        let p115 = 2.0f32.powi(115);
        let y = 37.0f32 / 32.0;
        let mut ref_08: Option<u64> = None;
        let mut ref_12: Option<u64> = None;
        for lam in [1.0f32, 1.5, 1.25, 1.75] {
            let mut d = GameData::load_default().unwrap();
            d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_weight_mult[0] = p120;
            d.hard_fam_skill_combo_weight_mult[0] = p120;
            d.hard_fam_skill_weight_mult[8] = p120;
            d.hard_fam_skill_combo_weight_mult[8] = p120;
            d.hard_fam_skill_weight_mult[1] = m120;
            d.hard_fam_skill_combo_weight_mult[1] = m120;
            d.hard_fam_skill_weight_mult[2] = m120;
            d.hard_fam_skill_combo_weight_mult[2] = m120;
            d.hard_fam_skill_weight_mult[7] = m120;
            d.hard_fam_skill_weight_mult[18] = p115;
            d.fam_tables[1].random_pair_cost_pct = 70;
            d.fam_tables[1].skills = vec![
                FamTableEntry {
                    skill_idx: 7,
                    weight: lam * 2.0f32.powi(-10),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 18,
                    weight: lam * y * p115,
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
                FamTableEntry {
                    skill_idx: 18,
                    weight: lam * 2.0f32.powi(7),
                    scaling: WeightScaling::None,
                    change_cost: 100,
                },
            ];
            d.fam_tables[1].combos = vec![
                FamComboEntry {
                    skill_a: Some(0),
                    skill_b: Some(8),
                    random_pair: false,
                    weight: lam * 2.0f32.powi(121),
                    scaling: WeightScaling::None,
                    change_cost: 140,
                },
                FamComboEntry {
                    skill_a: Some(1),
                    skill_b: Some(2),
                    random_pair: false,
                    weight: lam * 8.0,
                    scaling: WeightScaling::None,
                    change_cost: 140,
                },
                FamComboEntry {
                    skill_a: None,
                    skill_b: None,
                    random_pair: true,
                    weight: lam * y * m120,
                    scaling: WeightScaling::None,
                    change_cost: 0,
                },
            ];
            let st = make_state(&d, &[0, 8], 1, 140);
            let br = st.belief_fam_change_branches(&d, 42);
            assert_eq!(br.len(), 2, "lam={lam}");
            let b08 = br
                .iter()
                .find(|(_, _, s)| {
                    s.pending_fam_rules_slice() == [0, 8] && s.pending_fam_base_cost == 140
                })
                .expect("missing [0, 8]");
            let b12 = br
                .iter()
                .find(|(_, _, s)| {
                    s.pending_fam_rules_slice() == [1, 2] && s.pending_fam_base_cost == 140
                })
                .expect("missing [1, 2]");
            let n08 = (b08.0 / f64::from(lam)).to_bits();
            let n12 = (b12.0 / f64::from(lam)).to_bits();
            assert_eq!(*ref_08.get_or_insert(n08), n08, "lam={lam}");
            assert_eq!(*ref_12.get_or_insert(n12), n12, "lam={lam}");
        }

        // R15-02 Repro A: 1 x N midpoint streaming resolves in linear cursor passes.
        for n in [512usize, 8192] {
            let mut d = GameData::load_default().unwrap();
            d.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
            d.hard_fam_skill_weight_mult[0] = p120;
            d.hard_fam_skill_combo_weight_mult[0] = p120;
            d.hard_fam_skill_weight_mult[8] = p120;
            d.hard_fam_skill_combo_weight_mult[8] = p120;
            d.hard_fam_skill_weight_mult[7] = m120;
            d.hard_fam_skill_weight_mult[18] = p115;
            d.fam_tables[1].random_pair_cost_pct = 100;
            d.fam_tables[1].skills = (0..n)
                .map(|i| FamTableEntry {
                    skill_idx: 7,
                    weight: 2.0f32.powi(-10),
                    scaling: WeightScaling::None,
                    change_cost: 100 + i as i32,
                })
                .chain(std::iter::once(FamTableEntry {
                    skill_idx: 18,
                    weight: p115,
                    scaling: WeightScaling::None,
                    change_cost: 100,
                }))
                .collect();
            d.fam_tables[1].combos = vec![
                FamComboEntry {
                    skill_a: Some(0),
                    skill_b: Some(8),
                    random_pair: false,
                    weight: p120,
                    scaling: WeightScaling::None,
                    change_cost: 140,
                },
                FamComboEntry {
                    skill_a: None,
                    skill_b: None,
                    random_pair: true,
                    weight: m120,
                    scaling: WeightScaling::None,
                    change_cost: 0,
                },
            ];
            let st = make_state(&d, &[0, 8], 1, 140);
            let br = st.belief_fam_change_branches(&d, 42);
            assert_eq!(br.len(), 1, "n={n}");
            assert_eq!(br[0].2.pending_fam_rules_slice(), &[0, 8]);
        }

        // R15-02 Repro B: 512 midpoint fixed [7, 18] rows with no random_pair (and with tiny random_pair).
        let n_b = 512usize;
        let mut d_b = GameData::load_default().unwrap();
        d_b.hard_fam_skill_weight_mult = [1.0; NUM_FAM_SKILLS];
        d_b.hard_fam_skill_combo_weight_mult = [1.0; NUM_FAM_SKILLS];
        d_b.hard_fam_skill_weight_mult[0] = p120;
        d_b.hard_fam_skill_combo_weight_mult[0] = p120;
        d_b.hard_fam_skill_weight_mult[8] = p120;
        d_b.hard_fam_skill_combo_weight_mult[8] = p120;
        d_b.hard_fam_skill_weight_mult[7] = 2.0f32.powi(-118);
        d_b.hard_fam_skill_combo_weight_mult[7] = 2.0f32.powi(-119);
        d_b.hard_fam_skill_weight_mult[18] = 2.0f32.powi(-118);
        d_b.hard_fam_skill_combo_weight_mult[18] = 2.0f32.powi(-119);
        d_b.fam_tables[1].combo_base_chance = 1.0;
        d_b.fam_tables[1].random_pair_cost_pct = 100;
        d_b.fam_tables[1].skills = (0..n_b)
            .map(|i| FamTableEntry {
                skill_idx: 7,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100 + i as i32,
            })
            .chain(std::iter::once(FamTableEntry {
                skill_idx: 18,
                weight: 1.0,
                scaling: WeightScaling::None,
                change_cost: 100,
            }))
            .collect();
        d_b.fam_tables[1].combos = std::iter::once(FamComboEntry {
            skill_a: Some(0),
            skill_b: Some(8),
            random_pair: false,
            weight: p120,
            scaling: WeightScaling::None,
            change_cost: 140,
        })
        .chain((0..n_b).map(|i| FamComboEntry {
            skill_a: Some(7),
            skill_b: Some(18),
            random_pair: false,
            weight: 1.0,
            scaling: WeightScaling::None,
            change_cost: 200 + i as i32,
        }))
        .collect();
        let st_b = make_state(&d_b, &[18], 47, 100);
        let br_b = st_b.belief_fam_change_branches(&d_b, 42);
        assert_eq!(br_b.len(), n_b + 2);
        assert!(
            !br_b
                .iter()
                .any(|(_, _, s)| s.pending_fam_rules_slice() == [7, 18])
        );

        // Add a dominant ID 0 single (2^247) and tiny random_pair (2^-120) so `rand_active` is
        // true and fixed_map's drain exercises ExactRandCursor::Linear across all 512 overlapping
        // [7, 18] midpoint entries: `fixed` is `half_delta * (1 - ~2^-720)` while the exact
        // random overlap adds `~half_delta * 2^-371`, recovering all 512 entries to bit 1.
        d_b.fam_tables[1].skills.push(FamTableEntry {
            skill_idx: 0,
            weight: 2.0f32.powi(127),
            scaling: WeightScaling::None,
            change_cost: 100,
        });
        d_b.fam_tables[1].combos.push(FamComboEntry {
            skill_a: None,
            skill_b: None,
            random_pair: true,
            weight: m120,
            scaling: WeightScaling::None,
            change_cost: 0,
        });
        let br_b_rand = st_b.belief_fam_change_branches(&d_b, 42);
        assert_eq!(br_b_rand.len(), n_b * 2 + 3);
        let recovered_718: Vec<u64> = br_b_rand
            .iter()
            .filter(|(_, _, s)| s.pending_fam_rules_slice() == [7, 18])
            .map(|&(hi, _, _)| hi.to_bits())
            .collect();
        assert_eq!(recovered_718.len(), n_b);
        assert!(recovered_718.iter().all(|&b| b == 1));

        // Direct ExactRandCursor parity against brute-force BigUint across Linear, TwoPointer, and Heap.
        for (a_len, b_len) in [(1usize, 64usize), (2, 64), (4, 32)] {
            for pct in [100i32, 70, -70] {
                let raw_singles: Vec<(usize, i32, f64)> = (0..a_len)
                    .map(|i| {
                        let c = if pct > 0 {
                            (i as i32) * 10
                        } else {
                            -((i as i32) * 10 + 10)
                        };
                        (7, c, (i + 1) as f64)
                    })
                    .chain((0..b_len).map(|j| {
                        let c = if pct > 0 {
                            (j as i32) * 5
                        } else {
                            -((j as i32) * 5 + 5)
                        };
                        (18, c, (j + 1) as f64 * 0.5)
                    }))
                    .collect();
                let ctx = ExactFamContext::new(&raw_singles, &[], &[1.0], 1.0, false);
                let mut brute = std::collections::BTreeMap::<i32, BigUint>::new();
                for &(_, ca, ref wa) in ctx.single_entries.iter().filter(|e| e.0 == 7) {
                    for &(_, cb, ref wb) in ctx.single_entries.iter().filter(|e| e.0 == 18) {
                        let c = fam_random_pair_cost(ca, cb, pct);
                        brute
                            .entry(c)
                            .and_modify(|acc| acc.add_assign(&wa.mul(wb)))
                            .or_insert_with(|| wa.mul(wb));
                    }
                }
                let (&min_c, _) = brute.first_key_value().unwrap();
                let (&max_c, _) = brute.last_key_value().unwrap();
                let mut cursor: Option<ExactRandCursor> = None;
                let mut saw_heap = false;
                for target in (min_c - 3)..=(max_c + 3) {
                    let got = ctx.rand_bucket_z_with_cursor(7, 18, target, pct, &mut cursor);
                    if matches!(cursor, Some(ExactRandCursor::Heap { .. })) {
                        saw_heap = true;
                    }
                    let expected = brute.get(&target).cloned().unwrap_or_else(BigUint::zero);
                    assert_eq!(got, expected, "a={a_len} b={b_len} pct={pct} t={target}");
                }
                if (a_len, b_len) == (2, 64) {
                    assert!(saw_heap, "expected (2, 64) pct={pct} to transition to Heap");
                }
            }
        }
    }
}
