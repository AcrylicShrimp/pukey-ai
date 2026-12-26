use crate::data::NUM_ACTIVE_TRICKS;

pub const NUM_CARD_TYPES: usize = NUM_ACTIVE_TRICKS + 5;
pub const NUM_ACTIONS: usize = 48;

/// Card categories carried in player's hand. `BuffDebuff` variants (`DemonsLiver`, `BadBuzz`)
/// occupy hand slots and auto-expire after 2 turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RawCardKind")]
pub enum CardKind {
    /// Active trick index `0..10` (`SkillItemID 1..=10`).
    Active(u8),
    /// `Demon's Liver` level `1..=4` (`SkillItemID 101..=104`), `-1..-4` alcohol offset.
    DemonsLiver(u8),
    /// `Bad Buzz` (`SkillItemID 201..=204`), `+1` alcohol offset.
    /// In Ver.1.0.2 Challenge Mode, `FAM_HANGOVER` spawns only Lv.1 (`201`); Lv.2–4 (`202..=204`)
    /// are unreachable via normal gameplay, so `CardKind` intentionally collapses `BadBuzz` and
    /// `DiscardCardType` groups by kind to preserve the fixed `NUM_ACTIONS = 48` action space.
    BadBuzz,
}

#[derive(serde::Deserialize)]
#[serde(rename = "CardKind")]
enum RawCardKind {
    Active(u8),
    DemonsLiver(u8),
    BadBuzz,
}

impl TryFrom<RawCardKind> for CardKind {
    type Error = String;

    fn try_from(raw: RawCardKind) -> Result<Self, Self::Error> {
        let card = match raw {
            RawCardKind::Active(idx) => Self::Active(idx),
            RawCardKind::DemonsLiver(lvl) => Self::DemonsLiver(lvl),
            RawCardKind::BadBuzz => Self::BadBuzz,
        };
        card.validate()?;
        Ok(card)
    }
}

impl CardKind {
    #[inline]
    pub fn is_valid(self) -> bool {
        self.validate().is_ok()
    }

    pub fn validate(self) -> Result<(), String> {
        match self {
            Self::Active(idx) if (idx as usize) < NUM_ACTIVE_TRICKS => Ok(()),
            Self::Active(idx) => Err(format!(
                "invalid Active card index {idx} (expected 0..{NUM_ACTIVE_TRICKS})"
            )),
            Self::DemonsLiver(lvl) if (1..=4).contains(&lvl) => Ok(()),
            Self::DemonsLiver(lvl) => {
                Err(format!("invalid DemonsLiver level {lvl} (expected 1..=4)"))
            }
            Self::BadBuzz => Ok(()),
        }
    }

    pub fn type_index(self) -> usize {
        match self {
            Self::Active(idx) => idx as usize,
            Self::DemonsLiver(lvl) => NUM_ACTIVE_TRICKS + (lvl as usize - 1),
            Self::BadBuzz => NUM_ACTIVE_TRICKS + 4,
        }
    }

    pub fn from_type_index(idx: usize) -> Option<Self> {
        if idx < NUM_ACTIVE_TRICKS {
            Some(Self::Active(idx as u8))
        } else if idx < NUM_ACTIVE_TRICKS + 4 {
            Some(Self::DemonsLiver((idx - NUM_ACTIVE_TRICKS + 1) as u8))
        } else if idx == NUM_ACTIVE_TRICKS + 4 {
            Some(Self::BadBuzz)
        } else {
            None
        }
    }

    pub fn alcohol_offset(self) -> i32 {
        match self {
            Self::Active(_) => 0,
            Self::DemonsLiver(lvl) => -(lvl as i32),
            Self::BadBuzz => 1,
        }
    }
}

/// Semantic fixed-index action space across all Challenge Mode decision phases.
/// Intentionally excludes tip-based round skipping (`ChallengeSkipOptions`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    AcceptBoard,
    RerollBoard,
    EndTrickPhase,
    UseDoubleFist,
    UseCoolOff,
    UseBellOfConfusion,
    UseDoping,
    UsePukeyKiss,
    UseResettingShot,
    UseCheck(usize),
    UseDemonsBlessing(usize),
    UseBreakthrough(usize),
    UseHeavenOrHell { slot: usize, want_hell: bool },
    SelectGlass(usize),
    DiscardCardType(CardKind),
    AcceptFamRule,
    ChangeFamRule,
    BuySoulOffer(usize),
    LeaveSoulShop,
}

impl Action {
    pub fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::AcceptBoard),
            1 => Some(Self::RerollBoard),
            2 => Some(Self::EndTrickPhase),
            3 => Some(Self::UseDoubleFist),
            4 => Some(Self::UseCoolOff),
            5 => Some(Self::UseBellOfConfusion),
            6 => Some(Self::UseDoping),
            7 => Some(Self::UsePukeyKiss),
            8 => Some(Self::UseResettingShot),
            9..=11 => Some(Self::UseCheck(idx - 9)),
            12..=14 => Some(Self::UseDemonsBlessing(idx - 12)),
            15..=17 => Some(Self::UseBreakthrough(idx - 15)),
            18..=20 => Some(Self::UseHeavenOrHell {
                slot: idx - 18,
                want_hell: false,
            }),
            21..=23 => Some(Self::UseHeavenOrHell {
                slot: idx - 21,
                want_hell: true,
            }),
            24..=26 => Some(Self::SelectGlass(idx - 24)),
            27..=41 => CardKind::from_type_index(idx - 27).map(Self::DiscardCardType),
            42 => Some(Self::AcceptFamRule),
            43 => Some(Self::ChangeFamRule),
            44..=46 => Some(Self::BuySoulOffer(idx - 44)),
            47 => Some(Self::LeaveSoulShop),
            _ => None,
        }
    }

    pub fn to_index(self) -> usize {
        match self {
            Self::AcceptBoard => 0,
            Self::RerollBoard => 1,
            Self::EndTrickPhase => 2,
            Self::UseDoubleFist => 3,
            Self::UseCoolOff => 4,
            Self::UseBellOfConfusion => 5,
            Self::UseDoping => 6,
            Self::UsePukeyKiss => 7,
            Self::UseResettingShot => 8,
            Self::UseCheck(s) => 9 + s,
            Self::UseDemonsBlessing(s) => 12 + s,
            Self::UseBreakthrough(s) => 15 + s,
            Self::UseHeavenOrHell { slot, want_hell } => {
                if want_hell {
                    21 + slot
                } else {
                    18 + slot
                }
            }
            Self::SelectGlass(s) => 24 + s,
            Self::DiscardCardType(kind) => 27 + kind.type_index(),
            Self::AcceptFamRule => 42,
            Self::ChangeFamRule => 43,
            Self::BuySoulOffer(s) => 44 + s,
            Self::LeaveSoulShop => 47,
        }
    }
}
