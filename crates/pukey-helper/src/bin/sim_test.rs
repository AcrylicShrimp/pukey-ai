use anyhow::{Result, bail};
use clap::Parser;
use pukey_engine::advisor::{AdvisorSession, LiveStateSnapshot, snapshot_from_challenge_state};
use pukey_engine::cpu_infer::CpuNet;
use pukey_engine::search::{DEFAULT_SEARCH_SIMS, run_search_cpu};
use pukey_sim::{Action, ChallengeState, GameData, Phase};
use std::path::PathBuf;
use std::time::Instant;

const MAX_DECISIONS_SAFETY: usize = 500_000;

#[derive(Parser)]
#[command(
    name = "pukey-helper-sim",
    about = "End-to-end Fair-Play Advisor verification against ChallengeState simulator"
)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value_t = 3)]
    episodes: usize,
    #[arg(long, default_value_t = 20_000)]
    seed: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.episodes == 0 {
        bail!("--episodes must be >= 1");
    }
    let data = GameData::load_default()?;
    let net = CpuNet::load_pukey(&args.model)?;

    let mut total_decisions = 0usize;
    let mut clears = 0usize;
    let mut no_deaths = 0usize;
    let mut turn80_entries = 0usize;
    let mut all_latencies_ms = Vec::new();

    for ep in 0..args.episodes {
        let ep_seed = args.seed + ep as u64;
        let mut st = ChallengeState::new(&data, ep_seed);
        let mut session = AdvisorSession::new();

        let mut seq = 0u64;
        let mut board_gen = 0u64;
        let mut was_board_phase = false;
        let mut prev_phase: Option<Phase> = None;
        let mut prev_action: Option<Action> = None;
        let mut prev_round_turn: Option<(usize, u16)> = None;
        let mut ep_decisions = 0usize;
        let mut in_turn80 = false;

        while !st.is_terminal() && ep_decisions < MAX_DECISIONS_SAFETY {
            if st.turn_in_round >= 80 {
                if !in_turn80 {
                    turn80_entries += 1;
                    in_turn80 = true;
                }
            } else {
                in_turn80 = false;
            }

            seq += 1;
            let is_board = st.is_board_phase();
            if is_board {
                let rt = (st.round, st.turn_in_round);
                let new_deal = !was_board_phase
                    || prev_round_turn != Some(rt)
                    || matches!(prev_action, Some(Action::RerollBoard))
                    || (st.phase == Phase::BoardReroll && prev_phase != Some(Phase::BoardReroll));
                if new_deal {
                    board_gen += 1;
                    prev_round_turn = Some(rt);
                }
            }
            was_board_phase = is_board;
            prev_phase = Some(st.phase);

            let snap = snapshot_from_challenge_state(&data, &st, seq, board_gen);
            let raw_json = serde_json::to_string(&snap)?;
            let snap_rt: LiveStateSnapshot = serde_json::from_str(&raw_json)?;

            let t0 = Instant::now();
            let out = session.process_snapshot(&data, &net, &snap_rt);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;

            let oracle = run_search_cpu(&data, &net, &st, DEFAULT_SEARCH_SIMS, None);

            if out.status != "ok" {
                bail!(
                    "ep={ep} (seed={ep_seed}) seq={seq} round={} phase={:?}: expected ok, got status={} msg={}",
                    st.round,
                    st.phase,
                    out.status,
                    out.message
                );
            }
            let got_action = out
                .best_action
                .as_ref()
                .map(|a| a.action)
                .ok_or_else(|| anyhow::anyhow!("missing best_action at seq={seq}"))?;
            if got_action != oracle.action {
                bail!(
                    "FAIR-PLAY PARITY MISMATCH ep={ep} (seed={ep_seed}) seq={seq} round={} turn={} phase={:?}: advisor={:?} ({got_action}) vs oracle={:?} ({})\nsnapshot={}",
                    st.round,
                    st.turn_in_round,
                    st.phase,
                    Action::from_index(got_action),
                    Action::from_index(oracle.action),
                    oracle.action,
                    raw_json
                );
            }

            all_latencies_ms.push(ms);
            ep_decisions += 1;
            total_decisions += 1;

            prev_action = Action::from_index(oracle.action);
            st.step(&data, oracle.action);
        }

        if !st.is_terminal() {
            bail!(
                "ep={ep} (seed={ep_seed}) stalled at round={} turn={}",
                st.round,
                st.turn_in_round
            );
        }

        let cleared = matches!(st.phase, Phase::Terminal { cleared: true });
        if cleared {
            clears += 1;
            if st.total_busts == 0 {
                no_deaths += 1;
            }
        }
        println!(
            "ep {ep} (seed={ep_seed}): cleared={cleared} round={} lp={}/{} busts={} decisions={ep_decisions}",
            st.round, st.lp, st.max_lp, st.total_busts
        );
    }

    if total_decisions == 0 {
        bail!("no decisions were verified");
    }

    all_latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = all_latencies_ms.iter().sum::<f64>() / all_latencies_ms.len().max(1) as f64;
    let p95_idx = ((all_latencies_ms.len() as f64) * 0.95)
        .floor()
        .min((all_latencies_ms.len().saturating_sub(1)) as f64) as usize;
    let p95_ms = all_latencies_ms.get(p95_idx).copied().unwrap_or(0.0);
    let max_ms = all_latencies_ms.last().copied().unwrap_or(0.0);

    println!(
        "SUMMARY: episodes={} clears={}/{} ({:.1}%) no_death={}/{} turn80_entries={turn80_entries} total_decisions={total_decisions} parity=100.0% latency_ms(mean={mean_ms:.2}, p95={p95_ms:.2}, max={max_ms:.2})",
        args.episodes,
        clears,
        args.episodes,
        (clears as f64) * 100.0 / args.episodes.max(1) as f64,
        no_deaths,
        args.episodes
    );
    Ok(())
}
