//! Port of `src/test/java/org/robomiri/jllm/metal/MemoryPlannerTest.java`: the same inputs and the same assertions
//! (no model, no GPU).

use jllm_metal::expert_placement::Costs;
use jllm_metal::planner::{self, Hysteresis, Inputs, Mode, Plan, STAGE_BYTES_PER_US};

const GB: i64 = 1_000_000_000;

/// 48 MoE layers of 128 experts (top 8), 3.1 MB per expert: 19 GB of experts, the test's model.
fn inputs(budget: i64, fixed: i64, kv_positions: i64, can_stream: bool, typical: i64) -> Inputs {
    let layers = 48;
    Inputs {
        budget,
        fixed,
        expert_bytes: vec![3_100_000; layers],
        experts: vec![128; layers],
        top_k: vec![8; layers],
        usage: None,
        kv_per_position: 98_304,
        kv_positions,
        can_stream,
        window_bytes: 2 * 2 * 32768 * 1024,
        layers: layers as i32,
        typical_positions: typical,
        stage_bytes_per_us: STAGE_BYTES_PER_US,
    }
}

fn cold_experts(p: &Plan) -> usize {
    p.cold.iter().flatten().map(|row| row.iter().filter(|c| **c).count()).sum()
}

fn plan(i: &Inputs) -> Plan {
    planner::plan(i, &Costs::default())
}

#[test]
fn a_model_that_fits_moves_nothing() {
    let fits = plan(&inputs(30 * GB, 2 * GB, 8192, true, 8192));
    assert!(fits.mode == Mode::Resident && cold_experts(&fits) == 0 && fits.fits, "{}", fits.why);
}

#[test]
fn as_the_context_grows_experts_leave_the_gpu_and_the_kv_stays_resident() {
    let mut last = 0usize;
    let mut monotone = true;
    for pos in [4096i64, 16384, 65536, 131072] {
        let p = plan(&inputs(22 * GB, 2 * GB, pos, false, pos));
        let c = cold_experts(&p);
        monotone &= c >= last && p.mode == Mode::Resident;
        last = c;
        eprintln!("     {pos:6} positions of KV ({:.1} GB): {c} experts of {} on the CPU, fits {}, cost {:.0} us", (pos * 98_304) as f64 / 1e9, 48 * 128, p.fits, p.cost_us());
    }
    assert!(monotone, "as the context grows, experts leave the GPU one after the other and the KV stays resident");
}

#[test]
fn a_million_positions_need_streaming() {
    let huge = plan(&inputs(22 * GB, 2 * GB, 1_000_000, true, 1_000_000));
    let no_stream = plan(&inputs(22 * GB, 2 * GB, 1_000_000, false, 1_000_000));
    assert!(huge.mode == Mode::Streamed && huge.fits && !no_stream.fits, "1M positions (98 GB): {}", huge.why);
}

#[test]
fn allowing_streaming_is_never_more_expensive() {
    let mid = plan(&inputs(22 * GB, 2 * GB, 40000, true, 40000));
    let mid_res = plan(&inputs(22 * GB, 2 * GB, 40000, false, 40000));
    assert!(mid.cost_us() <= mid_res.cost_us() + 1e-6);
}

#[test]
fn usage_statistics_keep_the_hot_experts_and_lower_the_cost() {
    // 16 hot experts take almost every pick
    let usage: Vec<Option<Vec<i64>>> = (0..48).map(|_| Some((0..128).map(|e| if e < 16 { 100_000 } else { 10 }).collect())).collect();
    let base = inputs(22 * GB, 2 * GB, 60000, false, 60000);
    let with_usage = Inputs { usage: Some(usage), ..base.clone() };
    let uni = plan(&base);
    let skew = plan(&with_usage);
    let hot_kept = skew.cold.iter().flatten().all(|row| row[..16].iter().all(|c| !c));
    assert!(
        hot_kept && skew.expert_cost_us < uni.expert_cost_us,
        "with usage statistics the hot experts stay on the GPU and the cost falls ({:.0} -> {:.0} us)",
        uni.expert_cost_us,
        skew.expert_cost_us
    );
}

#[test]
fn hysteresis() {
    let mut h = Hysteresis::new(0.2, 60_000_000_000);
    let t = 0i64;
    assert!(!h.accept(true, 100.0, 95.0, t), "a 5 % gain does not move anything");
    assert!(h.accept(true, 100.0, 70.0, t), "a 30 % gain does (the first change needs no wait)");
    assert!(!h.accept(true, 100.0, 50.0, t + 1_000_000_000), "a second change within the minimum interval waits");
    assert!(h.accept(true, 100.0, 50.0, t + 61_000_000_000), "and happens after it");
    assert!(h.accept(false, 100.0, 99.0, t + 62_000_000_000), "a plan that no longer fits is replaced at once");
    // flapping inputs (KV demand oscillating around a threshold) produce few changes
    let mut g = Hysteresis::new(0.2, 60_000_000_000);
    let mut changes = 0;
    let mut cost = 100.0f64;
    for i in 0..1000i64 {
        let next = cost * if i % 2 == 0 { 0.9 } else { 1.1 }; // +-10 %: inside the dead band
        if g.accept(true, cost, next, i * 1_000_000_000) {
            changes += 1;
            cost = next;
        }
    }
    assert_eq!(changes, 0, "demand flapping by 10 % causes no re-plan ({changes} changes in 1000 checks)");
}

#[test]
fn cap_growth_is_geometric_with_headroom_and_bounded() {
    assert_eq!(planner::next_cap(1000, 500, 100_000, 0.85, 1.5), 1000, "no growth below the high-water fraction");
    assert_eq!(planner::next_cap(1000, 900, 100_000, 0.85, 1.5), 1500, "growth by half at 85 % committed");
    assert_eq!(planner::next_cap(1000, 1000, 1200, 0.85, 1.5), 1200, "bounded by the full pool");
    assert_eq!(planner::next_cap(1200, 1200, 1200, 0.85, 1.5), 1200, "no growth once full");
}

#[test]
fn the_load_log_describes_the_plan() {
    let i = inputs(22 * GB, 2 * GB, 60000, false, 60000);
    let p = plan(&i);
    let lines = planner::describe(&i, &p);
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("budget 22.0 GB: fixed 2.0 GB, experts 19.0 GB"), "{}", lines[0]);
    assert!(lines[0].ends_with("KV 5.9 GB on the GPU (resident)"), "{}", lines[0]);
}
