//! Port of `src/test/java/org/robomiri/jllm/metal/ExpertPlacementCheck.java`: `ExpertPlacement::plan` on small cases
//! with known answers and on random usage (its invariants). The random cases come from `java.util.Random(3)`, so the
//! inputs are the Java test's inputs.

use jllm_metal::expert_placement::{Costs, cost, plan, shares};
use jllm_metal::java::JavaRandom;

fn cold(row: &Option<Vec<bool>>) -> usize {
    row.as_ref().map_or(0, |r| r.iter().filter(|b| **b).count())
}

/// The failed checks, as the Java `run()` returns them.
fn run() -> Vec<String> {
    let mut bad = Vec::new();
    let c = Costs::default();
    let eb = [0i64, 100, 100, 100, 100]; // layer 0 dense
    let ex = [0i32, 8, 8, 8, 8];
    let top = [0i32, 2, 2, 2, 2];

    let none = plan(&c, 0, &eb, &ex, &top, None);
    for (l, row) in none.iter().enumerate().skip(1) {
        if cold(row) != 0 {
            bad.push(format!("need 0 moved experts of layer {l}"));
        }
    }
    if none[0].is_some() {
        bad.push("a dense layer got a placement".into());
    }

    // no statistics: uniform, so one layer is filled before another is opened (whole layers, fewest round trips)
    let u = plan(&c, 250, &eb, &ex, &top, None);
    let touched = (1..5).filter(|&l| cold(&u[l]) > 0).count();
    let moved: usize = (1..5).map(|l| cold(&u[l])).sum();
    if touched != 1 || moved != 8 {
        bad.push(format!("uniform, 250 bytes: expected one whole layer, got {moved} experts in {touched} layers"));
    }
    let u2 = plan(&c, 1000, &eb, &ex, &top, None);
    let full = (1..5).filter(|&l| cold(&u2[l]) == 8).count();
    let moved: usize = (1..5).map(|l| cold(&u2[l])).sum();
    if full != 2 || moved != 16 {
        bad.push(format!("uniform, 1000 bytes: expected two whole layers, got {full} whole, {moved} experts"));
    }
    // statistics for some layers only: the ones without are moved whole or not at all
    let mut partial: Vec<Option<Vec<i64>>> = vec![None; 5];
    partial[2] = Some(vec![0, 0, 0, 900, 900, 900, 900, 900]);
    let pp = plan(&c, 250, &eb, &ex, &top, Some(&partial));
    for l in [1usize, 3, 4] {
        if cold(&pp[l]) != 0 && cold(&pp[l]) != 8 {
            bad.push(format!("a layer without statistics was split: layer {l} has {} of 8 on the CPU", cold(&pp[l])));
        }
    }

    // skewed: layer 1's experts 6 and 7 are never picked, the other layers are uniform -> those two go
    let mut counts: Vec<Option<Vec<i64>>> = vec![None; 5];
    counts[1] = Some(vec![1000, 1000, 1000, 1000, 1000, 1000, 0, 0]);
    for slot in counts.iter_mut().take(5).skip(2) {
        *slot = Some(vec![100; 8]);
    }
    let s = plan(&c, 200, &eb, &ex, &top, Some(&counts));
    if !s[1].as_ref().unwrap()[6] || !s[1].as_ref().unwrap()[7] || cold(&s[1]) != 2 || cold(&s[2]) + cold(&s[3]) + cold(&s[4]) != 0 {
        bad.push("skewed: expected experts 6 and 7 of layer 1 only".into());
    }

    // random usage: frees at least what is asked (or everything), and within a layer only the least used go
    let mut r = JavaRandom::new(3);
    for trial in 0..200 {
        let layers = 1 + r.next_int_bound(6) as usize;
        let mut b = vec![0i64; layers];
        let mut e = vec![0i32; layers];
        let mut k = vec![0i32; layers];
        let mut cnt: Vec<Option<Vec<i64>>> = vec![None; layers];
        let mut total: i64 = 0;
        for l in 0..layers {
            if r.next_int_bound(5) == 0 {
                continue; // dense
            }
            e[l] = 2 + r.next_int_bound(30);
            k[l] = 1 + r.next_int_bound(e[l]);
            b[l] = 1 + r.next_int_bound(1000) as i64;
            total += b[l] * e[l] as i64;
            if r.next_boolean() {
                cnt[l] = Some((0..e[l]).map(|_| if r.next_int_bound(3) == 0 { 0 } else { r.next_int_bound(100_000) as i64 }).collect());
            }
        }
        let need = (r.next_double() * 1.2 * total as f64) as i64;
        let p = plan(&c, need, &b, &e, &k, Some(&cnt));
        let mut freed: i64 = 0;
        for l in 0..layers {
            if b[l] == 0 {
                continue;
            }
            let row = p[l].as_ref().expect("planned layer has a row");
            for i in 0..e[l] as usize {
                if row[i] {
                    freed += b[l];
                }
                if let Some(cl) = &cnt[l] {
                    for j in 0..e[l] as usize {
                        if row[i] && !row[j] && cl[i] > cl[j] {
                            bad.push(format!(
                                "trial {trial}: layer {l} moved expert {i} ({} picks) but kept {j} ({})",
                                cl[i], cl[j]
                            ));
                        }
                    }
                }
            }
        }
        for l in 0..layers {
            if b[l] > 0 && cnt[l].is_none() {
                let n = cold(&p[l]);
                if n != 0 && n != e[l] as usize {
                    bad.push(format!("trial {trial}: layer {l} without statistics split {n} of {}", e[l]));
                }
            }
        }
        if freed < need.min(total) {
            bad.push(format!("trial {trial}: freed {freed} of {need} needed"));
        }
        // the planner's cost of its own placement is finite and not negative
        let cs = cost(&c, &p, &b, &e, &k, Some(&cnt));
        if !(cs >= 0.0 && cs.is_finite()) {
            bad.push(format!("trial {trial}: cost {cs}"));
        }
    }
    bad
}

#[test]
fn expert_placement_check() {
    let bad = run();
    assert!(bad.is_empty(), "{} failed checks:\n{}", bad.len(), bad.join("\n"));
}

#[test]
fn shares_are_count_plus_one_over_the_total() {
    let p = shares(Some(&[5, 0, 7]), 3);
    assert!((p[0] - 6.0 / 15.0).abs() < 1e-15 && (p[1] - 1.0 / 15.0).abs() < 1e-15 && (p[2] - 8.0 / 15.0).abs() < 1e-15);
    // without counts, or with one of another length, the shares are uniform
    assert_eq!(shares(None, 4), vec![0.25; 4]);
    assert_eq!(shares(Some(&[1, 2]), 3), vec![1.0 / 3.0; 3]);
}
