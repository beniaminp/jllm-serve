//! Best-effort CPU pinning of the thread pool (`JLLM_CPU_PIN` / `jllm --cpu-pin`).
//!
//! The pool has `threads - 1` workers plus the calling thread (which takes part in every job), so pinning maps slot 0
//! to the caller and slot `i + 1` to worker `i`. On Linux this calls `sched_setaffinity` (a hard affinity mask over
//! the given CPUs or over the CPUs this process is allowed to run on for `auto`). macOS has no public CPU-pinning
//! API; there `thread_policy_set(THREAD_AFFINITY_POLICY)` only sets an affinity tag (a scheduler locality hint), so
//! the call is made as a best-effort hint and the summary says so. Other Unix platforms are a no-op.
//!
//! The setting is a process-wide [`configure`] call (the CLI parses `--cpu-pin` and `JLLM_CPU_PIN`), consulted when
//! [`crate::pool::ThreadPool`] starts its threads; the default is off and costs one atomic load per pool creation.
//!
//! Spec syntax: `off`, `auto` (allowed CPUs on Linux, `0..N` labels on macOS) or a list of CPU numbers / ranges, e.g.
//! `0,2,4-7`. Pinning maps slot `s` to `cpus[s % cpus.len()]`.
//!
//! SAFETY: the only `unsafe` is the two platform calls (`sched_setaffinity`, `thread_policy_set` /
//! `mach_thread_self` / `mach_port_deallocate`) in `apply_to_current`, each with the invariant stated at the call.

use std::sync::Mutex;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PinSpec {
    Off,
    Auto,
    List(Vec<usize>),
}

impl PinSpec {
    pub fn is_off(&self) -> bool {
        matches!(self, PinSpec::Off)
    }
}

/// Parses `off`, `auto` or `0,2,4-7` (CPU indexes and inclusive ranges).
pub fn parse_spec(s: &str) -> Result<PinSpec, String> {
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("off") {
        return Ok(PinSpec::Off);
    }
    if t.eq_ignore_ascii_case("auto") {
        return Ok(PinSpec::Auto);
    }
    let mut cpus = Vec::new();
    for part in t.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(format!("empty CPU entry in '{s}'"));
        }
        let (a, b) = match p.split_once('-') {
            Some((a, b)) => (a.trim(), Some(b.trim())),
            None => (p, None),
        };
        let parse = |v: &str| -> Result<usize, String> {
            v.parse::<usize>()
                .map_err(|_| format!("bad CPU number '{v}' in '{s}'"))
                .and_then(|n| if n < 1024 { Ok(n) } else { Err(format!("CPU number {n} in '{s}' is above 1023")) })
        };
        let lo = parse(a)?;
        match b {
            None => cpus.push(lo),
            Some(b) => {
                let hi = parse(b)?;
                if hi < lo {
                    return Err(format!("CPU range '{p}' in '{s}' is descending"));
                }
                cpus.extend(lo..=hi);
            }
        }
    }
    if cpus.is_empty() {
        return Err(format!("no CPUs in '{s}'"));
    }
    Ok(PinSpec::List(cpus))
}

/// The CPUs this process may run on (Linux `Cpus_allowed_list`), or `0..available_parallelism` elsewhere / on error.
pub fn allowed_cpus() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
                if let Ok(PinSpec::List(v)) = parse_spec(rest.trim()) {
                    return v;
                }
            }
        }
    }
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    (0..n).collect()
}

struct State {
    spec: PinSpec,
    cpus: Vec<usize>,
}

impl State {
    const fn off() -> State {
        State { spec: PinSpec::Off, cpus: Vec::new() }
    }
}

static STATE: Mutex<State> = Mutex::new(State::off());

/// A resolved pinning configuration, for the startup log line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PinSummary {
    pub spec: PinSpec,
    pub cpus: Vec<usize>,
    /// True when the platform applies a real affinity mask (Linux); false for macOS's best-effort hint / no-op.
    pub hard: bool,
}

impl std::fmt::Display for PinSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if matches!(self.spec, PinSpec::Off) {
            return f.write_str("off");
        }
        let mode = if self.hard {
            "hard affinity"
        } else if cfg!(target_os = "macos") {
            "best effort: macOS has no CPU pinning, affinity tags only"
        } else {
            "best effort: no-op on this platform"
        };
        write!(
            f,
            "on ({}; {}; {} cpu{})",
            match &self.spec {
                PinSpec::Off => "off",
                PinSpec::Auto => "auto",
                PinSpec::List(_) => "list",
            },
            mode,
            self.cpus.len(),
            if self.cpus.len() == 1 { "" } else { "s" }
        )?;
        if !self.cpus.is_empty() {
            let shown: Vec<String> = self.cpus.iter().take(16).map(|c| c.to_string()).collect();
            write!(f, " [{}", shown.join(","))?;
            if self.cpus.len() > 16 {
                write!(f, ",...")?;
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}

/// Configures process-wide pinning of pool threads. `off` disables it. The caller thread is pinned when the next
/// [`crate::pool::ThreadPool`] is created (or by [`apply_current`] directly).
pub fn configure(spec: &str) -> Result<PinSummary, String> {
    let parsed = parse_spec(spec)?;
    let cpus = match &parsed {
        PinSpec::Off => Vec::new(),
        PinSpec::Auto => allowed_cpus(),
        PinSpec::List(v) => v.clone(),
    };
    let hard = cfg!(target_os = "linux");
    let summary = PinSummary { spec: parsed.clone(), cpus: cpus.clone(), hard };
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    *st = State { spec: parsed, cpus };
    Ok(summary)
}

/// Whether pinning is configured (other than `off`).
pub fn enabled() -> bool {
    let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    !st.spec.is_off()
}

/// Applies this process's pinning to the current thread as pool slot `slot` (0 = caller, worker `i` = `i + 1`).
/// Returns true if a hard affinity mask was applied; false when off, out of range on this platform or best-effort only.
pub fn apply_current(slot: usize) -> bool {
    let (spec, cpus) = {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if st.spec.is_off() || st.cpus.is_empty() {
            return false;
        }
        (st.spec.clone(), st.cpus.clone())
    };
    let _ = spec;
    let cpu = cpus[slot % cpus.len()];
    apply_to_current(cpu)
}

#[cfg(target_os = "linux")]
fn apply_to_current(cpu: usize) -> bool {
    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u8) -> i32;
    }
    if cpu >= 1024 {
        return false;
    }
    let mut mask = [0u8; 128]; // CPU_SETSIZE / 8 on Linux (glibc cpu_set_t is 128 bytes)
    mask[cpu / 8] |= 1u8 << (cpu % 8);
    // SAFETY: `mask` is a valid 128-byte CPU set with bit `cpu` set, and pid 0 means the calling thread; the
    // syscall only reads `mask.len()` bytes.
    unsafe { sched_setaffinity(0, mask.len(), mask.as_ptr()) == 0 }
}

#[cfg(target_os = "macos")]
fn apply_to_current(cpu: usize) -> bool {
    // mach/thread_policy.h: THREAD_AFFINITY_POLICY = 4, THREAD_AFFINITY_POLICY_COUNT = 1.
    const THREAD_AFFINITY_POLICY: u32 = 4;
    const THREAD_AFFINITY_POLICY_COUNT: u32 = 1;
    #[repr(C)]
    struct ThreadAffinityPolicy {
        affinity_tag: i32,
    }
    unsafe extern "C" {
        fn mach_thread_self() -> u32;
        fn mach_port_deallocate(task: u32, name: u32) -> i32;
        static mach_task_self_: u32;
        fn thread_policy_set(thread: u32, flavor: u32, policy: *const i32, count: u32) -> i32;
    }
    let policy = ThreadAffinityPolicy { affinity_tag: (cpu.min(i32::MAX as usize - 1) as i32) + 1 };
    // SAFETY: `mach_thread_self` returns a send right for the calling thread; `thread_policy_set` reads one
    // `thread_affinity_policy_data_t` (one int32) from `policy`; the port is released after the call. On macOS this
    // is a scheduling hint (no hard CPU affinity API exists), so a failure is reported as false.
    unsafe {
        let port = mach_thread_self();
        let rc = thread_policy_set(
            port,
            THREAD_AFFINITY_POLICY,
            &policy.affinity_tag as *const i32,
            THREAD_AFFINITY_POLICY_COUNT,
        );
        let _ = mach_port_deallocate(mach_task_self_, port);
        rc == 0
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn apply_to_current(_cpu: usize) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_off_auto_lists_and_ranges() {
        assert_eq!(parse_spec("").unwrap(), PinSpec::Off);
        assert_eq!(parse_spec(" off ").unwrap(), PinSpec::Off);
        assert_eq!(parse_spec("AUTO").unwrap(), PinSpec::Auto);
        assert_eq!(parse_spec("0").unwrap(), PinSpec::List(vec![0]));
        assert_eq!(parse_spec("0,2,4-7").unwrap(), PinSpec::List(vec![0, 2, 4, 5, 6, 7]));
        assert_eq!(parse_spec(" 1 - 3 ").unwrap(), PinSpec::List(vec![1, 2, 3]));
        assert!(parse_spec("x").is_err());
        assert!(parse_spec("3-1").is_err());
        assert!(parse_spec("1,,2").is_err());
        assert!(parse_spec("2000").is_err());
    }

    #[test]
    fn off_is_the_default_and_does_not_pin() {
        let _ = configure("off").unwrap();
        assert!(!enabled());
        assert!(!apply_current(0));
    }

    #[test]
    fn allowed_cpus_are_non_empty() {
        assert!(!allowed_cpus().is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_affinity_hint_is_best_effort_and_safe() {
        // Call the platform helper directly on a fresh thread so the global configuration is not touched in parallel
        // with the other tests.
        let h = std::thread::spawn(|| {
            let _ = apply_to_current(0);
        });
        h.join().unwrap();
    }
}
