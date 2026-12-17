//! Port of `ContextBudget.java`: `backend.ctx=auto` (docs/10 §10.13), the context length a model gets when nobody
//! chose one, sized from the memory that is free for its KV caches.
//!
//! The pure planner is [`ContextBudget::plan`], tested without a device; [`ContextBudget::for_model`] gathers the
//! numbers (Metal working set and the device ledger, the Rust process's heap / direct-memory budgets, physical
//! memory). The formulas and log texts are Java's; see `rust/docs/20-loader-and-budget.md` for the worked example
//! and the memory-source differences of the Rust port.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::OnceLock;

use jllm_base::{Result, Settings};
use jllm_kv::KvDtype;
use jllm_model::{Architecture, Attention};

use crate::loader::{metal_open_options, ModelLoader};

/// The context of every earlier version, and the least `auto` gives a model that has room for it.
pub const FALLBACK: i32 = 4096;
/// The least `auto` ever returns (a model whose weights leave almost nothing).
pub const FLOOR: i32 = 1024;
/// Default of `backend.ctx-max`: what agents need (32k - 128k) without a runaway for 1M-token models.
pub const CAP: i32 = 131072;
/// Metal, mixture-of-experts: working-set fraction of experts that may move to the CPU to make room for the cache.
pub const MOE_SPILL: f64 = 0.10;
/// Of the physical memory, what weights and KV caches together may fill.
pub const RAM_SHARE: f64 = 0.75;
/// Of the free direct memory, what the paged CPU pool may take.
pub const DIRECT_SHARE: f64 = 0.90;
/// Default of `jllm.ctx.share` / `JLLM_CTX_SHARE`: the part of the free memory the KV caches may take.
pub const SHARE_DEFAULT: f64 = 0.6;

/// `ContextBudget.SHARE`: `jllm.ctx.share` in Java, the environment variable `JLLM_CTX_SHARE` here.
pub fn share() -> f64 {
    static SHARE: OnceLock<f64> = OnceLock::new();
    *SHARE.get_or_init(|| {
        std::env::var("JLLM_CTX_SHARE")
            .ok()
            .and_then(|v| jllm_base::javafmt::parse_double(&v))
            .unwrap_or(SHARE_DEFAULT)
    })
}

/// The decision and the numbers behind it (`ContextBudget.Plan`).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    /// Tokens of context per slot.
    pub ctx: i32,
    /// KV bytes of one position.
    pub per_token: i64,
    /// Bytes the KV caches of all slots may take.
    pub budget: i64,
    /// `max_position_embeddings`, `backend.ctx-max`, `the 4096 minimum` or `memory`.
    pub limited_by: String,
    /// The memory arithmetic, for the log.
    pub basis: String,
}

impl Plan {
    /// KV bytes of one slot at this context.
    pub fn kv_bytes(&self) -> i64 {
        self.per_token.wrapping_mul(i64::from(self.ctx))
    }

    /// The one-line log explanation (Java's `Plan.describe`).
    pub fn describe(&self) -> String {
        format!(
            "{} tokens (backend.ctx=auto: KV {} KB/token, {}; limited by {})",
            self.ctx,
            jllm_model::jfmt::f0(self.per_token as f64 / 1e3),
            self.basis,
            self.limited_by
        )
    }
}

/// The pure planner (`ContextBudget`).
pub struct ContextBudget;

impl ContextBudget {
    /// KV bytes per position of the whole model (`kv`: the cache element type); 0 for a model without a KV cache.
    pub fn bytes_per_token(arch: &Architecture, kv: KvDtype) -> i64 {
        match arch {
            Architecture::Decoder(d) => match d.attention() {
                Attention::Gqa(g) => {
                    if d.uniform_shape() {
                        2 * d.core.layers as i64 * kv.row_bytes(g.kv_dim(), g.kv_heads) as i64
                    } else {
                        Self::per_layer_kv_bytes(d, kv)
                    }
                }
                Attention::Mla(m) => {
                    let k = if kv == KvDtype::Q4 { KvDtype::Q8 } else { kv };
                    d.core.layers as i64 * k.row_bytes(m.latent_dim(), 1) as i64
                }
            },
            Architecture::Qwen3Next(q) => {
                2 * q.full_layers() as i64
                    * kv.row_bytes(q.attention.kv_dim(), q.attention.kv_heads) as i64
            }
            Architecture::Mamba(_) => 0,
            Architecture::Hybrid(h) => match &h.attention {
                None => 0,
                Some(g) => {
                    2 * h.attention_layers() as i64
                        * kv.row_bytes(g.kv_dim(), g.kv_heads) as i64
                }
            },
        }
    }

    /// KV bytes per position when every layer has its own head shape (Gemma 4).
    fn per_layer_kv_bytes(d: &jllm_model::Decoder, kv: KvDtype) -> i64 {
        let mut n = 0i64;
        for s in &d.layers {
            if let Attention::Gqa(g) = &s.attn {
                n += 2 * kv.row_bytes(g.kv_dim(), g.kv_heads) as i64;
            }
        }
        n
    }

    /// The pure decision (`ContextBudget.plan`):
    ///
    /// ```text
    /// want = min(cap, max(max_positions, 4096))
    /// fit  = per_token <= 0 ? MAX : max(0, budget) / max(1, slots) / per_token
    /// ctx  = min(want, fit), rounded down to 1024 when >= 4096, else 256, at least 1024
    /// ```
    pub fn plan(per_token: i64, max_positions: i32, cap: i32, budget: i64, slots: i32, basis: &str) -> Plan {
        let by_model = max_positions.max(FALLBACK);
        let want = cap.min(by_model);
        let mut limit = if cap < by_model {
            "backend.ctx-max"
        } else if max_positions >= FALLBACK {
            "max_position_embeddings"
        } else {
            "the 4096 minimum"
        };
        let fit = if per_token <= 0 {
            i64::MAX
        } else {
            budget.max(0) / i64::from(slots.max(1)) / per_token
        };
        let mut ctx = want;
        if fit < i64::from(want) {
            // Java's cast (int) fit; realistic budgets keep this in range
            ctx = fit.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            limit = "memory";
        }
        ctx = if ctx >= FALLBACK {
            ctx / 1024 * 1024
        } else {
            FLOOR.max(ctx / 256 * 256)
        };
        Plan {
            ctx: ctx.min(want),
            per_token,
            budget: budget.max(0),
            limited_by: limit.to_string(),
            basis: basis.to_string(),
        }
    }

    /// The plan for `arch` on the backend `s` resolves to (`ContextBudget.forModel`).
    pub fn for_model(s: &Settings, arch: &Architecture, w: &jllm_model::model_weights::ModelWeights, slots: i32, draft: bool) -> Result<Plan> {
        let kv = KvDtype::parse(s.get("backend.kv-dtype")?)?;
        let mut per = Self::bytes_per_token(arch, kv);
        if s.get_bool("backend.kv-sparse")? {
            if let Architecture::Decoder(d) = arch {
                if d.uniform_shape() {
                    if let Attention::Gqa(g) = d.attention() {
                        // sparse decode attention (docs/27): every block also keeps a min / max key summary of
                        // halves per layer and kv head
                        per += d.core.layers as i64
                            * g.kv_heads as i64
                            * 2
                            * g.head_dim as i64
                            * 2
                            / i64::from(s.get_int("backend.kv-block")?);
                    }
                }
            }
        }
        let weights = w.byte_size() as i64;
        let ram = Self::physical_memory();
        let sh = share();
        let mut budget;
        let mut basis;
        let metal = ModelLoader::resolve_backend(s)? == "metal";
        let ws = if metal {
            let opts = metal_open_options(s)?;
            jllm_metal::memory::working_set(&opts).min(i64::MAX as u64) as i64
        } else {
            0
        };
        if Self::tier_managed(s, arch, kv)? {
            // tiered KV storage (docs/26): the cache is not bounded by the GPU's share
            budget = if ram > 0 {
                (sh * (RAM_SHARE * ram as f64 - weights as f64).max(0.0)) as i64
            } else {
                i64::MAX / 4
            };
            basis = format!(
                "tiered KV storage (docs/26): physical memory {} GB - weights {} GB, {}% for the cache",
                jllm_metal::java::fixed(ram as f64 / 1e9, 1),
                jllm_metal::java::fixed(weights as f64 / 1e9, 1),
                jllm_model::jfmt::f0(100.0 * sh)
            );
            let hot = s.get_long("backend.kv-hot-mb")?.wrapping_mul(1_000_000);
            if s.get("backend.kv-stream")?.trim().eq_ignore_ascii_case("off") && hot > 0 && hot < budget {
                budget = hot;
                basis += &format!(
                    "; backend.kv-stream=off keeps it within backend.kv-hot-mb ({} GB)",
                    jllm_metal::java::fixed(hot as f64 / 1e9, 1)
                );
            }
        } else if ws > 0 {
            let others = jllm_metal::ledger::DeviceLedger::global().total().min(i64::MAX as u64) as i64;
            let reserve = (512i64 << 20).max(ws / 32);
            let moe = matches!(arch, Architecture::Decoder(d) if d.any_moe())
                || matches!(arch, Architecture::Qwen3Next(q) if q.any_moe());
            let spill = if moe && !s.get("backend.metal.cpu-moe")?.trim().eq_ignore_ascii_case("off") {
                (MOE_SPILL * ws as f64) as i64
            } else {
                0
            };
            let free = (ws - others - weights - reserve + spill).max(0);
            budget = (sh * free as f64) as i64;
            let spill_part = if spill > 0 {
                format!(
                    " + {} experts may move to the CPU",
                    jllm_metal::java::fixed(spill as f64 / 1e9, 1)
                )
            } else {
                String::new()
            };
            basis = format!(
                "Metal working set {} GB - weights {} - other models {} - reserve {}{} = {} GB free, {}% for the cache",
                jllm_metal::java::fixed(ws as f64 / 1e9, 1),
                jllm_metal::java::fixed(weights as f64 / 1e9, 1),
                jllm_metal::java::fixed(others as f64 / 1e9, 1),
                jllm_metal::java::fixed(reserve as f64 / 1e9, 1),
                spill_part,
                jllm_metal::java::fixed(free as f64 / 1e9, 1),
                jllm_model::jfmt::f0(100.0 * sh)
            );
            if ram > 0 {
                let by_ram = (sh * (RAM_SHARE * ram as f64 - weights as f64).max(0.0)) as i64;
                if by_ram < budget {
                    budget = by_ram;
                    basis += &format!(
                        "; physical memory {} GB leaves {} GB",
                        jllm_metal::java::fixed(ram as f64 / 1e9, 1),
                        jllm_metal::java::fixed(by_ram as f64 / 1e9, 1)
                    );
                }
            }
        } else if ram > 0 && Self::paged_off_heap_with_weights(s, arch, kv, Some(w), slots)? {
            // the paged KV cache (backend.kv-paged, docs/24): the CPU blocks are off the heap; only the physical
            // memory and the direct-memory limit bound the cache
            budget = (sh * (RAM_SHARE * ram as f64 - weights as f64).max(0.0)) as i64;
            basis = format!(
                "paged KV cache, off the Java heap: physical memory {} GB - weights {} GB, {}% for the cache",
                jllm_metal::java::fixed(ram as f64 / 1e9, 1),
                jllm_metal::java::fixed(weights as f64 / 1e9, 1),
                jllm_model::jfmt::f0(100.0 * sh)
            );
            let direct = (DIRECT_SHARE * Self::direct_free() as f64) as i64;
            if direct < budget {
                budget = direct;
                basis += &format!(
                    "; the JVM's direct-memory limit leaves {} GB (-XX:MaxDirectMemorySize, by default the heap size: JLLM_XMX)",
                    jllm_metal::java::fixed(direct as f64 / 1e9, 1)
                );
            }
        } else {
            let heap = Self::heap_free();
            budget = (sh * heap as f64) as i64;
            basis = format!(
                "free Java heap {} GB, {}% for the cache",
                jllm_metal::java::fixed(heap as f64 / 1e9, 1),
                jllm_model::jfmt::f0(100.0 * sh)
            );
            if ram > 0 {
                let by_ram = (sh * (RAM_SHARE * ram as f64 - weights as f64).max(0.0)) as i64;
                if by_ram < budget {
                    budget = by_ram;
                    basis += &format!(
                        "; physical memory {} GB leaves {} GB",
                        jllm_metal::java::fixed(ram as f64 / 1e9, 1),
                        jllm_metal::java::fixed(by_ram as f64 / 1e9, 1)
                    );
                }
            }
        }
        if draft {
            budget /= 2;
            basis += "; half for the draft model's cache";
        }
        if slots > 1 {
            basis += &format!("; {slots} slots");
        }
        Ok(Self::plan(per, arch.core().max_positions, s.get_int("backend.ctx-max")?, budget, slots, &basis))
    }

    /// Whether the cache is tiered (`backend.kv-tier`, docs/26) in a way that frees the context from the GPU's
    /// share: streaming is allowed, or the planner owns the budget, or a hot budget is given.
    pub fn tier_managed(s: &Settings, arch: &Architecture, kv: KvDtype) -> Result<bool> {
        if !s.get_bool("backend.kv-tier")? {
            return Ok(false);
        }
        let Architecture::Decoder(d) = arch else { return Ok(false) };
        if !d.uniform_shape() || d.attention().as_gqa().is_none() || kv == KvDtype::Q4 {
            return Ok(false);
        }
        let stream_off = s.get("backend.kv-stream")?.trim().eq_ignore_ascii_case("off");
        Ok(!stream_off || s.get_bool("backend.memory-plan")? || s.get_long("backend.kv-hot-mb")? > 0)
    }

    /// Whether this model's CPU KV cache is the paged, off-heap pool, with `backend.kv-paged` set to true: an
    /// attention model with f32 / f16 / q8.
    pub fn paged_off_heap(s: &Settings, arch: &Architecture, kv: KvDtype) -> Result<bool> {
        let off = s.get("backend.kv-paged")?.trim().eq_ignore_ascii_case("true") || s.get_bool("backend.kv-sparse")?;
        Ok(off && Self::pageable(arch, kv))
    }

    /// The same, with `auto` decided as `ModelLoader.paged` does for a model of `slots` slots, and with the mixed
    /// scheduler, which pages the cache whatever `backend.kv-paged` says (`ModelLoader.mixedWanted`).
    pub fn paged_off_heap_with_weights(
        s: &Settings,
        arch: &Architecture,
        kv: KvDtype,
        w: Option<&jllm_model::model_weights::ModelWeights>,
        slots: i32,
    ) -> Result<bool> {
        if !Self::pageable(arch, kv) {
            return Ok(false);
        }
        Ok(ModelLoader::paged(s, w, slots)? || s.get_bool("backend.kv-sparse")? || ModelLoader::mixed_wanted(s, arch)?)
    }

    fn pageable(arch: &Architecture, kv: KvDtype) -> bool {
        matches!(arch, Architecture::Decoder(d) if d.uniform_shape() && d.attention().as_gqa().is_some() && kv != KvDtype::Q4)
    }

    /// The JVM's `MaxDirectMemorySize` minus the direct memory in use. In this port the limit comes from
    /// `JLLM_DIRECT_MEMORY` (a size such as `16g`, or `default` for the heap limit; unset is the launcher's physical
    /// memory), and the slabs of a paged pool are tracked separately (none exist here yet, so in use is 0).
    pub fn direct_free() -> i64 {
        static USED: AtomicI64 = AtomicI64::new(0);
        let max = match std::env::var("JLLM_DIRECT_MEMORY") {
            Ok(v) if v.trim().eq_ignore_ascii_case("default") => heap_limit(),
            Ok(v) if !v.trim().is_empty() => parse_size(&v).unwrap_or_else(physical_memory),
            _ => {
                let p = physical_memory();
                if p > 0 { p } else { heap_limit() }
            }
        };
        Self::direct_free_with(max, USED.load(Ordering::Relaxed))
    }

    /// The pure direct-memory arithmetic: `max(0, max - used)`.
    pub fn direct_free_with(max: i64, used: i64) -> i64 {
        (max - used).max(0)
    }

    /// Free space of the heap where the flat CPU KV caches live. The Rust process has no managed heap, so the
    /// budget is `JLLM_XMX` (the launcher's default heap size, 4 GiB when unset) with nothing used yet.
    pub fn heap_free() -> i64 {
        heap_limit()
    }

    /// Physical memory of the machine (the container's limit inside one), 0 if unknown.
    pub fn physical_memory() -> i64 {
        physical_memory()
    }
}

fn heap_limit() -> i64 {
    std::env::var("JLLM_XMX")
        .ok()
        .and_then(|v| parse_size(&v))
        .unwrap_or(4i64 << 30)
}

/// `-Xmx` / `MaxDirectMemorySize` size syntax: bytes, or a number with a binary `k`, `m`, `g` or `t` suffix.
fn parse_size(s: &str) -> Option<i64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (num, mult) = match s.as_bytes().last().copied() {
        Some(b'k' | b'K') => (&s[..s.len() - 1], 1i64 << 10),
        Some(b'm' | b'M') => (&s[..s.len() - 1], 1i64 << 20),
        Some(b'g' | b'G') => (&s[..s.len() - 1], 1i64 << 30),
        Some(b't' | b'T') => (&s[..s.len() - 1], 1i64 << 40),
        Some(b'b' | b'B') => (&s[..s.len() - 1], 1),
        _ => (s, 1),
    };
    let n: i64 = num.trim().parse().ok()?;
    if n < 0 {
        return None;
    }
    Some(n.saturating_mul(mult))
}

fn physical_memory() -> i64 {
    #[cfg(target_os = "linux")]
    {
        let mut total = 0i64;
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<i64>().ok()) {
                        total = kb.saturating_mul(1024);
                    }
                    break;
                }
            }
        }
        // a container's limit (cgroup v2, then v1); "max" and the v1 unlimited value leave the physical memory
        for f in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"] {
            if let Ok(text) = std::fs::read_to_string(f) {
                if let Ok(lim) = text.trim().parse::<i64>() {
                    if lim > 0 && (total == 0 || lim < total) {
                        total = lim;
                    }
                }
            }
        }
        total
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok();
        out.filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_formulas_and_edges() {
        let per = 2 * 28 * 8 * 128 * 4; // Qwen3-0.6B at f32
        assert_eq!(per, 229_376);
        let gb = 1_000_000_000i64;
        let roomy = ContextBudget::plan(per, 40960, 131072, 12 * gb, 1, "test");
        assert_eq!(roomy.ctx, 40960);
        assert_eq!(roomy.limited_by, "max_position_embeddings");
        let tight = ContextBudget::plan(per, 40960, 131072, 2 * gb, 1, "test");
        assert_eq!(tight.ctx, 8192);
        assert_eq!(tight.limited_by, "memory");
        let two = ContextBudget::plan(per, 40960, 131072, 2 * gb, 2, "test");
        assert_eq!(two.ctx, 4096);
        let starved = ContextBudget::plan(per, 40960, 131072, 100_000_000, 1, "test");
        assert_eq!(starved.ctx, FLOOR);
        let none = ContextBudget::plan(per, 40960, 131072, -5, 1, "test");
        assert_eq!(none.ctx, FLOOR);
        let tiny = ContextBudget::plan(per / 100, 128, 131072, 12 * gb, 1, "test");
        assert_eq!(tiny.ctx, FALLBACK);
        assert_eq!(tiny.limited_by, "the 4096 minimum");
        let huge = ContextBudget::plan(per, 262144, 131072, 100 * gb, 1, "test");
        assert_eq!(huge.ctx, 131072);
        assert_eq!(huge.limited_by, "backend.ctx-max");
        let capped = ContextBudget::plan(per, 262144, 32768, 100 * gb, 1, "test");
        assert_eq!(capped.ctx, 32768);
        let state = ContextBudget::plan(0, 0, 131072, 0, 1, "test");
        assert_eq!(state.ctx, FALLBACK);
        let odd = ContextBudget::plan(per, 40960, 131072, 3_000_000_000, 1, "test");
        assert!(odd.ctx % 1024 == 0 && i64::from(odd.ctx) * per <= 3_000_000_000);
        assert_eq!(odd.ctx, 12288);
        assert_eq!(roomy.kv_bytes(), per * 40960);
        assert_eq!(
            roomy.describe(),
            "40960 tokens (backend.ctx=auto: KV 229 KB/token, test; limited by max_position_embeddings)"
        );
    }

    #[test]
    fn size_parser_and_direct_free_formula() {
        assert_eq!(parse_size("4g"), Some(4i64 << 30));
        assert_eq!(parse_size("8192m"), Some(8192i64 << 20));
        assert_eq!(parse_size("64K"), Some(64 * 1024));
        assert_eq!(parse_size("123"), Some(123));
        assert_eq!(parse_size("x"), None);
        assert_eq!(ContextBudget::direct_free_with(1000, 100), 900);
        assert_eq!(ContextBudget::direct_free_with(1000, 1500), 0);
        assert!(ContextBudget::direct_free() >= 0);
        assert!(ContextBudget::heap_free() > 0);
    }
}
