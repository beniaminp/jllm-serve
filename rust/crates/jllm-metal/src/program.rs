//! One recorded single-token decode step: the arguments of every dispatch of the step, packed as `JMCmd`s, plus the
//! *patches* that make it valid for another step.
//!
//! Port of `metal/DecodeProgram.java`. A patch is `value = base + coeff * var` applied to a parameter word (a 32-bit
//! int in the params struct) or to a buffer binding's byte offset; the variables are the step's position
//! ([`Var::Pos`]: rope / attention positions, the KV cache rows written at the position) and the token ring slots of
//! pipelined decoding ([`Var::SlotIn`], [`Var::SlotOut`]).
//!
//! `MetalKernels::step` records a program the first time a step of a given shape runs (the dispatches are appended
//! here instead of crossing to the native side one by one), runs it with one `jm_run` call, and for later steps of the
//! same shape only applies the patches and calls `jm_run` again.

use crate::device::{BufHandle, JMCmd, MetalError, Result};

/// A per-step variable a patch follows (Java `DecodeProgram.VAR_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Var {
    /// The step's position: rope / attention positions, the KV cache rows written.
    Pos = 0,
    /// Pipelined decoding: the ring slot `embed_token` reads the step's token from.
    SlotIn = 1,
    /// Pipelined decoding: the ring slot `argmax` writes the next token to.
    SlotOut = 2,
}

/// Number of variables.
pub const VARS: usize = 3;

/// What a patch rewrites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PatchKind {
    /// A parameter word (a 32-bit int of the params struct), by field index.
    Param,
    /// A buffer binding's byte offset, by binding index.
    Offset,
}

#[derive(Clone, Copy, Debug)]
struct Patch {
    cmd: usize,
    kind: PatchKind,
    index: usize,
    var: Var,
    base: i64,
    coeff: i64,
}

/// A recorded decode step.
#[derive(Default)]
pub struct DecodeProgram {
    cmds: Vec<JMCmd>,
    names: Vec<String>,
    patches: Vec<Patch>,
    /// A later step's fresh recording was compared with this one patched for it, and they were equal.
    pub verified: bool,
}

impl DecodeProgram {
    pub fn new() -> DecodeProgram {
        DecodeProgram::default()
    }

    /// The packed commands.
    pub fn commands(&self) -> &[JMCmd] {
        &self.cmds
    }

    pub fn size(&self) -> usize {
        self.cmds.len()
    }

    pub fn patches(&self) -> usize {
        self.patches.len()
    }

    pub fn kernel(&self, cmd: usize) -> &str {
        &self.names[cmd]
    }

    /// Appends one dispatch; returns its index. `group` is the concurrent encoder's independent group (0 = none).
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        name: &str,
        pipe: u32,
        bufs: &[BufHandle],
        offs: &[u64],
        params: &[u8],
        tgmem: u32,
        grid: [u32; 3],
        threads: [u32; 3],
        group: i32,
    ) -> Result<usize> {
        if bufs.len() > JMCmd::MAX_BUFS || params.len() > JMCmd::MAX_PARAMS {
            return Err(MetalError::Usage(format!(
                "{name}: {} buffers / {} parameter bytes do not fit a command",
                bufs.len(),
                params.len()
            )));
        }
        let mut c = JMCmd::zeroed();
        c.pipe = pipe as i32;
        c.nbuf = bufs.len() as i32;
        c.plen = params.len() as i32;
        c.tgmem = tgmem as i32;
        c.grid = grid.map(|v| v as i32);
        c.threads = threads.map(|v| v as i32);
        c.group = group;
        for (i, b) in bufs.iter().enumerate() {
            c.bufs[i] = b.0;
            c.offs[i] = offs[i];
        }
        c.params[..params.len()].copy_from_slice(params);
        self.cmds.push(c);
        self.names.push(name.to_string());
        Ok(self.cmds.len() - 1)
    }

    /// Field `index` of command `cmd` (a parameter word, or a binding's offset) is `base + coeff * var`.
    pub fn patch(&mut self, cmd: usize, kind: PatchKind, index: usize, var: Var, base: i64, coeff: i64) {
        self.patches.push(Patch { cmd, kind, index, var, base, coeff });
    }

    /// Rewrites every patched field for a step with the variables `vars` (`[pos, slot_in, slot_out]`).
    pub fn apply(&mut self, vars: &[i32; VARS]) {
        for p in &self.patches {
            let v = p.base + p.coeff * vars[p.var as usize] as i64;
            let c = &mut self.cmds[p.cmd];
            match p.kind {
                PatchKind::Param => c.params[4 * p.index..4 * p.index + 4].copy_from_slice(&(v as i32).to_le_bytes()),
                PatchKind::Offset => c.offs[p.index] = v as u64,
            }
        }
    }

    /// The first command whose bytes differ from `o`'s (pipeline, bindings, offsets, parameters, grid), `Some(size)`
    /// if one program is a prefix of the other, or `None` when they are the same.
    pub fn first_difference(&self, o: &DecodeProgram) -> Option<usize> {
        let m = self.cmds.len().min(o.cmds.len());
        for i in 0..m {
            if self.cmds[i].as_bytes() != o.cmds[i].as_bytes() {
                return Some(i);
            }
        }
        if self.cmds.len() == o.cmds.len() { None } else { Some(m) }
    }
}
