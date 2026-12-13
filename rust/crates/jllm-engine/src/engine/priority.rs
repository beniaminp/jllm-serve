//! Port of `engine/Priority.java`: how urgent a request is (docs/10 §10.14).
//!
//! Java keeps the priority of the request a thread serves in a `ThreadLocal` that `BatchGroup` and the mixed scheduler read
//! deep inside a forward pass. Rust keeps that, on purpose and scoped: [`enter`] returns a guard that restores the previous
//! value, and `Engine::generate_choices` enters the request's `Decoding::priority` for the duration of the generation.
//! Code that is handed the priority explicitly (`SlotPool::pick`, `Admission::acquire`) takes it as a parameter instead.
#![forbid(unsafe_code)]

use super::error::{EngineError, Result};
use std::cell::Cell;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub enum Priority {
    /// A person waits for the answer (the default).
    #[default]
    Interactive,
    /// A subagent or a batch job.
    Background,
}

thread_local! {
    static CURRENT: Cell<Option<Priority>> = const { Cell::new(None) };
}

impl Priority {
    /// Java `ordinal()`: the queue class (0 = interactive, 1 = background).
    pub fn rank(self) -> i32 {
        match self {
            Priority::Interactive => 0,
            Priority::Background => 1,
        }
    }

    /// The priority of the request this thread is serving; interactive outside of one.
    pub fn current() -> Priority {
        CURRENT.with(|c| c.get()).unwrap_or_default()
    }

    /// `parse`: case-insensitive; `None` or blank = interactive.
    pub fn parse(s: Option<&str>) -> Result<Priority> {
        let Some(s) = s else { return Ok(Priority::Interactive) };
        if s.trim().is_empty() {
            return Ok(Priority::Interactive);
        }
        match s.trim().to_lowercase().as_str() {
            "interactive" => Ok(Priority::Interactive),
            "background" => Ok(Priority::Background),
            _ => Err(EngineError::invalid(format!("priority must be 'interactive' or 'background', got '{s}'"))),
        }
    }
}

/// Restores the previous priority when dropped.
#[must_use = "the priority is restored when the scope is dropped"]
pub struct Scope {
    before: Option<Priority>,
}

/// Makes `p` the calling thread's priority until the returned scope is dropped.
pub fn enter(p: Priority) -> Scope {
    let before = CURRENT.with(|c| c.replace(Some(p)));
    Scope { before }
}

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.before));
    }
}
