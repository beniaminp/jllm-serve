//! Port of `web/chat/ReasoningSplitter.java`: separates a reasoning model's leading `<think>...</think>` block from
//! the answer as text streams, holding back text that may be the start of a tag. Only a block at the very start of
//! the answer (after leading whitespace) counts.
#![forbid(unsafe_code)]

use super::chat_support::{is_java_whitespace, strip_java, strip_leading_java, strip_trailing_java};
use jllm_engine::engine::Engine;

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Which channel a piece belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    Reasoning,
    Content,
}

/// A non-empty piece emitted by the splitter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub kind: PartKind,
    pub text: String,
}

/// The streaming splitter (`new ReasoningSplitter(reasoning, content, startsInThink)` without the callbacks; the
/// caller emits each returned piece in order, which is exactly the order Java's `drain` invokes its sinks).
#[derive(Clone, Debug)]
pub struct ReasoningSplitter {
    pending: String,
    state: u8, // 0 = before anything, 1 = inside the block, 2 = answer
    answer_started: bool,
}

impl ReasoningSplitter {
    /// `starts_in_think`: the prompt ends inside an open think block (DeepSeek-R1, Qwen3 with a forced block).
    pub fn new(starts_in_think: bool) -> ReasoningSplitter {
        ReasoningSplitter {
            pending: String::new(),
            state: if starts_in_think { 1 } else { 0 },
            answer_started: false,
        }
    }

    /// Feeds streamed text; returns the pieces ready to emit, in order.
    pub fn accept(&mut self, text: &str) -> Vec<Part> {
        self.pending.push_str(text);
        let mut out = Vec::new();
        self.drain(false, &mut out);
        out
    }

    /// Releases what is still held back.
    pub fn finish(&mut self) -> Vec<Part> {
        let mut out = Vec::new();
        self.drain(true, &mut out);
        out
    }

    fn drain(&mut self, end: bool, out: &mut Vec<Part>) {
        while !self.pending.is_empty() {
            if self.state == 0 {
                let lead = self
                    .pending
                    .char_indices()
                    .find(|(_, c)| !is_java_whitespace(*c))
                    .map_or(self.pending.len(), |(i, _)| i);
                let rest = &self.pending[lead..];
                if rest.starts_with(OPEN) {
                    self.pending.drain(..lead + OPEN.len());
                    self.state = 1;
                } else if !end && OPEN.starts_with(rest) {
                    return; // maybe "<thi" so far
                } else {
                    self.state = 2;
                }
            } else if self.state == 1 {
                if let Some(close) = self.pending.find(CLOSE) {
                    let piece = self.pending[..close].to_string();
                    self.pending.drain(..close + CLOSE.len());
                    self.state = 2;
                    if !piece.is_empty() {
                        out.push(Part { kind: PartKind::Reasoning, text: piece });
                    }
                    continue;
                }
                let keep = if end { 0 } else { self.partial(CLOSE) };
                let split = self.pending.len() - keep;
                let piece = self.pending[..split].to_string();
                self.pending.drain(..split);
                if !piece.is_empty() {
                    out.push(Part { kind: PartKind::Reasoning, text: piece });
                }
                return;
            } else {
                let mut s = std::mem::take(&mut self.pending);
                if !self.answer_started {
                    // the blank lines between the block and the answer
                    let stripped = strip_leading_java(&s);
                    self.answer_started = !stripped.is_empty();
                    if stripped.len() != s.len() {
                        s = stripped.to_string();
                    }
                }
                if !s.is_empty() {
                    out.push(Part { kind: PartKind::Content, text: s });
                }
                return;
            }
        }
    }

    /// Length in bytes of the longest suffix of the pending text that is a prefix of `tag` (tags are ASCII).
    fn partial(&self, tag: &str) -> usize {
        let pb = self.pending.as_bytes();
        let tb = tag.as_bytes();
        let max = (tb.len() - 1).min(pb.len());
        for k in (1..=max).rev() {
            if pb[pb.len() - k..] == tb[..k] {
                return k;
            }
        }
        0
    }

    /// `[reasoning, answer]` of a complete text; reasoning is empty when there is no block.
    pub fn split(text: &str, starts_in_think: bool) -> (String, String) {
        let mut sp = ReasoningSplitter::new(starts_in_think);
        let mut parts = sp.accept(text);
        parts.extend(sp.finish());
        let mut r = String::new();
        let mut c = String::new();
        for p in parts {
            match p.kind {
                PartKind::Reasoning => r.push_str(&p.text),
                PartKind::Content => c.push_str(&p.text),
            }
        }
        (strip_java(&r).to_string(), c)
    }

    /// Whether the rendered prompt leaves the model inside an open think block.
    pub fn prompt_opens_think(engine: &Engine, prompt: &[i32]) -> bool {
        let n = prompt.len().min(6);
        let tail = engine.tokenizer().decode(&prompt[prompt.len() - n..]);
        let t = strip_trailing_java(&tail);
        t.ends_with(OPEN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_text_matches_java() {
        assert_eq!(
            ReasoningSplitter::split("<think>\nplan it\n</think>\n\nThe answer.", false),
            ("plan it".to_string(), "The answer.".to_string())
        );
        assert_eq!(
            ReasoningSplitter::split("No block here <think>x</think>", false),
            (String::new(), "No block here <think>x</think>".to_string())
        );
        assert_eq!(
            ReasoningSplitter::split("<think>\n\n</think>\n\nAnswer.", false),
            (String::new(), "Answer.".to_string())
        );
        // DeepSeek-R1: the prompt opened the block
        assert_eq!(
            ReasoningSplitter::split("hmm</think>Done", true),
            ("hmm".to_string(), "Done".to_string())
        );
        // still thinking when generation stopped
        assert_eq!(
            ReasoningSplitter::split("<think>half a thou", false),
            ("half a thou".to_string(), String::new())
        );
    }

    #[test]
    fn tags_split_across_pieces_match_java() {
        let mut sp = ReasoningSplitter::new(false);
        let mut r = String::new();
        let mut c = String::new();
        for piece in ["<th", "ink>", "step 1 ", "< b", "</thi", "nk>", "\n\n", "Hel", "lo <think>"] {
            for p in sp.accept(piece) {
                match p.kind {
                    PartKind::Reasoning => r.push_str(&p.text),
                    PartKind::Content => c.push_str(&p.text),
                }
            }
        }
        for p in sp.finish() {
            match p.kind {
                PartKind::Reasoning => r.push_str(&p.text),
                PartKind::Content => c.push_str(&p.text),
            }
        }
        assert_eq!(r, "step 1 < b");
        assert_eq!(c, "Hello <think>");
    }
}
