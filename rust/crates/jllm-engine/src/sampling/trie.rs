//! Port of `sampling/TokenTrie.java`.
//!
//! The vocabulary as a byte trie: one node per distinct token prefix, the tokens hanging off the node of their last
//! byte. Walking it alongside a byte automaton ([`TokenTrie::allowed`]) computes the set of allowed tokens while
//! testing every shared prefix once and skipping whole subtrees at the first byte the automaton refuses: in a
//! structural JSON position (after a key, between values) only the few subtrees under the handful of allowed first
//! bytes are visited, instead of 150 000 tokens fed one by one.
//!
//! Layout as in Java: first-child / next-sibling arrays (children in byte order), built from the tokens sorted by
//! their bytes. Absent tokens (special ones) are not in the trie. The walk is a loop over an explicit stack, so a
//! vocabulary with very long tokens cannot overflow the call stack.

use super::table::TokenTable;

/// A byte automaton the trie can be walked with.
pub trait ByteFeed: Clone {
    /// Feeds one byte; `false` when it is not allowed (the state is then undefined).
    fn feed(&mut self, b: u8) -> bool;
}

/// The byte trie of a [`TokenTable`].
pub struct TokenTrie {
    first: Vec<i32>, // first child, -1 = none
    next: Vec<i32>,  // next sibling, -1 = none
    edge: Vec<u8>,   // the byte leading into the node
    tok_start: Vec<u32>, // tokens ending at the node: sorted[tok_start .. tok_start + tok_count)
    tok_count: Vec<u32>,
    sorted: Vec<i32>,
}

impl TokenTrie {
    pub(super) fn build(table: &TokenTable) -> TokenTrie {
        let mut order: Vec<i32> = (0..table.len() as i32).filter(|&i| table.bytes(i).is_some()).collect();
        // (stable, like Java's object sort: tokens with equal bytes stay in id order)
        order.sort_by(|&a, &b| table.bytes(a).unwrap().cmp(table.bytes(b).unwrap()));
        let n = order.len();
        let mut t = TokenTrie {
            first: vec![-1],
            next: vec![-1],
            edge: vec![0],
            tok_start: vec![0],
            tok_count: vec![0],
            sorted: Vec::with_capacity(n),
        };
        let mut path: Vec<usize> = vec![0; 256]; // path[d] = node at depth d of the previous token
        let mut last: Vec<i32> = vec![-1; 256]; // last child created under path[d]
        let mut prev: &[u8] = &[];
        let mut depth_prev = 0usize;
        for (k, &id) in order.iter().enumerate() {
            t.sorted.push(id);
            let b = table.bytes(id).unwrap();
            let common = prev.iter().zip(b).take_while(|(x, y)| x == y).count();
            if b.len() >= path.len() {
                path.resize(b.len() * 2, 0);
                last.resize(b.len() * 2, -1);
            }
            for d in (common + 1)..=depth_prev {
                last[d] = -1; // the children of the abandoned path start over
            }
            for d in common..b.len() {
                let node = t.new_node(b[d]);
                let parent = path[d];
                if last[d] < 0 {
                    t.first[parent] = node as i32;
                } else {
                    t.next[last[d] as usize] = node as i32;
                }
                last[d] = node as i32;
                last[d + 1] = -1;
                path[d + 1] = node;
            }
            let at = path[b.len()];
            if t.tok_count[at] == 0 {
                t.tok_start[at] = k as u32;
            }
            t.tok_count[at] += 1;
            prev = b;
            depth_prev = b.len();
        }
        t
    }

    fn new_node(&mut self, b: u8) -> usize {
        let n = self.first.len();
        self.first.push(-1);
        self.next.push(-1);
        self.edge.push(b);
        self.tok_start.push(0);
        self.tok_count.push(0);
        n
    }

    /// Number of trie nodes (the root included).
    pub fn node_count(&self) -> usize {
        self.first.len()
    }

    /// Whether some token is longer than `bytes` and starts with them (the model could extend them).
    pub fn extendable(&self, bytes: &[u8]) -> bool {
        let mut node = 0usize;
        for &b in bytes {
            let mut c = self.first[node];
            while c >= 0 && self.edge[c as usize] != b {
                c = self.next[c as usize];
            }
            if c < 0 {
                return false;
            }
            node = c as usize;
        }
        self.first[node] >= 0
    }

    /// Marks in `mask` every token whose bytes `start` accepts. `start` is consumed (copies are made only where the
    /// walk branches). Returns the number of trie nodes visited.
    pub fn allowed<S: ByteFeed>(&self, start: S, mask: &mut [u64]) -> i64 {
        self.allowed_within(start, mask, i64::MAX)
    }

    /// [`allowed`](Self::allowed) that gives up after visiting `budget` nodes (a state that allows most of the
    /// vocabulary, such as the inside of a string). Returns the number of nodes visited, or -1 when the budget ran
    /// out (`mask` is then incomplete).
    pub fn allowed_within<S: ByteFeed>(&self, start: S, mask: &mut [u64], budget: i64) -> i64 {
        struct Frame<S> {
            s: Option<S>,
            c: i32,
        }
        let mut left = budget;
        let mut visited = 0i64;
        let mut stack = vec![Frame { s: Some(start), c: self.first[0] }];
        while let Some(top) = stack.last_mut() {
            let c = top.c;
            if c < 0 {
                stack.pop();
                continue;
            }
            left -= 1;
            if left < 0 {
                return -1;
            }
            let cu = c as usize;
            top.c = self.next[cu];
            // the last child may use up the parent's state
            let mut t = if self.next[cu] < 0 { top.s.take().unwrap() } else { top.s.as_ref().unwrap().clone() };
            visited += 1;
            if !t.feed(self.edge[cu]) {
                continue;
            }
            let k0 = self.tok_start[cu] as usize;
            for k in k0..k0 + self.tok_count[cu] as usize {
                let id = self.sorted[k] as usize;
                mask[id >> 6] |= 1u64 << (id & 63);
            }
            if self.first[cu] >= 0 {
                stack.push(Frame { s: Some(t), c: self.first[cu] });
            }
        }
        visited
    }
}
