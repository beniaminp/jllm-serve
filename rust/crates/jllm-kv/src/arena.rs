//! The prefix tree's node storage: an arena of nodes with generational ids (docs/30 §30.7.4 item 2).
//!
//! In Java a node has a `parent` pointer, a `HashMap<Integer, ArrayList<Node>>` of children keyed by the first token of the
//! child's block, and lives as long as somebody references it. Here nodes live in a `Vec<Slot>`; a [`NodeId`] is an index
//! plus the slot's generation, so an id that outlived its node (evicted and the slot reused) is detected instead of
//! silently pointing at another block's node. Slots are reused LIFO.
#![forbid(unsafe_code)]

use std::collections::HashMap;

/// A handle to a node: the slot and the generation the slot had when the node was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct NodeId {
    idx: u32,
    generation: u32,
}

/// One node of the trie: one full block of tokens.
pub(crate) struct Node {
    pub parent: Option<NodeId>,
    pub tokens: Box<[i32]>,
    /// Hash of the path from the root to this node ([`path_hash`](crate::path_hash) chain).
    pub hash: u64,
    pub depth: u32,
    /// Creation number, the last tie breaker of the eviction order (Java's `Node.serial`).
    pub serial: u64,
    /// Physical block holding the rows (`u32::MAX` for the root).
    pub block: u32,
    /// Last use (pool tick) for the LRU order.
    pub tick: u64,
    /// Children that are resident (every child in the arena is).
    pub res_children: u32,
    kids: HashMap<i32, Vec<NodeId>>,
}

struct Slot {
    generation: u32,
    node: Option<Node>,
}

pub(crate) struct Arena {
    slots: Vec<Slot>,
    free: Vec<u32>,
    serials: u64,
    live: usize,
}

impl Arena {
    pub fn new() -> Self {
        Arena { slots: Vec::new(), free: Vec::new(), serials: 0, live: 0 }
    }

    /// Nodes alive (the root included).
    pub fn len(&self) -> usize {
        self.live
    }

    pub fn insert(&mut self, parent: Option<NodeId>, tokens: Box<[i32]>, hash: u64, block: u32) -> NodeId {
        self.serials += 1;
        let depth = parent.map_or(0, |p| self.get(p).depth + 1);
        let node = Node {
            parent,
            tokens,
            hash,
            depth,
            serial: self.serials,
            block,
            tick: 0,
            res_children: 0,
            kids: HashMap::new(),
        };
        self.live += 1;
        if let Some(idx) = self.free.pop() {
            let s = &mut self.slots[idx as usize];
            s.node = Some(node);
            NodeId { idx, generation: s.generation }
        } else {
            self.slots.push(Slot { generation: 0, node: Some(node) });
            NodeId { idx: (self.slots.len() - 1) as u32, generation: 0 }
        }
    }

    #[inline]
    pub fn get(&self, id: NodeId) -> &Node {
        let s = &self.slots[id.idx as usize];
        assert!(s.generation == id.generation, "stale node id");
        s.node.as_ref().expect("stale node id")
    }

    #[inline]
    pub fn get_mut(&mut self, id: NodeId) -> &mut Node {
        let s = &mut self.slots[id.idx as usize];
        assert!(s.generation == id.generation, "stale node id");
        s.node.as_mut().expect("stale node id")
    }

    /// The child of `node` whose block holds exactly `tokens[off .. off + b]` (`Node.find`).
    pub fn find(&self, node: NodeId, tokens: &[i32], off: usize, b: usize) -> Option<NodeId> {
        let l = self.get(node).kids.get(&tokens[off])?;
        l.iter().copied().find(|&c| *self.get(c).tokens == tokens[off..off + b])
    }

    /// The children of `node` that start with token `first`, in insertion order.
    pub fn kids_starting(&self, node: NodeId, first: i32) -> &[NodeId] {
        self.get(node).kids.get(&first).map_or(&[], |v| v.as_slice())
    }

    /// `Node.add`: `c` becomes a resident child of `parent`.
    pub fn add_child(&mut self, parent: NodeId, c: NodeId) {
        let first = self.get(c).tokens[0];
        let p = self.get_mut(parent);
        p.kids.entry(first).or_default().push(c);
        p.res_children += 1;
    }

    /// `Node.remove` followed by dropping the node itself: its slot's generation advances.
    pub fn remove_child_and_free(&mut self, parent: NodeId, c: NodeId) {
        let first = self.get(c).tokens[0];
        let p = self.get_mut(parent);
        let l = p.kids.get_mut(&first).expect("child list");
        let at = l.iter().position(|&x| x == c).expect("child present");
        l.remove(at);
        if l.is_empty() {
            p.kids.remove(&first);
        }
        p.res_children -= 1;
        let s = &mut self.slots[c.idx as usize];
        assert!(s.generation == c.generation);
        s.node = None;
        s.generation = s.generation.wrapping_add(1);
        self.free.push(c.idx);
        self.live -= 1;
    }
}
