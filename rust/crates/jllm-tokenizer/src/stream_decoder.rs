//! Port of `tokenizer/StreamDecoder.java`.
//!
//! Incremental UTF-8 decoder for streaming generation: byte-level tokens can split a multi-byte character, so
//! incomplete trailing sequences are held back until the next token completes them.

use crate::javatext::decode_utf8;
use crate::tokenizer::Tokenizer;

pub struct StreamDecoder<'a> {
    buf: Vec<u8>,
    /// Leading spaces still to be dropped (SentencePiece decoders such as Mistral's strip the first one).
    strip: usize,
    tokenizer: Option<&'a Tokenizer>,
    first: bool,
}

impl Default for StreamDecoder<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> StreamDecoder<'a> {
    /// A decoder of raw bytes ([`push_bytes`](Self::push_bytes) only).
    pub fn new() -> StreamDecoder<'static> {
        StreamDecoder { buf: Vec::with_capacity(32), strip: 0, tokenizer: None, first: true }
    }

    /// A decoder that reproduces [`Tokenizer::decode`] token by token: it drops the leading space the tokenizer's
    /// decoder strips and, with a Metaspace decoder, the `▁` of the first token (use [`push`](Self::push)).
    pub fn with_tokenizer(tokenizer: &'a Tokenizer) -> StreamDecoder<'a> {
        StreamDecoder {
            buf: Vec::with_capacity(32),
            strip: tokenizer.decode_strip_leading(),
            tokenizer: Some(tokenizer),
            first: true,
        }
    }

    /// Appends one token and returns the text that is now complete; needs [`with_tokenizer`](Self::with_tokenizer)
    /// (otherwise panics, Java's `IllegalStateException`).
    pub fn push(&mut self, id: i32) -> String {
        let tok = self.tokenizer.expect("push(id) needs a StreamDecoder built with a Tokenizer");
        let bytes = tok.token_bytes_at(id, self.first);
        self.push_bytes(&bytes)
    }

    /// Appends token bytes and returns the text that is now complete (possibly empty).
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.first = false;
        self.buf.extend_from_slice(bytes);
        while self.strip > 0 && !self.buf.is_empty() {
            if self.buf[0] == b' ' {
                self.buf.remove(0);
                self.strip -= 1;
            } else {
                self.strip = 0;
            }
        }
        let complete = self.complete_prefix();
        if complete == 0 {
            return String::new();
        }
        let s = decode_utf8(&self.buf[..complete]);
        self.buf.drain(..complete);
        s
    }

    /// Returns whatever is left (invalid sequences become U+FFFD).
    pub fn flush(&mut self) -> String {
        let s = decode_utf8(&self.buf);
        self.buf.clear();
        s
    }

    /// Length of the longest prefix that does not end inside a multi-byte sequence.
    fn complete_prefix(&self) -> usize {
        let len = self.buf.len();
        // walk back over at most 3 continuation bytes to the lead byte of the last character
        let mut i = len as isize - 1;
        let mut cont = 0;
        while i >= 0 && cont < 3 && (self.buf[i as usize] & 0xC0) == 0x80 {
            i -= 1;
            cont += 1;
        }
        if i < 0 {
            return len;
        }
        let lead = self.buf[i as usize] as u32;
        let need = if lead < 0x80 {
            1
        } else if lead >> 5 == 0x6 {
            2
        } else if lead >> 4 == 0xE {
            3
        } else if lead >> 3 == 0x1E {
            4
        } else {
            1
        };
        if len - i as usize >= need { len } else { i as usize }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_back_incomplete_characters() {
        let mut d = StreamDecoder::new();
        // U+1F600 = F0 9F 98 80, split into single bytes
        assert_eq!(d.push_bytes(&[0xF0]), "");
        assert_eq!(d.push_bytes(&[0x9F]), "");
        assert_eq!(d.push_bytes(&[0x98]), "");
        assert_eq!(d.push_bytes(&[0x80]), "😀");
        assert_eq!(d.push_bytes(b"ab"), "ab");
        assert_eq!(d.push_bytes(&[0xE4, 0xB8]), "");
        assert_eq!(d.flush(), "\u{FFFD}");
        assert_eq!(d.flush(), "");
    }
}
