//! Java text behaviours that leak into results: `new String(bytes, UTF_8)` and friends.

/// `new String(bytes, StandardCharsets.UTF_8)`: malformed input becomes U+FFFD, **the way the JDK counts it**.
///
/// This is a port of `String.decodeUTF8_UTF16` (JDK 21). It differs from `String::from_utf8_lossy` (the Unicode
/// "maximal subpart" practice) in one family of inputs, found by the differential test over 3000 malformed byte strings:
/// an encoded surrogate (`ED A0..BF xx`) is **one** replacement character in Java (it reads the three bytes as a
/// character and finds it is a surrogate) and three in Rust. Every other malformed sequence is counted identically, but
/// the loop is ported whole so that the next JDK's behaviour is one diff away.
///
/// Token streams hit this when a model emits a partial UTF-8 sequence that is never completed (`flush` of the
/// [`StreamDecoder`](crate::stream_decoder::StreamDecoder)) and when `decode` is given ids that split a character.
pub fn decode_utf8(src: &[u8]) -> String {
    const REPL: char = '\u{FFFD}';
    let sl = src.len();
    let mut out = String::with_capacity(sl);
    let not_cont = |b: u8| b & 0xC0 != 0x80;
    let mut sp = 0usize;
    while sp < sl {
        let b1 = src[sp];
        sp += 1;
        if b1 < 0x80 {
            out.push(b1 as char);
        } else if (0xC2..=0xDF).contains(&b1) {
            // two bytes
            if sp < sl {
                let b2 = src[sp];
                sp += 1;
                if not_cont(b2) {
                    out.push(REPL);
                    sp -= 1;
                } else {
                    out.push(char::from_u32((u32::from(b1 & 0x1F) << 6) | u32::from(b2 & 0x3F)).unwrap());
                }
                continue;
            }
            out.push(REPL);
            break;
        } else if (0xE0..=0xEF).contains(&b1) {
            // three bytes
            if sp + 1 < sl {
                let b2 = src[sp];
                let b3 = src[sp + 1];
                sp += 2;
                let malformed3 = (b1 == 0xE0 && b2 & 0xE0 == 0x80) || not_cont(b2) || not_cont(b3);
                if malformed3 {
                    out.push(REPL);
                    sp -= 3; // back to the lead, then skip the 1 or 2 bytes `malformed3` counts as bad
                    sp += if (b1 == 0xE0 && b2 & 0xE0 == 0x80) || not_cont(b2) { 1 } else { 2 };
                    continue;
                }
                let c = (u32::from(b1 & 0x0F) << 12) | (u32::from(b2 & 0x3F) << 6) | u32::from(b3 & 0x3F);
                // an encoded surrogate is one replacement character that consumes all three bytes
                out.push(char::from_u32(c).unwrap_or(REPL));
                continue;
            }
            if sp < sl && ((b1 == 0xE0 && src[sp] & 0xE0 == 0x80) || not_cont(src[sp])) {
                out.push(REPL);
                continue;
            }
            out.push(REPL);
            break;
        } else if (0xF0..=0xF7).contains(&b1) {
            // four bytes
            if sp + 2 < sl {
                let (b2, b3, b4) = (src[sp], src[sp + 1], src[sp + 2]);
                sp += 3;
                let uc = (u32::from(b1 & 0x07) << 18) | (u32::from(b2 & 0x3F) << 12) | (u32::from(b3 & 0x3F) << 6) | u32::from(b4 & 0x3F);
                let malformed4 = not_cont(b2) || not_cont(b3) || not_cont(b4);
                if malformed4 || !(0x10000..=0x10FFFF).contains(&uc) {
                    out.push(REPL);
                    sp -= 4;
                    // JDK's malformed4(): how many bytes of the sequence are bad
                    sp += if b1 > 0xF4 || (b1 == 0xF0 && !(0x90..=0xBF).contains(&b2)) || (b1 == 0xF4 && b2 & 0xF0 != 0x80) || not_cont(b2) {
                        1
                    } else if not_cont(b3) {
                        2
                    } else {
                        3
                    };
                } else {
                    out.push(char::from_u32(uc).unwrap());
                }
                continue;
            }
            // fewer than three bytes follow
            if b1 > 0xF4 || (sp < sl && malformed4_2(b1, src[sp])) {
                out.push(REPL);
                continue;
            }
            sp += 1;
            out.push(REPL);
            if sp < sl && not_cont(src[sp]) {
                continue;
            }
            break;
        } else {
            // 0x80..=0xC1 and 0xF8..=0xFF: never a lead byte
            out.push(REPL);
        }
    }
    out
}

/// JDK `isMalformed4_2`: the second byte of a four-byte sequence cannot follow this lead.
fn malformed4_2(b1: u8, b2: u8) -> bool {
    (b1 == 0xF0 && !(0x90..=0xBF).contains(&b2)) || (b1 == 0xF4 && b2 & 0xF0 != 0x80) || b2 & 0xC0 != 0x80
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_text_is_unchanged() {
        let s = "aé中😀\u{10FFFF}\0";
        assert_eq!(decode_utf8(s.as_bytes()), s);
    }

    #[test]
    fn encoded_surrogate_is_one_replacement() {
        assert_eq!(decode_utf8(&[0xED, 0xA0, 0x80]), "\u{FFFD}");
        assert_eq!(String::from_utf8_lossy(&[0xED, 0xA0, 0x80]).chars().count(), 3);
    }

    #[test]
    fn truncated_sequences() {
        assert_eq!(decode_utf8(&[0xE4, 0xB8]), "\u{FFFD}");
        assert_eq!(decode_utf8(&[0xF0, 0x9F, 0x98]), "\u{FFFD}");
        assert_eq!(decode_utf8(&[b'a', 0xC3]), "a\u{FFFD}");
    }
}
