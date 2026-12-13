//! `new String(bytes, UTF_8)` of Java against `javatext::decode_utf8`: 3000 byte strings made of valid and malformed
//! fragments (overlongs, surrogates, truncated sequences, > U+10FFFF), with Java 21's output.

mod common;

use jllm_tokenizer::javatext::decode_utf8;

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
}

#[test]
fn utf8_replacement_is_java_s() {
    let fx = common::tokenizer_fixture("utf8_decode.json");
    let cases = fx.list("cases").unwrap();
    assert_eq!(cases.len(), 3000);
    let mut bad = Vec::new();
    for c in cases {
        let a = c.as_array().unwrap();
        let bytes = unhex(a[0].as_str().unwrap());
        let want = a[1].as_str().unwrap();
        let got = decode_utf8(&bytes);
        if got != want {
            bad.push(format!("{}: want {:?} got {:?}", a[0].as_str().unwrap(), want, got));
        }
    }
    assert!(bad.is_empty(), "{} of 3000 differ, first: {:#?}", bad.len(), &bad[..bad.len().min(8)]);
}
