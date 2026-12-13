//! The self-contained checks of `TokenizerFamiliesTest` (tiny hand-written tokenizers, no downloads): SentencePiece-style
//! byte fallback and fused unknowns, the Strip normalizer and Replace regex on Unicode white space, the Metaspace decoder,
//! Unigram ties and WordPiece, unsupported constructs failing loudly, BPE dropout ignored.

use jllm_tokenizer::gguf_tokenizer::{self, GgufTokenizerError, GgufTokenizerSpec};
use jllm_tokenizer::{StreamDecoder, Tokenizer};

fn tok(s: &str) -> Tokenizer {
    Tokenizer::from_json(s, None).unwrap()
}

fn err(s: &str) -> String {
    Tokenizer::from_json(s, None).err().expect("must fail").to_string()
}

#[test]
fn unsupported_constructs_fail_loudly() {
    let base = r#""model":{"type":"BPE","vocab":{"a":0},"merges":[]}"#;
    let with = |extra: &str| err(&format!("{{{base},{extra}}}"));
    assert!(with(r#""normalizer":{"type":"ByteLevel"}"#).contains("unsupported normalizer"));
    assert!(with(r#""pre_tokenizer":{"type":"UnicodeScripts"}"#).contains("unsupported pre_tokenizer"));
    assert!(err(r#"{"model":{"type":"WordLevel","vocab":{}}}"#).contains("unsupported model.type"));
    assert!(err(r###"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"continuing_subword_prefix":"##"}}"###).contains("continuing_subword_prefix"));
    assert!(err(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"end_of_word_suffix":"</w>"}}"#).contains("end_of_word_suffix"));
    assert!(with(r#""decoder":{"type":"CTC"}"#).contains("unsupported decoder"));
    assert!(with(r#""decoder":{"type":"Sequence","decoders":[{"type":"WordPiece"},{"type":"Fuse"}]}"#).contains("unsupported decoder"));
    assert!(with(r#""decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"_"},"content":" "}]}"#)
        .contains("unsupported Replace decoder"));
    assert!(with(r#""decoder":{"type":"Strip","content":" ","start":1,"stop":0}"#).contains("unsupported Strip decoder"));
    assert!(with(r#""post_processor":{"type":"RobertaProcessing"}"#).contains("unsupported post_processor"));
    assert!(with(r#""post_processor":{"type":"Sequence","processors":[{"type":"ByteLevel"},{"type":"BertProcessing"}]}"#)
        .contains("unsupported post_processor"));
    let e = Tokenizer::from_json(&format!("{{{base}}}"), Some(r#"{"add_bos_token": tru"#)).err().unwrap().to_string();
    assert!(e.contains("tokenizer_config.json"), "{e}");
    let e = Tokenizer::from_json(&format!("{{{base}}}"), Some("[]")).err().unwrap().to_string();
    assert!(e.contains("tokenizer_config.json"), "{e}");
    assert!(Tokenizer::from_json(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"byte_fallback":true}}"#, Some("{}")).is_ok());
    // empty / null model options are accepted
    tok(r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[],"dropout":null,"byte_fallback":true,"continuing_subword_prefix":"","end_of_word_suffix":null}}"#);
}

#[test]
fn bpe_dropout_is_ignored() {
    let t = tok(r#"{"model":{"type":"BPE","dropout":0.5,"byte_fallback":true,"vocab":{"a":0,"b":1,"ab":2,"abab":3},
        "merges":[["a","b"],["ab","ab"]]},"pre_tokenizer":{"type":"WhitespaceSplit"},"decoder":{"type":"Fuse"}}"#);
    for _ in 0..50 {
        assert_eq!(t.encode("abab ab"), vec![3, 2]);
    }
}

#[test]
fn sentencepiece_style_byte_fallback() {
    let sp = r#"{"model":{"type":"BPE","unk_token":"<unk>","fuse_unk":true,"byte_fallback":true,
        "vocab":{"<unk>":0,"▁":1,"a":2,"b":3,"▁a":4,"ab":5,"<0x41>":6,"<0xC3>":7,"<0xA9>":8},"merges":[["▁","a"],["a","b"]]},
        "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false},
        "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
        {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]}}"#;
    let t = tok(sp);
    assert_eq!(t.encode("ab"), vec![4, 3], "metaspace prefix then merges");
    assert_eq!(t.encode("A"), vec![1, 6], "byte fallback for a character missing from the vocabulary");
    assert_eq!(t.encode("é"), vec![1, 7, 8], "multi-byte character falls back to its UTF-8 bytes");
    assert_eq!(t.encode("zz"), vec![1, 0], "unknown characters fuse into one <unk>");
    assert_eq!(t.decode(&[1, 7, 8]), "é", "byte fallback decodes to bytes; first space stripped");
    assert!(!t.is_byte_level());
}

#[test]
fn strip_and_replace_use_unicode_white_space() {
    let t = tok(r#"{"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":{"<unk>":0,"x":1,"y":2,"<0x1C>":3,"<0xC2>":4,
        "<0xA0>":5,"_":6,"▁":7,"<0x1F>":8},"merges":[]},"normalizer":{"type":"Sequence","normalizers":[{"type":"Strip","strip_left":true,
        "strip_right":true},{"type":"Replace","pattern":{"Regex":"\\s+"},"content":"_"}]}}"#);
    assert_eq!(t.encode(" \u{3000}\u{85}x    "), vec![1], "Strip removes every White_Space character");
    assert_eq!(t.encode("\u{1c}x\u{1f}"), vec![3, 1, 8], "Strip keeps U+001C / U+001F");
    assert_eq!(t.encode("x\u{a0}y"), vec![1, 6, 2], "\\s matches NBSP");
    assert_eq!(t.encode("x\u{85}y"), vec![1, 6, 2]);
    assert_eq!(t.encode("x \u{3000}y"), vec![1, 6, 2]);
    assert_eq!(t.encode("x\u{1c}y"), vec![1, 3, 2], "\\s does not match U+001C");
}

#[test]
fn metaspace_decoder_drops_every_marker_of_the_first_token() {
    let vocab = r#"{"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":{"<unk>":0,"▁":1,"▁▁a":2,"▁b":3,"a":4,"b▁":5,"<0x41>":6},"merges":[]},
        "pre_tokenizer":{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false},"#;
    let ms = tok(&format!(
        r#"{vocab}"decoder":{{"type":"Sequence","decoders":[{{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":false}},{{"type":"ByteFallback"}},{{"type":"Fuse"}}]}}}}"#
    ));
    let cases: [(&[i32], &str); 6] = [(&[2, 3], "a b"), (&[1, 3], " b"), (&[1, 1, 3], "  b"), (&[5, 3], "b b"), (&[6, 3], "A b"), (&[4, 2], "a  a")];
    for (ids, want) in cases {
        assert_eq!(ms.decode(ids), want, "{ids:?}");
        let mut sd = StreamDecoder::with_tokenizer(&ms);
        let mut s: String = ids.iter().map(|&i| sd.push(i)).collect();
        s.push_str(&sd.flush());
        assert_eq!(s, want, "stream {ids:?}");
    }
    let never = tok(&format!(r#"{vocab}"decoder":{{"type":"Metaspace","replacement":"▁","prepend_scheme":"never","split":false}}}}"#));
    assert_eq!(never.decode(&[2, 3]), "  a b");
}

#[test]
fn unigram_and_wordpiece() {
    let uni = tok(r#"{"model":{"type":"Unigram","unk_id":0,"byte_fallback":true,
        "vocab":[["<unk>",0.0],["a",-1.0],["b",-1.0],["ab",-2.0],["<0x63>",-5.0],["<0x64>",-5.0]]}}"#);
    assert_eq!(uni.encode("ab"), vec![3], "the longer piece found first wins a tie");
    assert_eq!(uni.encode("abcd"), vec![3, 4, 5], "fused unknown run in byte tokens");
    assert_eq!(uni.encode("acda"), vec![1, 4, 5, 1]);
    assert_eq!(uni.encode("aéb"), vec![1, 0, 2], "unknown without byte tokens is <unk>");
    assert_eq!(uni.encode("cé"), vec![0]);
    assert_eq!(uni.decode(&[1, 2, 3]), "a b ab", "no decoder: tokens joined with spaces");
    let uni2 = tok(r#"{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0],["b",-1.0],["ab",-2.5]]}}"#);
    assert_eq!(uni2.encode("abab"), vec![1, 2, 1, 2], "the highest total log-probability");
    assert_eq!(tok(r#"{"model":{"unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0]]}}"#).encode("a")[0], 1, "untagged model with a vocab list is Unigram");

    let wp = r###"{"model":{"unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":5,
        "vocab":{"[UNK]":0,"a":1,"##b":2,"ab":3,"##a":4}},"pre_tokenizer":{"type":"BertPreTokenizer"}"###;
    let w = tok(&format!("{wp}}}"));
    assert_eq!(w.encode("ab aab abab"), vec![3, 1, 4, 2, 3, 4, 2], "greedy longest match first");
    assert_eq!(w.encode("abaaaa"), vec![0], "longer than max_input_chars_per_word");
    assert_eq!(w.encode("ac"), vec![0], "an unmatched rest is one [UNK]");
    assert_eq!(w.decode(&[3, 1, 4, 2]), "ab a ##a ##b");
    let wd = tok(&format!(r###"{wp},"decoder":{{"type":"WordPiece","prefix":"##","cleanup":true}}}}"###));
    assert_eq!(wd.decode(&[3, 1, 4, 2]), "ab aab");
}

#[test]
fn gguf_spec_errors() {
    let spec = |model: &str, pre: Option<&str>| GgufTokenizerSpec {
        model: Some(model.into()),
        pre: pre.map(str::to_string),
        tokens: vec!["a".into()],
        merges: Some(vec![]),
        ..GgufTokenizerSpec::default()
    };
    match gguf_tokenizer::build(&spec("gpt2", Some("no-such-pre"))) {
        Err(GgufTokenizerError::UnsupportedPreTokenizer(m)) => assert!(m.contains("no-such-pre")),
        other => panic!("expected UnsupportedPreTokenizer, got ok={}", other.is_ok()),
    }
    assert!(matches!(gguf_tokenizer::build(&spec("gemma4", None)), Err(GgufTokenizerError::UnsupportedPreTokenizer(_))));
    assert!(matches!(gguf_tokenizer::build(&spec("bert", None)), Err(GgufTokenizerError::Invalid(_))));
    assert!(matches!(gguf_tokenizer::build(&GgufTokenizerSpec::default()), Err(GgufTokenizerError::Invalid(_))));
    let known = gguf_tokenizer::known_pre();
    assert!(known.contains("llama-bpe") && !known.contains("granite"));
}
