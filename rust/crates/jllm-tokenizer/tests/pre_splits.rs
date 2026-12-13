//! The `tokenizer.ggml.pre` table: for each distinct list of llama.cpp regexes, the pieces `java.util.regex` cuts ~190
//! tricky strings into (as code point counts per piece), against the same strings cut by `fancy-regex` after
//! [`jregex::translate`](jllm_tokenizer::jregex::translate); also the Java rewrite of each raw pattern ([`java_regex`]) and
//! the flags of each name.

mod common;

use jllm_tokenizer::gguf_pre;
use jllm_tokenizer::pretokenizers::Chain;

#[test]
fn every_pre_tokenizer_cuts_like_java() {
    let fx = common::tokenizer_fixture("pre_splits.json");
    let strings = common::strings(fx.get("strings").unwrap());
    let groups = fx.list("groups").unwrap();
    let mut names_seen = 0;
    let mut checks = 0;
    for g in groups {
        let names = common::strings(g.get("names").unwrap());
        let raw = common::strings(g.get("raw").unwrap());
        let java = common::strings(g.get("java").unwrap());
        for n in &names {
            let e = gguf_pre::get(Some(n)).unwrap_or_else(|| panic!("{n} is missing"));
            assert_eq!(e.regexes.iter().map(|s| s.to_string()).collect::<Vec<_>>(), raw, "{n}: raw patterns");
            assert_eq!(e.java_regexes(), java, "{n}: java rewrite");
            let flags = fx.get("flags").unwrap().get(n).unwrap().as_array().unwrap();
            assert_eq!(e.ignore_merges, flags[0].as_bool().unwrap(), "{n}: ignore_merges");
            assert_eq!(e.add_bos, flags[1].as_bool().unwrap(), "{n}: add_bos");
            names_seen += 1;
        }
        let chain = Chain::from_regex_splits(&java).unwrap_or_else(|e| panic!("{names:?}: {e}"));
        let lens = g.list("lens").unwrap();
        assert_eq!(lens.len(), strings.len());
        let mut bad = Vec::new();
        for (s, want) in strings.iter().zip(lens) {
            let want = common::ints(want);
            let pieces = chain.apply(s, true);
            let got: Vec<i32> = pieces.iter().map(|p| p.chars().count() as i32).collect();
            assert_eq!(pieces.concat(), *s, "the pieces tile the input");
            checks += 1;
            if got != want {
                bad.push(format!("{names:?} {:?}: want {want:?} got {got:?} ({pieces:?})", s.chars().take(40).collect::<String>()));
            }
        }
        assert!(bad.is_empty(), "{} strings differ:\n{}", bad.len(), bad[..bad.len().min(6)].join("\n"));
    }
    assert_eq!(names_seen, gguf_pre::names().len(), "every name is in a group");
    assert!(checks > 3000, "{checks}");
}
