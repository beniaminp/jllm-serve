//! Differential test against the Java `Settings` class: `rust/fixtures/settings/<scenario>.txt` is what the Java
//! build's `describe()` printed (or the exception it threw) for the flags in `scenarios.tsv`, with the bundled
//! `jllm.properties` and the external files in `tests/data/`.
//!
//! The scenarios name their files relative to `rust/` (where the Java run happened); `cargo test` runs in the
//! crate directory, so the prefix `crates/jllm-base/` is stripped from arguments and from the golden text.

use jllm_base::{Error, Settings};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/settings")
}

#[test]
fn scenarios_match_java() {
    let table = std::fs::read_to_string(fixtures().join("scenarios.tsv")).unwrap();
    let mut n = 0;
    for line in table.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (name, env, args) = (f[0], f[1], f[2]);
        let strip = |s: &str| s.replace("crates/jllm-base/", "");
        let args: Vec<String> = strip(args).split(' ').map(str::to_string).collect();
        let env = (env != "-").then(|| strip(env));
        let golden =
            strip(&std::fs::read_to_string(fixtures().join(format!("{name}.txt"))).unwrap());
        let got = Settings::load_from(
            jllm_base::settings::BUNDLED,
            &args,
            env.as_deref(),
            Path::new("/nonexistent/jllm.properties"),
        );
        match (golden.strip_prefix("ERROR "), got) {
            (None, Ok(s)) => assert_eq!(s.describe(), golden, "scenario {name}"),
            (Some(g), Err(Error::Io(e))) => {
                assert!(
                    g.starts_with("NoSuchFileException: ")
                        && e.kind() == std::io::ErrorKind::NotFound,
                    "scenario {name}: {g} vs {e}"
                );
                assert_eq!(
                    e.to_string(),
                    g.trim_end().strip_prefix("NoSuchFileException: ").unwrap(),
                    "scenario {name}"
                );
            }
            (Some(g), Err(e)) => assert_eq!(
                format!("IllegalArgumentException: {e}\n"),
                g,
                "scenario {name}"
            ),
            (g, r) => panic!(
                "scenario {name}: Java gave {g:?}, Rust gave {:?}",
                r.map(|s| s.describe())
            ),
        }
        n += 1;
    }
    assert!(n >= 10);
}
