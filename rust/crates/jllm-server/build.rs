//! Extracts the HTML page from the Java text block in `server/WebUi.java` into `$OUT_DIR/webui.html`, so the Rust
//! server embeds the very page the Java server serves without a second copy in the repository.
//!
//! Java text-block rules applied here: the content starts after the line of the opening `"""`, the common leading
//! white space (the closing `"""` line counts) is removed, trailing white space of each line is removed, and the
//! escape sequences are interpreted (the page uses only `\\`).

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let java = manifest.join("../../../src/main/java/org/robomiri/jllm/server/WebUi.java");
    println!("cargo:rerun-if-changed={}", java.display());
    let src = std::fs::read_to_string(&java)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", java.display()));
    let open = src.find("\"\"\"").expect("no text block in WebUi.java");
    let after = &src[open + 3..];
    let nl = after.find('\n').expect("text block opening line");
    let body_start = &after[nl + 1..];
    let close = body_start.find("\"\"\"").expect("unterminated text block");
    let block = &body_start[..close];
    // the closing delimiter sits on its own line: its indentation counts, and the text ends with a newline
    let lines: Vec<&str> = block.split('\n').collect();
    let indent = |l: &str| l.len() - l.trim_start_matches([' ', '\t']).len();
    let min = lines
        .iter()
        .enumerate()
        .filter(|(i, l)| !l.trim().is_empty() || *i == lines.len() - 1)
        .map(|(_, l)| indent(l))
        .min()
        .unwrap_or(0);
    let mut out = String::new();
    for (i, l) in lines.iter().enumerate() {
        let stripped = if l.trim().is_empty() { "" } else { l[min..].trim_end() };
        out.push_str(stripped);
        if i + 1 < lines.len() {
            out.push('\n');
        }
    }
    let mut text = String::new();
    let mut it = out.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            text.push(c);
            continue;
        }
        match it.next() {
            Some('\\') => text.push('\\'),
            Some('"') => text.push('"'),
            Some('\'') => text.push('\''),
            Some('n') => text.push('\n'),
            Some('t') => text.push('\t'),
            other => panic!("unsupported escape \\{other:?} in WebUi.java"),
        }
    }
    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("webui.html");
    std::fs::write(dest, text).unwrap();
}
