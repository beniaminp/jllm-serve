//! Port of `GgufTokenize.java`: prints the token ids of the GGUF file's own tokenizer for each prompt file, in
//! `llama-tokenize --ids --no-bos`'s format (`[1, 2, 3]`).
#![forbid(unsafe_code)]

use jllm_formats::GgufFile;
use std::path::Path;

/// Java `Arrays.toString(int[])`.
pub fn java_int_array(ids: &[i32]) -> String {
    let mut s = String::from("[");
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&id.to_string());
    }
    s.push(']');
    s
}

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.is_empty() {
        return Err((1, "usage: GgufTokenize model.gguf prompt1.txt ...".to_string()));
    }
    let f = GgufFile::open(Path::new(&args[0])).map_err(|e| (1, e.to_string()))?;
    let tok = jllm_model::gguf::GgufModel::tokenizer_of(&f).map_err(|e| (1, e.to_string()))?;
    for p in &args[1..] {
        let text = std::fs::read_to_string(p).map_err(|e| (1, format!("{p}: {e}")))?;
        println!("{}", java_int_array(&tok.encode(&text)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_array_format_matches_arrays_tostring() {
        assert_eq!(java_int_array(&[]), "[]");
        assert_eq!(java_int_array(&[1]), "[1]");
        assert_eq!(java_int_array(&[1, 2, 3]), "[1, 2, 3]");
        assert_eq!(java_int_array(&[-5, 0, 17]), "[-5, 0, 17]");
    }
}
