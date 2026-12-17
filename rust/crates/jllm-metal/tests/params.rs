//! Twin of `MetalParamsTest.java`: the Rust parameter structs and constants against `kernels.metal`. No GPU needed.

use jllm_metal::constants;
use jllm_metal::params::{
    KernelParam, KernelParams, VitAttnParams, VitElemParams, VitGatherParams, VitGemmParams, VitNormParams,
    VitRopeParams, audio_layouts,
};
use jllm_metal::shader::{AUDIO, KERNELS, VISION, java_string_hash, with_defines};
use std::collections::BTreeMap;

/// struct name -> [(kind, field name)] of every `struct X { int a; float b; };` of the shader (comments stripped).
fn shader_structs(src: &str) -> BTreeMap<String, Vec<(char, String)>> {
    let stripped: String = src.lines().map(|l| l.split("//").next().unwrap_or("")).collect::<Vec<_>>().join("\n");
    let mut out = BTreeMap::new();
    let mut rest = stripped.as_str();
    while let Some(i) = rest.find("struct ") {
        let after = &rest[i + 7..];
        let Some(open) = after.find('{') else { break };
        let head = after[..open].trim();
        let Some(close) = after.find('}') else { break };
        // only plain `struct Name {` blocks (not `struct Name;` forward declarations or templates)
        if !head.is_empty() && head.chars().all(|c| c.is_alphanumeric() || c == '_') {
            let mut fields = Vec::new();
            for line in after[open + 1..close].split(';') {
                let t = line.trim();
                if t.is_empty() {
                    continue;
                }
                let mut w = t.split_whitespace();
                let (ty, name) = (w.next().unwrap(), w.next().unwrap_or(""));
                match ty {
                    "int" => fields.push(('i', name.to_string())),
                    "float" => fields.push(('f', name.to_string())),
                    _ => panic!("struct {head}: unexpected member '{t}' (only int / float fields can be written)"),
                }
            }
            out.insert(head.to_string(), fields);
        }
        rest = &after[close + 1..];
    }
    out
}

fn norm(n: &str) -> String {
    n.replace('_', "").to_lowercase()
}

#[test]
fn parameter_structs_match_kernels_metal() {
    let mut shader = shader_structs(KERNELS);
    let mut problems = Vec::new();
    for p in KernelParams::ALL {
        let Some(fields) = shader.remove(p.struct_name()) else {
            problems.push(format!("{:?}: struct {} is not in kernels.metal", p, p.struct_name()));
            continue;
        };
        let kinds: String = fields.iter().map(|f| f.0).collect();
        if kinds != p.kinds() {
            problems.push(format!("{}: Rust layout {} vs shader {}", p.struct_name(), p.kinds(), kinds));
        }
        if p.bytes() != fields.len() * 4 {
            problems.push(format!("{}: {} bytes vs {} fields", p.struct_name(), p.bytes(), fields.len()));
        }
        let names: Vec<String> = p.fields().iter().map(|n| norm(n)).collect();
        let snames: Vec<String> = fields.iter().map(|f| norm(&f.1)).collect();
        if names != snames {
            problems.push(format!("{}: field names {:?} vs shader {:?}", p.struct_name(), names, snames));
        }
    }
    for orphan in shader.keys() {
        problems.push(format!("struct {orphan} has no Rust layout"));
    }
    assert!(problems.is_empty(), "kernels.metal and the Rust structs disagree:\n  {}", problems.join("\n  "));
    assert_eq!(KernelParams::ALL.len(), 43);
}

#[test]
fn vision_parameter_structs_match_vision_metal() {
    let mut shader = shader_structs(VISION);
    let mut problems = Vec::new();
    fn check<P: KernelParam>(shader: &mut BTreeMap<String, Vec<(char, String)>>, problems: &mut Vec<String>) {
        let name = std::any::type_name::<P>().rsplit("::").next().unwrap();
        let Some(fields) = shader.remove(name) else {
            problems.push(format!("{name}: struct is not in vision.metal"));
            return;
        };
        let kinds: String = fields.iter().map(|f| f.0).collect();
        if kinds != P::kinds() {
            problems.push(format!("{name}: Rust layout {} vs shader {kinds}", P::kinds()));
        }
        if std::mem::size_of::<P>() != fields.len() * 4 {
            problems.push(format!("{name}: {} bytes vs {} fields", std::mem::size_of::<P>(), fields.len()));
        }
        let names: Vec<String> = P::FIELDS.iter().map(|n| norm(n)).collect();
        let snames: Vec<String> = fields.iter().map(|f| norm(&f.1)).collect();
        if names != snames {
            problems.push(format!("{name}: field names {names:?} vs shader {snames:?}"));
        }
    }
    check::<VitGemmParams>(&mut shader, &mut problems);
    check::<VitNormParams>(&mut shader, &mut problems);
    check::<VitAttnParams>(&mut shader, &mut problems);
    check::<VitRopeParams>(&mut shader, &mut problems);
    check::<VitElemParams>(&mut shader, &mut problems);
    check::<VitGatherParams>(&mut shader, &mut problems);
    for orphan in shader.keys() {
        problems.push(format!("struct {orphan} has no Rust layout"));
    }
    assert!(problems.is_empty(), "vision.metal and the Rust structs disagree:\n  {}", problems.join("\n  "));
}

#[test]
fn audio_parameter_structs_match_audio_metal() {
    let mut shader = shader_structs(AUDIO);
    let mut problems = Vec::new();
    let layouts = audio_layouts();
    for (name, kinds, fields, bytes) in &layouts {
        let Some(sf) = shader.remove(*name) else {
            problems.push(format!("{name}: struct is not in audio.metal"));
            continue;
        };
        let skinds: String = sf.iter().map(|f| f.0).collect();
        if skinds != *kinds {
            problems.push(format!("{name}: Rust layout {kinds} vs shader {skinds}"));
        }
        if *bytes != sf.len() * 4 {
            problems.push(format!("{name}: {bytes} bytes vs {} fields", sf.len()));
        }
        let names: Vec<String> = fields.iter().map(|n| norm(n)).collect();
        let snames: Vec<String> = sf.iter().map(|f| norm(&f.1)).collect();
        if names != snames {
            problems.push(format!("{name}: field names {names:?} vs shader {snames:?}"));
        }
    }
    for orphan in shader.keys() {
        problems.push(format!("struct {orphan} of audio.metal has no Rust layout"));
    }
    assert!(problems.is_empty(), "audio.metal and the Rust structs disagree:\n  {}", problems.join("\n  "));
    assert_eq!(layouts.len(), 7);
}

#[test]
fn audio_constants_match_audio_metal() {
    let mut defines = BTreeMap::new();
    for line in AUDIO.lines() {
        if let Some(r) = line.strip_prefix("#define ") {
            let mut w = r.split_whitespace();
            if let (Some(n), Some(v)) = (w.next(), w.next())
                && let Ok(x) = v.trim_end_matches('f').parse::<f64>() {
                    defines.insert(n.to_string(), x);
                }
        }
    }
    for (name, value) in constants::audio_mirrored() {
        assert_eq!(defines.get(name).copied(), Some(value), "constant {name}");
    }
}

#[test]
fn mirrored_constants_match_kernels_metal() {
    let mut defines = BTreeMap::new();
    for line in KERNELS.lines() {
        if let Some(r) = line.strip_prefix("#define ") {
            let mut w = r.split_whitespace();
            if let (Some(n), Some(v)) = (w.next(), w.next())
                && let Ok(x) = v.trim_end_matches('f').parse::<f64>() {
                    defines.insert(n.to_string(), x);
                }
        }
    }
    for (name, value) in constants::mirrored() {
        assert_eq!(defines.get(name).copied(), Some(value), "constant {name}");
    }
}

#[test]
fn define_prefix_and_java_hash() {
    assert_eq!(with_defines("", "x"), "x");
    assert_eq!(with_defines("#define A 1\n", "x"), "#define A 1\n#line 1\nx");
    // String.hashCode of "hello" in Java
    assert_eq!(java_string_hash("hello"), 99162322);
}
