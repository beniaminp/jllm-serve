//! Port of `engine/CacheFile.java`: a KV cache saved to disk, byte-compatible with the Java files.
//!
//! ```text
//! "JLLMKV01"  8 bytes
//! fingerprint, format    modified UTF-8 (Java DataOutput.writeUTF: u16 length, NUL as C0 80, supplementary
//!                        characters as two 3-byte surrogates)
//! n                      int (big-endian), then n token ids as ints (big-endian)
//! state                  backend-specific (Model::save_state)
//! ```
//! The header is small and can be read on its own ([`read_header`]) so that a store of saved caches can be indexed.
//! A file is written to a temporary file next to it and renamed into place.
#![forbid(unsafe_code)]

use jllm_base::{Error, Result};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MAGIC: &[u8; 8] = b"JLLMKV01";

/// The header of a saved cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub fingerprint: String,
    pub format: String,
    pub tokens: Vec<i32>,
}

fn io_err(msg: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidData, msg.into()))
}

/// `DataOutputStream.writeUTF`.
pub fn write_utf(out: &mut Vec<u8>, s: &str) -> Result<()> {
    let mut body = Vec::with_capacity(s.len());
    for c in s.encode_utf16() {
        if (0x0001..=0x007F).contains(&c) {
            body.push(c as u8);
        } else if c <= 0x07FF {
            body.push(0xC0 | (c >> 6) as u8);
            body.push(0x80 | (c & 0x3F) as u8);
        } else {
            body.push(0xE0 | (c >> 12) as u8);
            body.push(0x80 | ((c >> 6) & 0x3F) as u8);
            body.push(0x80 | (c & 0x3F) as u8);
        }
    }
    if body.len() > 65535 {
        return Err(io_err(format!("encoded string too long: {} bytes", body.len())));
    }
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(&body);
    Ok(())
}

/// `DataInputStream.readUTF`.
pub fn read_utf(r: &mut dyn Read) -> Result<String> {
    let mut l = [0u8; 2];
    r.read_exact(&mut l)?;
    let mut b = vec![0u8; u16::from_be_bytes(l) as usize];
    r.read_exact(&mut b)?;
    let mut units: Vec<u16> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        match c >> 4 {
            0..=7 => {
                units.push(u16::from(c));
                i += 1;
            }
            12 | 13 => {
                if i + 1 >= b.len() || b[i + 1] & 0xC0 != 0x80 {
                    return Err(io_err("malformed input in a saved cache header"));
                }
                units.push((u16::from(c & 0x1F) << 6) | u16::from(b[i + 1] & 0x3F));
                i += 2;
            }
            14 => {
                if i + 2 >= b.len() || b[i + 1] & 0xC0 != 0x80 || b[i + 2] & 0xC0 != 0x80 {
                    return Err(io_err("malformed input in a saved cache header"));
                }
                units.push((u16::from(c & 0x0F) << 12) | (u16::from(b[i + 1] & 0x3F) << 6) | u16::from(b[i + 2] & 0x3F));
                i += 3;
            }
            _ => return Err(io_err("malformed input in a saved cache header")),
        }
    }
    Ok(String::from_utf16_lossy(&units))
}

/// Reads a header from `r`, leaving it right after the header.
pub fn parse_header(r: &mut dyn Read) -> Result<Header> {
    let mut magic = [0u8; 8];
    let mut got = 0;
    while got < 8 {
        let n = r.read(&mut magic[got..])?;
        if n == 0 {
            break;
        }
        got += n;
    }
    if got != 8 || &magic != MAGIC {
        return Err(io_err("not a saved jllm KV cache"));
    }
    let fingerprint = read_utf(r)?;
    let format = read_utf(r)?;
    let mut nb = [0u8; 4];
    r.read_exact(&mut nb)?;
    let n = i32::from_be_bytes(nb);
    if !(0..=1 << 24).contains(&n) {
        return Err(io_err(format!("corrupt saved cache header ({n} tokens)")));
    }
    let mut ids = vec![0u8; 4 * n as usize];
    r.read_exact(&mut ids).map_err(|_| io_err("the saved cache file is truncated"))?;
    let tokens = ids.chunks_exact(4).map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(Header { fingerprint, format, tokens })
}

/// Reads only the header of `file`.
pub fn read_header(file: &Path) -> Result<Header> {
    parse_header(&mut BufReader::with_capacity(1 << 16, File::open(file)?))
}

/// The header's bytes.
pub fn header_bytes(h: &Header) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(32 + 4 * h.tokens.len());
    out.extend_from_slice(MAGIC);
    write_utf(&mut out, &h.fingerprint)?;
    write_utf(&mut out, &h.format)?;
    out.extend_from_slice(&(h.tokens.len() as i32).to_be_bytes());
    for t in &h.tokens {
        out.extend_from_slice(&t.to_be_bytes());
    }
    Ok(out)
}

static TMP_SERIAL: AtomicU64 = AtomicU64::new(0);

fn temp_path(file: &Path) -> PathBuf {
    let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let n = TMP_SERIAL.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    file.with_file_name(format!("{name}{}{t:x}{n:x}.tmp", std::process::id()))
}

/// Writes header and body to a temporary file next to `file`, then moves it into place.
pub fn write(file: &Path, h: &Header, body: impl FnOnce(&mut dyn Write) -> Result<()>) -> Result<()> {
    let abs = if file.is_absolute() { file.to_path_buf() } else { std::env::current_dir()?.join(file) };
    if let Some(dir) = abs.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = temp_path(&abs);
    let result = (|| -> Result<()> {
        let f = fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        w.write_all(&header_bytes(h)?)?;
        body(&mut w)?;
        w.flush()?;
        Ok(())
    })();
    match result {
        Ok(()) => fs::rename(&tmp, &abs).inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })?,
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
    }
    Ok(())
}

/// Opens `file`, checks its header against the expected fingerprint and format, and hands over the body (the reader is
/// positioned right after the header).
pub fn read(file: &Path, fingerprint: &str, format: &str, body: impl FnOnce(&Header, &mut dyn Read) -> Result<()>) -> Result<Header> {
    let mut r = BufReader::with_capacity(1 << 20, File::open(file)?);
    let h = parse_header(&mut r)?;
    if h.fingerprint != fingerprint {
        return Err(io_err(format!("the saved cache is of another model ({})", h.fingerprint)));
    }
    if h.format != format {
        return Err(io_err(format!("the saved cache has another layout ({}, this backend: {format})", h.format)));
    }
    body(&h, &mut r)?;
    Ok(h)
}
