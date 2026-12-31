//! Minimal pure-Rust ISO-10303-21 (STEP Physical File) writer for `IFC4X3_ADD2`.
//!
//! Provides deterministic entity numbering, full-precision real formatting, STEP string
//! escaping (including UTF-16 `\X2\...\X0\` encoding for non-ASCII characters), and
//! deterministic 22-character compressed `IfcGloballyUniqueId` generation.

use crate::{PccError, Result};
use sha2::{Digest, Sha256};
use std::fmt;

/// Default IFC schema emitted by PointCloudCraft v1.4.
pub const IFC4X3_SCHEMA: &str = "IFC4X3_ADD2";

/// Standard buildingSMART 64-character alphabet for compressed 22-char `IfcGloballyUniqueId`.
const IFC_GUID_ALPHABET: &[u8; 64] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";

/// Strongly typed sequential STEP entity identifier (`#1`, `#2`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StepId(pub usize);

impl fmt::Display for StepId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Sequential ISO-10303-21 entity builder.
#[derive(Debug, Default)]
pub struct StepWriter {
    lines: Vec<String>,
}

impl StepWriter {
    pub fn new() -> Self {
        Self { lines: Vec::new() }
    }

    /// Number of entities added so far.
    pub fn entity_count(&self) -> usize {
        self.lines.len()
    }

    /// Append `#<n>=<ENTITY>(<args>);` and return its [`StepId`].
    pub fn add(&mut self, entity: &str, args: &str) -> StepId {
        let id = StepId(self.lines.len() + 1);
        self.lines.push(format!("{}={}({});", id, entity, args));
        id
    }

    /// Format a complete ISO-10303-21 physical file string.
    pub fn finish(&self, filename: &str, description: &str, schema: &str) -> String {
        let mut out = String::with_capacity(self.lines.len() * 64 + 512);
        out.push_str("ISO-10303-21;\n");
        out.push_str("HEADER;\n");
        out.push_str(&format!(
            "FILE_DESCRIPTION(({}),'2;1');\n",
            escape_step_string(description)
        ));
        out.push_str(&format!(
            "FILE_NAME({},'1970-01-01T00:00:00',('PointCloudCraft'),('North Idaho Labs'),'PointCloudCraft','PointCloudCraft','');\n",
            escape_step_string(filename)
        ));
        out.push_str(&format!("FILE_SCHEMA(({}));\n", escape_step_string(schema)));
        out.push_str("ENDSEC;\n");
        out.push_str("DATA;\n");
        for line in &self.lines {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("ENDSEC;\n");
        out.push_str("END-ISO-10303-21;\n");
        out
    }
}

/// Format a finite `f64` as a valid ISO-10303-21 real literal (always containing `.`).
pub fn format_step_real(val: f64) -> Result<String> {
    if !val.is_finite() {
        return Err(PccError::InvalidData(format!(
            "Non-finite real value cannot be written to IFC STEP: {}",
            val
        )));
    }
    let normalized = if val == 0.0 { 0.0 } else { val };
    let s = format!("{}", normalized);
    if s.contains('.') || s.contains('e') || s.contains('E') {
        Ok(s.replace('e', "E"))
    } else {
        Ok(format!("{}.", s))
    }
}

/// Format a 3D real tuple `(x,y,z)` as STEP literal.
pub fn format_step_vec3(v: [f64; 3]) -> Result<String> {
    Ok(format!(
        "({},{},{})",
        format_step_real(v[0])?,
        format_step_real(v[1])?,
        format_step_real(v[2])?
    ))
}

/// Format a 2D real tuple `(x,y)` as STEP literal.
pub fn format_step_vec2(v: [f64; 2]) -> Result<String> {
    Ok(format!(
        "({},{})",
        format_step_real(v[0])?,
        format_step_real(v[1])?
    ))
}

/// Escape and quote a string according to ISO-10303-21 (`'`, `\`, and `\X2\...\X0\`).
/// Control characters (other than tab/space normalized away) are stripped so lines never break.
pub fn escape_step_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        match ch {
            '\'' => out.push_str("''"),
            '\\' => out.push_str("\\\\"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            c if c.is_ascii_control() => out.push(' '),
            c => {
                out.push_str("\\X2\\");
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("{:04X}", unit));
                }
                out.push_str("\\X0\\");
            }
        }
    }
    out.push('\'');
    out
}

/// Encode 16 bytes into the standard 22-character buildingSMART compressed `IfcGloballyUniqueId`.
pub fn encode_ifc_guid(bytes: [u8; 16]) -> String {
    let mut out = [0u8; 22];
    // Leading 2 bits (highest char is always in '0'..='3').
    out[0] = IFC_GUID_ALPHABET[((bytes[0] >> 6) & 0x03) as usize];
    out[1] = IFC_GUID_ALPHABET[(bytes[0] & 0x3F) as usize];
    // Remaining 15 bytes = 5 groups of 3 bytes -> 4 base64 chars each.
    for i in 0..5 {
        let b0 = bytes[1 + i * 3] as u32;
        let b1 = bytes[2 + i * 3] as u32;
        let b2 = bytes[3 + i * 3] as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        let base = 2 + i * 4;
        out[base] = IFC_GUID_ALPHABET[((n >> 18) & 0x3F) as usize];
        out[base + 1] = IFC_GUID_ALPHABET[((n >> 12) & 0x3F) as usize];
        out[base + 2] = IFC_GUID_ALPHABET[((n >> 6) & 0x3F) as usize];
        out[base + 3] = IFC_GUID_ALPHABET[(n & 0x3F) as usize];
    }
    // Safe: IFC_GUID_ALPHABET is pure ASCII.
    String::from_utf8(out.to_vec()).unwrap_or_default()
}

/// Deterministically derive a 22-char `IfcGloballyUniqueId` from a stable string seed.
pub fn ifc_guid_from_seed(seed: &str) -> String {
    let digest = Sha256::digest(seed.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    encode_ifc_guid(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guid_is_deterministic_22_chars_and_valid_alphabet() {
        let g1 = ifc_guid_from_seed("pcc:project:demo");
        let g2 = ifc_guid_from_seed("pcc:project:demo");
        let g3 = ifc_guid_from_seed("pcc:project:other");
        assert_eq!(g1, g2);
        assert_ne!(g1, g3);
        assert_eq!(g1.len(), 22);
        assert!(matches!(g1.as_bytes()[0], b'0'..=b'3'));
        assert!(g1.bytes().all(|b| IFC_GUID_ALPHABET.contains(&b)));
    }

    #[test]
    fn step_string_escapes_quotes_backslashes_and_unicode() {
        assert_eq!(escape_step_string("O'Brien"), "'O''Brien'");
        assert_eq!(escape_step_string(r"a\b"), r"'a\\b'");
        assert_eq!(escape_step_string("ΔZ"), "'\\X2\\0394\\X0\\Z'");
        assert_eq!(escape_step_string("line1\nline2"), "'line1 line2'");
    }

    #[test]
    fn format_step_real_requires_finite_and_decimal_point() {
        assert_eq!(format_step_real(0.0).unwrap(), "0.");
        assert_eq!(format_step_real(-0.0).unwrap(), "0.");
        assert_eq!(format_step_real(42.0).unwrap(), "42.");
        assert_eq!(format_step_real(12345.6789).unwrap(), "12345.6789");
        assert!(format_step_real(f64::NAN).is_err());
        assert!(format_step_real(f64::INFINITY).is_err());
    }

    #[test]
    fn step_writer_emits_balanced_header_and_data() {
        let mut w = StepWriter::new();
        let p = w.add("IFCCARTESIANPOINT", "(0.,0.,0.)");
        assert_eq!(p, StepId(1));
        assert_eq!(w.entity_count(), 1);
        let text = w.finish("out.ifc", "Test export", IFC4X3_SCHEMA);
        assert!(text.starts_with("ISO-10303-21;\nHEADER;\n"));
        assert!(text.contains("FILE_SCHEMA(('IFC4X3_ADD2'));"));
        assert!(text.contains("#1=IFCCARTESIANPOINT((0.,0.,0.));"));
        assert!(text.ends_with("END-ISO-10303-21;\n"));
    }
}
