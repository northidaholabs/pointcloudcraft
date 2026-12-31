//! ASCII / XYZ text parsing helpers: delimiters, headers, comments, and numbers.

use crate::{PccError, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Column role assigned to one ASCII field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsciiColumnRole {
    Ignore,
    X,
    Y,
    Z,
    Red,
    Green,
    Blue,
    Intensity,
    Classification,
}

impl AsciiColumnRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ignore => "Ignore",
            Self::X => "X",
            Self::Y => "Y",
            Self::Z => "Z",
            Self::Red => "Red",
            Self::Green => "Green",
            Self::Blue => "Blue",
            Self::Intensity => "Intensity",
            Self::Classification => "Classification",
        }
    }

    pub const ALL: [Self; 9] = [
        Self::Ignore,
        Self::X,
        Self::Y,
        Self::Z,
        Self::Red,
        Self::Green,
        Self::Blue,
        Self::Intensity,
        Self::Classification,
    ];
}

/// Field delimiter for ASCII point clouds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsciiDelimiter {
    Whitespace,
    Comma,
    Semicolon,
    Tab,
}

impl AsciiDelimiter {
    pub fn label(self) -> &'static str {
        match self {
            Self::Whitespace => "Space",
            Self::Comma => "Comma",
            Self::Semicolon => "Semicolon",
            Self::Tab => "Tab",
        }
    }

    pub const ALL: [Self; 4] = [Self::Whitespace, Self::Comma, Self::Semicolon, Self::Tab];
}

/// User or auto-guessed mapping from ASCII columns onto PCC point attributes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsciiMapping {
    pub delimiter: AsciiDelimiter,
    pub skip_lines: usize,
    pub has_header: bool,
    pub decimal_comma: bool,
    pub columns: Vec<AsciiColumnRole>,
}

impl AsciiMapping {
    pub fn validate(&self) -> Result<()> {
        let has = |role: AsciiColumnRole| self.columns.contains(&role);
        if !has(AsciiColumnRole::X) || !has(AsciiColumnRole::Y) || !has(AsciiColumnRole::Z) {
            return Err(PccError::InvalidData(
                "ASCII mapping must assign X, Y, and Z columns".into(),
            ));
        }
        Ok(())
    }
}

/// Preview of an ASCII cloud used by the column-mapping dialog and auto-guess.
#[derive(Debug, Clone)]
pub struct AsciiPeek {
    pub mapping: AsciiMapping,
    pub header_names: Vec<String>,
    pub preview_rows: Vec<Vec<String>>,
    pub column_count: usize,
    pub pts_declared_count: Option<u64>,
}

pub const ERR_COMMA_DECIMAL_WITH_COMMA_DELIMITER: &str =
    "This file looks like it uses comma decimal separators with comma column delimiters. Save coordinates with '.' decimals, or use ';', tab, or space as the column delimiter.";

pub fn is_ascii_cloud_path(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("xyz")
                || ext.eq_ignore_ascii_case("txt")
                || ext.eq_ignore_ascii_case("csv")
                || ext.eq_ignore_ascii_case("asc")
                || ext.eq_ignore_ascii_case("pts")
        })
}

pub fn strip_bom(line: &str) -> &str {
    line.strip_prefix('\u{feff}').unwrap_or(line)
}

pub fn is_comment_or_empty(line: &str) -> bool {
    let t = strip_bom(line).trim();
    t.is_empty() || t.starts_with('#') || t.starts_with("//") || t.starts_with('%')
}

pub fn detect_delimiter(line: &str) -> AsciiDelimiter {
    let t = strip_bom(line).trim();
    let semis = t.bytes().filter(|b| *b == b';').count();
    let tabs = t.bytes().filter(|b| *b == b'\t').count();
    let commas = t.bytes().filter(|b| *b == b',').count();
    if semis >= 2 {
        AsciiDelimiter::Semicolon
    } else if tabs >= 2 {
        AsciiDelimiter::Tab
    } else if commas >= 2 {
        AsciiDelimiter::Comma
    } else {
        AsciiDelimiter::Whitespace
    }
}

pub fn split_ascii_line(line: &str, delimiter: AsciiDelimiter) -> Vec<String> {
    let t = strip_bom(line).trim();
    let raw: Vec<&str> = match delimiter {
        AsciiDelimiter::Whitespace => t.split_whitespace().collect(),
        AsciiDelimiter::Comma => t.split(',').collect(),
        AsciiDelimiter::Semicolon => t.split(';').collect(),
        AsciiDelimiter::Tab => t.split('\t').collect(),
    };
    raw.into_iter()
        .map(|tok| tok.trim().trim_matches('"').to_string())
        .filter(|tok| !tok.is_empty() || delimiter != AsciiDelimiter::Whitespace)
        .collect()
}

fn token_is_number(token: &str, decimal_comma: bool) -> bool {
    parse_ascii_f64(token, decimal_comma).is_ok()
}

pub fn line_looks_numeric(tokens: &[String], decimal_comma: bool) -> bool {
    let mut numeric = 0usize;
    for tok in tokens {
        if tok.is_empty() {
            continue;
        }
        if token_is_number(tok, decimal_comma) {
            numeric += 1;
        } else {
            return false;
        }
    }
    numeric >= 3
}

pub fn looks_like_pts_count_line(tokens: &[String]) -> Option<u64> {
    if tokens.len() != 1 {
        return None;
    }
    tokens[0].parse::<u64>().ok().filter(|n| *n > 0)
}

/// Detect European comma decimals on a non-comma-delimited numeric line.
pub fn detect_decimal_comma(line: &str, delimiter: AsciiDelimiter) -> bool {
    if delimiter == AsciiDelimiter::Comma {
        return false;
    }
    let tokens = split_ascii_line(line, delimiter);
    tokens.iter().any(|tok| {
        tok.contains(',')
            && !tok.contains('.')
            && parse_ascii_f64(tok, true).is_ok()
            && parse_ascii_f64(tok, false).is_err()
    })
}

/// Ambiguous comma-delimited files that likely used comma decimals.
pub fn comma_delimiter_looks_like_decimal_comma(line: &str) -> bool {
    if line.contains('.') {
        return false;
    }
    let tokens = split_ascii_line(line, AsciiDelimiter::Comma);
    if tokens.len() < 6 || !tokens.len().is_multiple_of(2) {
        return false;
    }
    let mut large_even = false;
    for (i, tok) in tokens.iter().enumerate() {
        if tok.is_empty() || tok.contains('.') {
            return false;
        }
        if i % 2 == 1 {
            if tok.len() > 4 || !tok.chars().all(|c| c.is_ascii_digit()) {
                return false;
            }
        } else if tok.chars().filter(|c| c.is_ascii_digit()).count() >= 5 {
            large_even = true;
        }
    }
    large_even
}

pub fn parse_ascii_f64(token: &str, decimal_comma: bool) -> Result<f64> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(PccError::InvalidData("Empty numeric token".into()));
    }
    if trimmed.contains(',') && trimmed.contains('.') {
        return Err(PccError::InvalidData(format!(
            "Ambiguous number '{trimmed}' uses both '.' and ','"
        )));
    }
    let normalized = if decimal_comma {
        trimmed.replace(',', ".")
    } else if trimmed.contains(',') {
        return Err(PccError::InvalidData(format!(
            "Comma decimal '{trimmed}' is not valid with '.' decimals"
        )));
    } else {
        trimmed.to_string()
    };
    let value: f64 = normalized
        .parse()
        .map_err(|_| PccError::InvalidData(format!("Invalid number '{trimmed}'")))?;
    if !value.is_finite() {
        return Err(PccError::InvalidData(format!(
            "Non-finite number '{trimmed}'"
        )));
    }
    Ok(value)
}

fn role_from_header_name(name: &str) -> AsciiColumnRole {
    let n = name
        .trim()
        .trim_matches('"')
        .to_ascii_lowercase()
        .replace([' ', '-'], "_");
    match n.as_str() {
        "x" | "easting" | "east" | "lon" | "longitude" | "coord_x" => AsciiColumnRole::X,
        "y" | "northing" | "north" | "lat" | "latitude" | "coord_y" => AsciiColumnRole::Y,
        "z" | "elevation" | "elev" | "height" | "alt" | "altitude" | "coord_z" => {
            AsciiColumnRole::Z
        }
        "r" | "red" | "rf" => AsciiColumnRole::Red,
        "g" | "green" | "gf" => AsciiColumnRole::Green,
        "b" | "blue" | "bf" => AsciiColumnRole::Blue,
        "intensity" | "i" | "intens" | "int" | "reflectance" => AsciiColumnRole::Intensity,
        "classification" | "class" | "cls" | "asprs" => AsciiColumnRole::Classification,
        _ => AsciiColumnRole::Ignore,
    }
}

fn assign_unique(columns: &mut [AsciiColumnRole], idx: usize, role: AsciiColumnRole) {
    if columns.contains(&role) {
        return;
    }
    columns[idx] = role;
}

/// Guess column roles from an optional header and a sample of numeric rows.
pub fn guess_ascii_columns(
    header_names: &[String],
    sample_rows: &[Vec<String>],
    column_count: usize,
) -> Vec<AsciiColumnRole> {
    let mut columns = vec![AsciiColumnRole::Ignore; column_count];
    if !header_names.is_empty() {
        for (i, name) in header_names.iter().enumerate().take(column_count) {
            let role = role_from_header_name(name);
            if role != AsciiColumnRole::Ignore {
                assign_unique(&mut columns, i, role);
            }
        }
        if columns.contains(&AsciiColumnRole::X)
            && columns.contains(&AsciiColumnRole::Y)
            && columns.contains(&AsciiColumnRole::Z)
        {
            return columns;
        }
    }

    columns.fill(AsciiColumnRole::Ignore);
    if column_count >= 1 {
        columns[0] = AsciiColumnRole::X;
    }
    if column_count >= 2 {
        columns[1] = AsciiColumnRole::Y;
    }
    if column_count >= 3 {
        columns[2] = AsciiColumnRole::Z;
    }
    match column_count {
        4 => columns[3] = AsciiColumnRole::Intensity,
        5 => {
            columns[3] = AsciiColumnRole::Intensity;
            columns[4] = AsciiColumnRole::Classification;
        }
        6 => {
            if sample_looks_like_rgb(sample_rows, 3, 4, 5) {
                columns[3] = AsciiColumnRole::Red;
                columns[4] = AsciiColumnRole::Green;
                columns[5] = AsciiColumnRole::Blue;
            } else {
                columns[3] = AsciiColumnRole::Intensity;
                columns[4] = AsciiColumnRole::Red;
                columns[5] = AsciiColumnRole::Green;
            }
        }
        7 => {
            columns[3] = AsciiColumnRole::Intensity;
            columns[4] = AsciiColumnRole::Red;
            columns[5] = AsciiColumnRole::Green;
            columns[6] = AsciiColumnRole::Blue;
        }
        n if n >= 8 => {
            columns[3] = AsciiColumnRole::Intensity;
            columns[4] = AsciiColumnRole::Red;
            columns[5] = AsciiColumnRole::Green;
            columns[6] = AsciiColumnRole::Blue;
            columns[7] = AsciiColumnRole::Classification;
        }
        _ => {}
    }
    columns
}

fn sample_looks_like_rgb(sample_rows: &[Vec<String>], r: usize, g: usize, b: usize) -> bool {
    let mut seen = 0usize;
    for row in sample_rows {
        if row.len() <= b {
            continue;
        }
        let parse = |i: usize| parse_ascii_f64(&row[i], row[i].contains(',')).ok();
        let (Some(rv), Some(gv), Some(bv)) = (parse(r), parse(g), parse(b)) else {
            return false;
        };
        if !(0.0..=255.0).contains(&rv)
            || !(0.0..=255.0).contains(&gv)
            || !(0.0..=255.0).contains(&bv)
        {
            return false;
        }
        seen += 1;
    }
    seen > 0
}

pub fn apply_last_mapping_if_compatible(
    guessed: &AsciiMapping,
    last: Option<&AsciiMapping>,
) -> AsciiMapping {
    let Some(last) = last else {
        return guessed.clone();
    };
    if last.columns.len() == guessed.columns.len() && last.validate().is_ok() {
        let mut mapping = last.clone();
        mapping.delimiter = guessed.delimiter;
        mapping.decimal_comma = guessed.decimal_comma;
        mapping.has_header = guessed.has_header;
        mapping.skip_lines = guessed.skip_lines;
        mapping
    } else {
        guessed.clone()
    }
}
