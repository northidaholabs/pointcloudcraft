//! Fast pure-Rust ISO-10303-21 (STEP) tokenizer and entity-graph index covering
//! `IFC2X3`, `IFC4`, and `IFC4X3_ADD2` for pre-flight hygiene & IDS 1.0 auditing.

use crate::{PccError, Result};
use std::collections::HashMap;
use std::path::Path;

/// Standard buildingSMART 64-character alphabet for compressed 22-char `IfcGloballyUniqueId`.
pub const IFC_GUID_CHARS: &[u8; 64] =
    b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";

/// Return `true` if `guid` is a syntactically valid 22-character compressed IFC GUID.
pub fn is_valid_ifc_guid(guid: &str) -> bool {
    guid.len() == 22 && guid.bytes().all(|b| IFC_GUID_CHARS.contains(&b))
}

/// Raw parsed STEP entity preserving original statement text for byte-safe inspection.
#[derive(Debug, Clone)]
pub struct StepEntity {
    pub id: u64,
    pub kind: String,
    pub args: String,
}

/// Indexed `IfcRoot` product / spatial entity.
#[derive(Debug, Clone)]
pub struct IfcIndexedEntity {
    pub id: u64,
    pub kind: String,
    pub global_id: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub object_type: Option<String>,
    pub predefined_type: Option<String>,
}

/// Parsed `IfcProjectedCRS` summary.
#[derive(Debug, Clone, Default)]
pub struct IfcCrsRecord {
    pub entity_id: u64,
    pub name: Option<String>,
    pub geodetic_datum: Option<String>,
    pub map_projection: Option<String>,
    pub map_zone: Option<String>,
}

/// Parsed `IfcMapConversion` summary.
#[derive(Debug, Clone)]
pub struct IfcMapConversionRecord {
    pub entity_id: u64,
    pub eastings: Option<f64>,
    pub northings: Option<f64>,
    pub orthogonal_height: Option<f64>,
    pub x_axis_abscissa: Option<f64>,
    pub x_axis_ordinate: Option<f64>,
    pub scale: Option<f64>,
}

impl IfcMapConversionRecord {
    pub fn is_finite_and_valid(&self) -> bool {
        let ok = |v: Option<f64>| v.is_some_and(|x| x.is_finite());
        ok(self.eastings)
            && ok(self.northings)
            && ok(self.orthogonal_height)
            && self.scale.is_none_or(|s| s.is_finite() && s > 0.0)
    }
}

/// Indexed IFC property set entry (`pset_name`, `[(prop_name, raw_value_str_or_empty)]`).
#[derive(Debug, Clone)]
pub struct IfcPsetProp {
    pub pset_id: u64,
    pub pset_name: String,
    pub prop_name: String,
    pub data_type: Option<String>,
    pub value: Option<String>,
}

/// Indexed classification assignment (`system`, `identification/value`).
#[derive(Debug, Clone)]
pub struct IfcClassificationItem {
    pub system: String,
    pub value: String,
}

/// Indexed IFC entity-graph model ready for hygiene and IDS 1.0 evaluation.
#[derive(Debug, Clone)]
pub struct IfcModelIndex {
    pub schema: String,
    pub entity_count: usize,
    pub max_entity_id: u64,
    pub entities: HashMap<u64, StepEntity>,
    pub ordered_ids: Vec<u64>,
    pub products: Vec<IfcIndexedEntity>,
    pub unit_length: Option<String>,
    pub projected_crs: Option<IfcCrsRecord>,
    pub map_conversion: Option<IfcMapConversionRecord>,
    pub psets_by_entity: HashMap<u64, Vec<IfcPsetProp>>,
    pub classifications_by_entity: HashMap<u64, Vec<IfcClassificationItem>>,
    pub materials_by_entity: HashMap<u64, Vec<String>>,
    /// Maps child entity id -> `(parent_entity_id, relation_kind)`.
    pub parent_by_entity: HashMap<u64, (u64, String)>,
}

/// Read and index an ISO-10303-21 `.ifc` file from disk.
pub fn parse_ifc_file(path: &Path) -> Result<IfcModelIndex> {
    let raw = std::fs::read_to_string(path)?;
    parse_ifc_str(&raw)
}

/// Parse and index an ISO-10303-21 `.ifc` string, rejecting malformed/truncated headers cleanly.
pub fn parse_ifc_str(raw: &str) -> Result<IfcModelIndex> {
    let cleaned = strip_step_comments(raw);
    if !cleaned.contains("ISO-10303-21;") {
        return Err(PccError::InvalidData(
            "Malformed IFC STEP file: missing ISO-10303-21; header".into(),
        ));
    }
    if !cleaned.contains("HEADER;") || !cleaned.contains("END-ISO-10303-21;") {
        return Err(PccError::InvalidData(
            "Malformed or truncated IFC STEP file: missing HEADER; or END-ISO-10303-21;".into(),
        ));
    }
    let data_pos = cleaned.find("DATA;").ok_or_else(|| {
        PccError::InvalidData("Malformed IFC STEP file: missing DATA; section".into())
    })?;
    let header_slice = &cleaned[..data_pos];
    let schema = extract_file_schema(header_slice).ok_or_else(|| {
        PccError::InvalidData("Malformed IFC STEP header: missing FILE_SCHEMA".into())
    })?;

    let data_body = &cleaned[data_pos + 5..];
    let endsec_rel = data_body.find("ENDSEC;").ok_or_else(|| {
        PccError::InvalidData("Truncated IFC STEP file: missing DATA ENDSEC;".into())
    })?;
    let data_slice = &data_body[..endsec_rel];

    let mut entities: HashMap<u64, StepEntity> = HashMap::new();
    let mut ordered_ids: Vec<u64> = Vec::new();
    let mut max_entity_id = 0u64;

    scan_statements(data_slice, |id, kind, args| {
        if id > max_entity_id {
            max_entity_id = id;
        }
        ordered_ids.push(id);
        entities.insert(id, StepEntity { id, kind, args });
    });

    let mut unit_length: Option<String> = None;
    let mut projected_crs: Option<IfcCrsRecord> = None;
    let mut map_conversion: Option<IfcMapConversionRecord> = None;
    let mut products: Vec<IfcIndexedEntity> = Vec::new();
    let mut psets_by_entity: HashMap<u64, Vec<IfcPsetProp>> = HashMap::new();
    let mut classifications_by_entity: HashMap<u64, Vec<IfcClassificationItem>> = HashMap::new();
    let mut materials_by_entity: HashMap<u64, Vec<String>> = HashMap::new();
    let mut parent_by_entity: HashMap<u64, (u64, String)> = HashMap::new();

    for &id in &ordered_ids {
        let Some(ent) = entities.get(&id) else {
            continue;
        };
        match ent.kind.as_str() {
            "IFCUNITASSIGNMENT" => {
                if unit_length.is_none() {
                    unit_length = resolve_unit_length(&entities, &ent.args);
                }
            }
            "IFCPROJECTEDCRS" => {
                let a = split_step_args(&ent.args);
                projected_crs = Some(IfcCrsRecord {
                    entity_id: id,
                    name: a.first().and_then(|t| unquote_step_string(t)),
                    geodetic_datum: a.get(2).and_then(|t| unquote_step_string(t)),
                    map_projection: a.get(4).and_then(|t| unquote_step_string(t)),
                    map_zone: a.get(5).and_then(|t| unquote_step_string(t)),
                });
            }
            "IFCMAPCONVERSION" => {
                let a = split_step_args(&ent.args);
                map_conversion = Some(IfcMapConversionRecord {
                    entity_id: id,
                    eastings: a.get(2).and_then(|t| parse_step_f64_raw(t)),
                    northings: a.get(3).and_then(|t| parse_step_f64_raw(t)),
                    orthogonal_height: a.get(4).and_then(|t| parse_step_f64_raw(t)),
                    x_axis_abscissa: a.get(5).and_then(|t| parse_step_f64_raw(t)),
                    x_axis_ordinate: a.get(6).and_then(|t| parse_step_f64_raw(t)),
                    scale: a.get(7).and_then(|t| parse_step_f64_raw(t)),
                });
            }
            "IFCRELDEFINESBYPROPERTIES" => {
                let a = split_step_args(&ent.args);
                if let (Some(objs), Some(pdef_id)) = (
                    a.get(4).map(|t| parse_ref_list(t)),
                    a.get(5).and_then(|t| parse_step_ref(t)),
                ) {
                    let props = resolve_pset_props(&entities, pdef_id);
                    for oid in objs {
                        psets_by_entity
                            .entry(oid)
                            .or_default()
                            .extend(props.clone());
                    }
                }
            }
            "IFCRELASSOCIATESCLASSIFICATION" => {
                let a = split_step_args(&ent.args);
                if let (Some(objs), Some(cls_id)) = (
                    a.get(4).map(|t| parse_ref_list(t)),
                    a.get(5).and_then(|t| parse_step_ref(t)),
                ) {
                    if let Some(item) = resolve_classification(&entities, cls_id) {
                        for oid in objs {
                            classifications_by_entity
                                .entry(oid)
                                .or_default()
                                .push(item.clone());
                        }
                    }
                }
            }
            "IFCRELASSOCIATESMATERIAL" => {
                let a = split_step_args(&ent.args);
                if let (Some(objs), Some(mat_id)) = (
                    a.get(4).map(|t| parse_ref_list(t)),
                    a.get(5).and_then(|t| parse_step_ref(t)),
                ) {
                    let mats = resolve_materials(&entities, mat_id);
                    for oid in objs {
                        materials_by_entity
                            .entry(oid)
                            .or_default()
                            .extend(mats.clone());
                    }
                }
            }
            "IFCRELAGGREGATES" | "IFCRELNESTS" | "IFCRELCONTAINEDINSPATIALSTRUCTURE" => {
                let a = split_step_args(&ent.args);
                let (children_idx, parent_idx) = if ent.kind == "IFCRELCONTAINEDINSPATIALSTRUCTURE"
                {
                    (4usize, 5usize)
                } else {
                    (5usize, 4usize)
                };
                if let (Some(children), Some(parent_id)) = (
                    a.get(children_idx).map(|t| parse_ref_list(t)),
                    a.get(parent_idx).and_then(|t| parse_step_ref(t)),
                ) {
                    for cid in children {
                        parent_by_entity.insert(cid, (parent_id, ent.kind.clone()));
                    }
                }
            }
            _ => {}
        }

        if is_likely_ifc_product(&ent.kind, &ent.args) {
            let a = split_step_args(&ent.args);
            let global_id = a.first().and_then(|t| unquote_step_string(t));
            let name = a.get(2).and_then(|t| unquote_step_string(t));
            let description = a.get(3).and_then(|t| unquote_step_string(t));
            let object_type = a.get(4).and_then(|t| unquote_step_string(t));
            let predefined_type = a.last().and_then(|t| parse_step_enum(t));
            products.push(IfcIndexedEntity {
                id,
                kind: ent.kind.clone(),
                global_id,
                name,
                description,
                object_type,
                predefined_type,
            });
        }
    }

    Ok(IfcModelIndex {
        schema,
        entity_count: entities.len(),
        max_entity_id,
        entities,
        ordered_ids,
        products,
        unit_length,
        projected_crs,
        map_conversion,
        psets_by_entity,
        classifications_by_entity,
        materials_by_entity,
        parent_by_entity,
    })
}

fn strip_step_comments(raw: &str) -> String {
    if !raw.contains("/*") {
        return raw.to_string();
    }
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        if !in_str && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        let ch = raw[i..].chars().next().unwrap();
        if ch == '\'' {
            in_str = !in_str;
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_file_schema(header: &str) -> Option<String> {
    let idx = header.find("FILE_SCHEMA")?;
    let rest = &header[idx..];
    let q1 = rest.find('\'')?;
    let q2 = rest[q1 + 1..].find('\'')?;
    Some(rest[q1 + 1..q1 + 1 + q2].trim().to_ascii_uppercase())
}

fn scan_statements(data: &str, mut cb: impl FnMut(u64, String, String)) {
    let bytes = data.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i] != b'#' {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        i += 1;
        let id_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == id_start {
            continue;
        }
        let Ok(id) = data[id_start..i].parse::<u64>() else {
            continue;
        };
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        let mut in_str = false;
        let stmt_body_start = i;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\'' {
                in_str = !in_str;
            } else if b == b';' && !in_str {
                break;
            }
            i += 1;
        }
        let body = data[stmt_body_start..i].trim();
        let _ = start;
        if let (Some(lp), Some(rp)) = (body.find('('), body.rfind(')')) {
            if rp >= lp {
                let kind = body[..lp].trim().to_ascii_uppercase();
                let args = body[lp + 1..rp].to_string();
                cb(id, kind, args);
            }
        }
        if i < bytes.len() {
            i += 1;
        }
    }
}

fn is_likely_ifc_product(kind: &str, args: &str) -> bool {
    if kind.starts_with("IFCREL")
        || matches!(
            kind,
            "IFCPROPERTYSET"
                | "IFCPROPERTYSINGLEVALUE"
                | "IFCPROPERTYENUMERATEDVALUE"
                | "IFCPROPERTYBOUNDEDVALUE"
                | "IFCOWNERHISTORY"
                | "IFCPERSON"
                | "IFCORGANIZATION"
                | "IFCAPPLICATION"
                | "IFCPERSONANDORGANIZATION"
                | "IFCPROJECTEDCRS"
                | "IFCMAPCONVERSION"
                | "IFCCLASSIFICATION"
                | "IFCCLASSIFICATIONREFERENCE"
                | "IFCMATERIAL"
                | "IFCMATERIALLAYERSET"
                | "IFCMATERIALCONSTITUENTSET"
                | "IFCCONVERSIONBASEDUNIT"
                | "IFCSIUNIT"
                | "IFCDIMENSIONALEXPONENTS"
                | "IFCPOSTALADDRESS"
                | "IFCTELECOMADDRESS"
                | "IFCGEOMETRICREPRESENTATIONCONTEXT"
                | "IFCGEOMETRICREPRESENTATIONSUBCONTEXT"
                | "IFCSHAPEREPRESENTATION"
                | "IFCPRODUCTDEFINITIONSHAPE"
                | "IFCPROPERTYTEMPLATESET"
        )
    {
        return false;
    }
    let trimmed = args.trim_start();
    trimmed.starts_with('\'') && trimmed.contains(',')
}

fn resolve_unit_length(entities: &HashMap<u64, StepEntity>, args: &str) -> Option<String> {
    for uid in parse_ref_list(args) {
        let Some(u) = entities.get(&uid) else {
            continue;
        };
        if !u.args.contains(".LENGTHUNIT.") {
            continue;
        }
        if u.kind == "IFCSIUNIT" {
            if u.args.contains(".MILLI.") {
                return Some("mm".into());
            }
            if u.args.contains(".CENTI.") {
                return Some("cm".into());
            }
            return Some("m".into());
        }
        if u.kind == "IFCCONVERSIONBASEDUNIT" {
            let ua = split_step_args(&u.args);
            let name = ua
                .get(2)
                .and_then(|t| unquote_step_string(t))
                .unwrap_or_default()
                .to_ascii_uppercase();
            if name.contains("US SURVEY") || name.contains("US_SURVEY") {
                return Some("us-ft".into());
            }
            if name.contains("FOOT") || name.contains("FEET") {
                return Some("intl-ft".into());
            }
            return Some(name.to_ascii_lowercase());
        }
    }
    None
}

fn resolve_pset_props(entities: &HashMap<u64, StepEntity>, pset_id: u64) -> Vec<IfcPsetProp> {
    let Some(pset) = entities.get(&pset_id) else {
        return Vec::new();
    };
    if pset.kind != "IFCPROPERTYSET" {
        return Vec::new();
    }
    let pa = split_step_args(&pset.args);
    let pset_name = pa
        .get(2)
        .and_then(|t| unquote_step_string(t))
        .unwrap_or_default();
    let Some(prop_refs) = pa.get(4) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for pid in parse_ref_list(prop_refs) {
        let Some(pent) = entities.get(&pid) else {
            continue;
        };
        if pent.kind != "IFCPROPERTYSINGLEVALUE" {
            continue;
        }
        let a = split_step_args(&pent.args);
        let prop_name = a
            .first()
            .and_then(|t| unquote_step_string(t))
            .unwrap_or_default();
        let (data_type, value) = match a.get(2) {
            Some(tok) => parse_typed_value(tok),
            None => (None, None),
        };
        out.push(IfcPsetProp {
            pset_id,
            pset_name: pset_name.clone(),
            prop_name,
            data_type,
            value,
        });
    }
    out
}

fn resolve_classification(
    entities: &HashMap<u64, StepEntity>,
    cls_id: u64,
) -> Option<IfcClassificationItem> {
    let ent = entities.get(&cls_id)?;
    if ent.kind != "IFCCLASSIFICATIONREFERENCE" {
        return None;
    }
    let a = split_step_args(&ent.args);
    let value = a
        .get(1)
        .and_then(|t| unquote_step_string(t))
        .or_else(|| a.get(2).and_then(|t| unquote_step_string(t)))
        .unwrap_or_default();
    let system = a
        .get(3)
        .and_then(|t| parse_step_ref(t))
        .and_then(|sid| entities.get(&sid))
        .and_then(|se| {
            split_step_args(&se.args)
                .get(2)
                .and_then(|t| unquote_step_string(t))
        })
        .unwrap_or_default();
    Some(IfcClassificationItem { system, value })
}

fn resolve_materials(entities: &HashMap<u64, StepEntity>, mat_id: u64) -> Vec<String> {
    let Some(ent) = entities.get(&mat_id) else {
        return Vec::new();
    };
    let a = split_step_args(&ent.args);
    match ent.kind.as_str() {
        "IFCMATERIAL" => a
            .first()
            .and_then(|t| unquote_step_string(t))
            .into_iter()
            .collect(),
        "IFCMATERIALLAYERSET" | "IFCMATERIALCONSTITUENTSET" => {
            let mut out = Vec::new();
            for r in parse_ref_list(a.first().copied().unwrap_or("")) {
                if let Some(sub) = entities.get(&r) {
                    let sa = split_step_args(&sub.args);
                    if let Some(mid) = sa.first().and_then(|t| parse_step_ref(t)) {
                        out.extend(resolve_materials(entities, mid));
                    }
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

pub(crate) fn split_step_args(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' => in_str = !in_str,
            b'(' if !in_str => depth += 1,
            b')' if !in_str => depth = depth.saturating_sub(1),
            b',' if !in_str && depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start <= s.len() {
        let tail = s[start..].trim();
        if !tail.is_empty() {
            out.push(tail);
        }
    }
    out
}

pub(crate) fn unquote_step_string(tok: &str) -> Option<String> {
    let t = tok.trim();
    if t == "$" || t == "*" {
        return None;
    }
    if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        return Some(decode_step_escapes(&t[1..t.len() - 1]));
    }
    None
}

fn decode_step_escapes(inner: &str) -> String {
    let mut out = inner.replace("''", "'");
    while let Some(s) = out.find("\\X2\\") {
        let Some(rel_e) = out[s + 4..].find("\\X0\\") else {
            break;
        };
        let e = s + 4 + rel_e;
        let hex = &out[s + 4..e];
        let mut units = Vec::new();
        let mut i = 0usize;
        while i + 4 <= hex.len() {
            if let Ok(u) = u16::from_str_radix(&hex[i..i + 4], 16) {
                units.push(u);
            }
            i += 4;
        }
        let decoded = String::from_utf16_lossy(&units);
        out.replace_range(s..e + 4, &decoded);
    }
    out
}

fn parse_typed_value(tok: &str) -> (Option<String>, Option<String>) {
    let t = tok.trim();
    if t == "$" || t == "*" {
        return (None, None);
    }
    if let (Some(lp), Some(rp)) = (t.find('('), t.rfind(')')) {
        if rp > lp {
            let dtype = t[..lp].trim().to_ascii_uppercase();
            let inner = t[lp + 1..rp].trim();
            let val = unquote_step_string(inner).or_else(|| {
                if inner == "$" || inner.is_empty() {
                    None
                } else {
                    Some(inner.to_string())
                }
            });
            return (Some(dtype), val);
        }
    }
    (None, unquote_step_string(t))
}

fn parse_step_enum(tok: &str) -> Option<String> {
    let t = tok.trim();
    if t.starts_with('.') && t.ends_with('.') && t.len() > 2 {
        Some(t[1..t.len() - 1].to_ascii_uppercase())
    } else {
        None
    }
}

pub(crate) fn parse_step_ref(tok: &str) -> Option<u64> {
    tok.trim().strip_prefix('#')?.trim().parse().ok()
}

pub(crate) fn parse_ref_list(raw: &str) -> Vec<u64> {
    raw.trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .filter_map(parse_step_ref)
        .collect()
}

fn parse_step_f64_raw(tok: &str) -> Option<f64> {
    let t = tok.trim();
    if t == "$" || t == "*" {
        return None;
    }
    t.parse::<f64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ifc2x3_ifc4_ifc4x3_with_comments_escapes_and_multiline() {
        for schema in ["IFC2X3", "IFC4", "IFC4X3_ADD2"] {
            let src = format!(
                "ISO-10303-21;\nHEADER;\n/* comment */\nFILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n\
                 #1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n\
                 #2=IFCUNITASSIGNMENT((#1));\n\
                 #3=IFCPROJECTEDCRS('EPSG:26911','NAD83','NAD83','UTM',$,$,#1);\n\
                 #4=IFCMAPCONVERSION(#3,#3,500000.,5200000.,650.,1.,0.,1.);\n\
                 #10=IFCSITE('0000000000000000000001',$,'Site',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\n\
                 #11=IFCSLAB(\n  '1111111111111111111111',$,'Bob''s Slab \\X2\\00B0\\X0\\',$,$,$,$,$,.FLOOR.\n);\n\
                 #12=IFCRELCONTAINEDINSPATIALSTRUCTURE('9999999999999999999991',$,$,$,(#11),#10);\n\
                 #20=IFCPROPERTYSINGLEVALUE('LoadRating',$,IFCREAL(42.5),$);\n\
                 #21=IFCPROPERTYSET('8888888888888888888881',$,'Pset_SlabCommon',$,(#20));\n\
                 #22=IFCRELDEFINESBYPROPERTIES('7777777777777777777771',$,$,$,(#11),#21);\n\
                 #30=IFCCLASSIFICATION($,$,$,'Uniclass',$,$,$);\n\
                 #31=IFCCLASSIFICATIONREFERENCE($,'Ss_25_10','Slab',#30,$,$);\n\
                 #32=IFCRELASSOCIATESCLASSIFICATION('6666666666666666666661',$,$,$,(#11),#31);\n\
                 #40=IFCMATERIAL('Concrete',$,$);\n\
                 #41=IFCRELASSOCIATESMATERIAL('5555555555555555555551',$,$,$,(#11),#40);\n\
                 ENDSEC;\nEND-ISO-10303-21;\n"
            );
            let idx = parse_ifc_str(&src).expect("parse ifc");
            assert_eq!(idx.schema, schema);
            assert_eq!(idx.unit_length.as_deref(), Some("m"));
            assert!(idx.projected_crs.is_some());
            assert!(idx.map_conversion.as_ref().unwrap().is_finite_and_valid());
            let slab = idx.products.iter().find(|p| p.kind == "IFCSLAB").unwrap();
            assert_eq!(slab.name.as_deref(), Some("Bob's Slab °"));
            assert_eq!(slab.predefined_type.as_deref(), Some("FLOOR"));
            assert_eq!(idx.psets_by_entity[&11][0].value.as_deref(), Some("42.5"));
            assert_eq!(idx.classifications_by_entity[&11][0].value, "Ss_25_10");
            assert_eq!(idx.materials_by_entity[&11][0], "Concrete");
            assert_eq!(idx.parent_by_entity[&11].0, 10);
        }
        assert!(parse_ifc_str("NOT A STEP FILE").is_err());
        assert!(parse_ifc_str("ISO-10303-21;HEADER;FILE_SCHEMA(('IFC4'));DATA;").is_err());
    }

    #[test]
    fn indexes_ifcrelnests_parent_for_alignment_segments() {
        let src = "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n\
            #10=IFCALIGNMENTHORIZONTAL('1000000000000000000001',$,'Horiz',$,$,$,$,$);\n\
            #11=IFCALIGNMENTSEGMENT('2000000000000000000001',$,$,$,$,$,$,$);\n\
            #12=IFCRELNESTS('3000000000000000000001',$,$,$,#10,(#11));\n\
            ENDSEC;\nEND-ISO-10303-21;\n";
        let idx = parse_ifc_str(src).expect("parse ifc");
        assert_eq!(idx.parent_by_entity[&11].0, 10);
        assert_eq!(idx.parent_by_entity[&11].1, "IFCRELNESTS");
    }

    #[test]
    fn parses_100k_entities_fast_in_pure_rust() {
        let mut s = String::with_capacity(3_500_000);
        s.push_str("ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n");
        for i in 1..=100_000u64 {
            s.push_str(&format!("#{i}=IFCCARTESIANPOINT((0.,1.,2.));\n"));
        }
        s.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
        let t0 = std::time::Instant::now();
        let idx = parse_ifc_str(&s).expect("100k parse");
        assert_eq!(idx.entity_count, 100_000);
        assert!(
            t0.elapsed().as_secs() < 15,
            "100k STEP parse took {:?}",
            t0.elapsed()
        );
    }
}
