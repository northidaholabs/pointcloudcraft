//! Pure-Rust buildingSMART **IDS 1.0 XML** parser covering all 6 core facets
//! (`entity`, `attribute`, `property`, `classification`, `material`, `partOf`) plus
//! `simpleValue` and `xs:restriction` (`minInclusive`, `maxInclusive`, `minExclusive`,
//! `maxExclusive`, `enumeration`, `minLength`, `maxLength`, and bounded `pattern`).

use crate::{PccError, Result};
use std::path::Path;

/// Value constraint inside an IDS facet (`simpleValue` or `xs:restriction`).
#[derive(Debug, Clone)]
pub enum IdsValueConstraint {
    Simple(String),
    Restriction(IdsRestriction),
}

#[derive(Debug, Clone, Default)]
pub struct IdsRestriction {
    pub base: Option<String>,
    pub min_inclusive: Option<f64>,
    pub max_inclusive: Option<f64>,
    pub min_exclusive: Option<f64>,
    pub max_exclusive: Option<f64>,
    pub enumeration: Vec<String>,
    pub min_length: Option<usize>,
    pub max_length: Option<usize>,
    pub pattern: Option<String>,
}

impl IdsValueConstraint {
    /// Evaluate whether `candidate` satisfies this constraint (case-sensitive per IDS 1.0).
    pub fn matches(&self, candidate: &str) -> bool {
        match self {
            Self::Simple(expected) => candidate == expected,
            Self::Restriction(r) => {
                if !r.enumeration.is_empty() && !r.enumeration.iter().any(|e| e == candidate) {
                    return false;
                }
                if let Some(min_l) = r.min_length {
                    if candidate.chars().count() < min_l {
                        return false;
                    }
                }
                if let Some(max_l) = r.max_length {
                    if candidate.chars().count() > max_l {
                        return false;
                    }
                }
                if r.min_inclusive.is_some()
                    || r.max_inclusive.is_some()
                    || r.min_exclusive.is_some()
                    || r.max_exclusive.is_some()
                {
                    let Ok(val) = candidate.trim().parse::<f64>() else {
                        return false;
                    };
                    if let Some(lo) = r.min_inclusive {
                        if val < lo {
                            return false;
                        }
                    }
                    if let Some(hi) = r.max_inclusive {
                        if val > hi {
                            return false;
                        }
                    }
                    if let Some(lo) = r.min_exclusive {
                        if val <= lo {
                            return false;
                        }
                    }
                    if let Some(hi) = r.max_exclusive {
                        if val >= hi {
                            return false;
                        }
                    }
                }
                if let Some(pat) = &r.pattern {
                    if !bounded_regex_full_match(pat, candidate) {
                        return false;
                    }
                }
                true
            }
        }
    }
}

/// Core IDS 1.0 facet variants.
#[derive(Debug, Clone)]
pub enum IdsFacet {
    Entity {
        name: IdsValueConstraint,
        predefined_type: Option<IdsValueConstraint>,
    },
    Attribute {
        name: IdsValueConstraint,
        value: Option<IdsValueConstraint>,
    },
    Property {
        property_set: IdsValueConstraint,
        base_name: IdsValueConstraint,
        value: Option<IdsValueConstraint>,
        data_type: Option<String>,
    },
    Classification {
        system: Option<IdsValueConstraint>,
        value: Option<IdsValueConstraint>,
    },
    Material {
        value: Option<IdsValueConstraint>,
    },
    PartOf {
        entity: IdsValueConstraint,
        relation: Option<String>,
    },
}

/// Single `<specification>` rule inside an IDS 1.0 XML file.
#[derive(Debug, Clone)]
pub struct IdsSpecification {
    pub name: String,
    pub ifc_versions: Vec<String>,
    pub applicability: Vec<IdsFacet>,
    pub requirements: Vec<IdsFacet>,
}

/// Parsed IDS 1.0 specification document.
#[derive(Debug, Clone)]
pub struct IdsDocument {
    pub title: String,
    pub specifications: Vec<IdsSpecification>,
}

/// Parse an IDS 1.0 XML file from disk.
pub fn parse_ids_file(path: &Path) -> Result<IdsDocument> {
    let raw = std::fs::read_to_string(path)?;
    parse_ids_xml(&raw)
}

/// Parse an IDS 1.0 XML string (namespace-agnostic `<ids:ids>` or `<ids>`).
pub fn parse_ids_xml(xml: &str) -> Result<IdsDocument> {
    let title = extract_child_text(xml, "title").unwrap_or_else(|| "IDS 1.0 Spec".into());
    let specs_raw = extract_all_blocks(xml, "specification");
    if specs_raw.is_empty() && !xml.contains("specification") {
        return Err(PccError::InvalidData(
            "Invalid IDS 1.0 XML: missing <specification> elements".into(),
        ));
    }
    let mut specifications = Vec::with_capacity(specs_raw.len());
    for (attrs, body) in specs_raw {
        let name = extract_attr(&attrs, "name").unwrap_or_else(|| "Unnamed Spec".into());
        let ifc_versions = extract_attr(&attrs, "ifcVersion")
            .map(|s| {
                s.split_whitespace()
                    .map(|v| v.to_ascii_uppercase())
                    .collect()
            })
            .unwrap_or_default();
        let app_body = extract_all_blocks(&body, "applicability")
            .into_iter()
            .next()
            .map(|(_, b)| b)
            .unwrap_or_default();
        let req_body = extract_all_blocks(&body, "requirements")
            .into_iter()
            .next()
            .map(|(_, b)| b)
            .unwrap_or_default();
        specifications.push(IdsSpecification {
            name,
            ifc_versions,
            applicability: parse_facets(&app_body),
            requirements: parse_facets(&req_body),
        });
    }
    Ok(IdsDocument {
        title,
        specifications,
    })
}

fn parse_facets(body: &str) -> Vec<IdsFacet> {
    let mut out = Vec::new();
    for (tag, attrs, inner) in extract_top_level_children(body) {
        match tag.as_str() {
            "entity" => {
                if let Some(name) = parse_child_constraint(&inner, "name") {
                    out.push(IdsFacet::Entity {
                        name,
                        predefined_type: parse_child_constraint(&inner, "predefinedType"),
                    });
                }
            }
            "attribute" => {
                if let Some(name) = parse_child_constraint(&inner, "name") {
                    out.push(IdsFacet::Attribute {
                        name,
                        value: parse_child_constraint(&inner, "value"),
                    });
                }
            }
            "property" => {
                let data_type = extract_attr(&attrs, "dataType").map(|s| s.to_ascii_uppercase());
                if let (Some(property_set), Some(base_name)) = (
                    parse_child_constraint(&inner, "propertySet"),
                    parse_child_constraint(&inner, "baseName"),
                ) {
                    out.push(IdsFacet::Property {
                        property_set,
                        base_name,
                        value: parse_child_constraint(&inner, "value"),
                        data_type,
                    });
                }
            }
            "classification" => {
                out.push(IdsFacet::Classification {
                    system: parse_child_constraint(&inner, "system"),
                    value: parse_child_constraint(&inner, "value"),
                });
            }
            "material" => {
                out.push(IdsFacet::Material {
                    value: parse_child_constraint(&inner, "value"),
                });
            }
            "partOf" => {
                let relation = extract_attr(&attrs, "relation").map(|s| s.to_ascii_uppercase());
                if let Some(entity) = extract_all_blocks(&inner, "entity")
                    .into_iter()
                    .next()
                    .and_then(|(_, eb)| parse_child_constraint(&eb, "name"))
                {
                    out.push(IdsFacet::PartOf { entity, relation });
                }
            }
            _ => {}
        }
    }
    out
}

/// Extract direct (depth-0) child XML elements as `(local_tag, attrs, inner_xml)`.
fn extract_top_level_children(xml: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let bytes = xml.as_bytes();
    while pos < bytes.len() {
        let Some(lt_rel) = xml[pos..].find('<') else {
            break;
        };
        let lt = pos + lt_rel;
        if xml[lt..].starts_with("</")
            || xml[lt..].starts_with("<!--")
            || xml[lt..].starts_with("<?")
        {
            pos = lt + 2;
            continue;
        }
        let Some(gt_rel) = xml[lt..].find('>') else {
            break;
        };
        let gt = lt + gt_rel;
        let open_inner = &xml[lt + 1..gt];
        let self_close = open_inner.ends_with('/');
        let trimmed = open_inner.trim_end_matches('/').trim();
        let (full_name, attrs) = match trimmed.find(char::is_whitespace) {
            Some(ws) => (&trimmed[..ws], trimmed[ws..].trim()),
            None => (trimmed, ""),
        };
        let local = full_name.rsplit(':').next().unwrap_or(full_name);
        if self_close {
            out.push((local.to_string(), attrs.to_string(), String::new()));
            pos = gt + 1;
            continue;
        }
        let mut depth = 1usize;
        let mut scan = gt + 1;
        let mut end_start = None;
        let mut end_after = gt + 1;
        while scan < bytes.len() && depth > 0 {
            let Some(nlt_rel) = xml[scan..].find('<') else {
                break;
            };
            let nlt = scan + nlt_rel;
            let Some(ngt_rel) = xml[nlt..].find('>') else {
                break;
            };
            let ngt = nlt + ngt_rel;
            let raw_tag = &xml[nlt + 1..ngt];
            if let Some(closing) = raw_tag.strip_prefix('/') {
                let cname = closing.trim().rsplit(':').next().unwrap_or(closing.trim());
                if cname == local {
                    depth -= 1;
                    if depth == 0 {
                        end_start = Some(nlt);
                        end_after = ngt + 1;
                        break;
                    }
                }
            } else if !raw_tag.ends_with('/')
                && !raw_tag.starts_with('!')
                && !raw_tag.starts_with('?')
            {
                let t = raw_tag.trim();
                let oname = t
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .rsplit(':')
                    .next()
                    .unwrap_or("");
                if oname == local {
                    depth += 1;
                }
            }
            scan = ngt + 1;
        }
        if let Some(es) = end_start {
            out.push((
                local.to_string(),
                attrs.to_string(),
                xml[gt + 1..es].to_string(),
            ));
            pos = end_after;
        } else {
            pos = gt + 1;
        }
    }
    out
}

fn parse_child_constraint(xml: &str, tag: &str) -> Option<IdsValueConstraint> {
    let (_, inner) = extract_all_blocks(xml, tag).into_iter().next()?;
    if let Some(simple) = extract_child_text(&inner, "simpleValue") {
        return Some(IdsValueConstraint::Simple(simple));
    }
    if let Some((rattrs, rbody)) = extract_all_blocks(&inner, "restriction").into_iter().next() {
        let mut r = IdsRestriction {
            base: extract_attr(&rattrs, "base"),
            ..Default::default()
        };
        r.min_inclusive = first_attr_f64(&rbody, "minInclusive");
        r.max_inclusive = first_attr_f64(&rbody, "maxInclusive");
        r.min_exclusive = first_attr_f64(&rbody, "minExclusive");
        r.max_exclusive = first_attr_f64(&rbody, "maxExclusive");
        r.min_length = first_attr_f64(&rbody, "minLength").map(|v| v as usize);
        r.max_length = first_attr_f64(&rbody, "maxLength").map(|v| v as usize);
        r.pattern = first_attr_str(&rbody, "pattern");
        for (ea, _) in extract_all_blocks(&rbody, "enumeration") {
            if let Some(v) = extract_attr(&ea, "value") {
                r.enumeration.push(v);
            }
        }
        return Some(IdsValueConstraint::Restriction(r));
    }
    let text = xml_unescape(inner.trim());
    if text.is_empty() {
        None
    } else {
        Some(IdsValueConstraint::Simple(text))
    }
}

fn first_attr_f64(xml: &str, tag: &str) -> Option<f64> {
    first_attr_str(xml, tag)?.trim().parse::<f64>().ok()
}

fn first_attr_str(xml: &str, tag: &str) -> Option<String> {
    let (attrs, _) = extract_all_blocks(xml, tag).into_iter().next()?;
    extract_attr(&attrs, "value")
}

fn extract_child_text(xml: &str, tag: &str) -> Option<String> {
    let (_, body) = extract_all_blocks(xml, tag).into_iter().next()?;
    Some(xml_unescape(body.trim()))
}

fn extract_attr(attrs: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=");
    let pos = attrs.find(&needle)?;
    let rest = attrs[pos + needle.len()..].trim_start();
    let quote = rest.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let inner = &rest[1..];
    let end = inner.find(quote)?;
    Some(xml_unescape(&inner[..end]))
}

/// Namespace-agnostic XML block extractor returning `(opening_attrs, inner_xml)`.
fn extract_all_blocks(xml: &str, local_tag: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    let bytes = xml.as_bytes();
    while pos < bytes.len() {
        let Some(lt_rel) = xml[pos..].find('<') else {
            break;
        };
        let lt = pos + lt_rel;
        if xml[lt..].starts_with("</")
            || xml[lt..].starts_with("<!--")
            || xml[lt..].starts_with("<?")
        {
            pos = lt + 2;
            continue;
        }
        let Some(gt_rel) = xml[lt..].find('>') else {
            break;
        };
        let gt = lt + gt_rel;
        let open_inner = &xml[lt + 1..gt];
        let self_close = open_inner.ends_with('/');
        let trimmed = open_inner.trim_end_matches('/').trim();
        let (full_name, attrs) = match trimmed.find(char::is_whitespace) {
            Some(ws) => (&trimmed[..ws], trimmed[ws..].trim()),
            None => (trimmed, ""),
        };
        let local = full_name.rsplit(':').next().unwrap_or(full_name);
        if local != local_tag {
            pos = gt + 1;
            continue;
        }
        if self_close {
            out.push((attrs.to_string(), String::new()));
            pos = gt + 1;
            continue;
        }
        // Match balanced nested tags with same local name.
        let mut depth = 1usize;
        let mut scan = gt + 1;
        let mut end_start = None;
        let mut end_after = gt + 1;
        while scan < bytes.len() && depth > 0 {
            let Some(nlt_rel) = xml[scan..].find('<') else {
                break;
            };
            let nlt = scan + nlt_rel;
            let Some(ngt_rel) = xml[nlt..].find('>') else {
                break;
            };
            let ngt = nlt + ngt_rel;
            let raw_tag = &xml[nlt + 1..ngt];
            if let Some(closing) = raw_tag.strip_prefix('/') {
                let cname = closing.trim().rsplit(':').next().unwrap_or(closing.trim());
                if cname == local_tag {
                    depth -= 1;
                    if depth == 0 {
                        end_start = Some(nlt);
                        end_after = ngt + 1;
                        break;
                    }
                }
            } else if !raw_tag.ends_with('/')
                && !raw_tag.starts_with('!')
                && !raw_tag.starts_with('?')
            {
                let t = raw_tag.trim();
                let oname = t
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .rsplit(':')
                    .next()
                    .unwrap_or("");
                if oname == local_tag {
                    depth += 1;
                }
            }
            scan = ngt + 1;
        }
        if let Some(es) = end_start {
            out.push((attrs.to_string(), xml[gt + 1..es].to_string()));
            pos = end_after;
        } else {
            pos = gt + 1;
        }
    }
    out
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Safe bounded pure-Rust matcher supporting `^`, `$`, `|`, `.`, `*`, `+`, `?`, `[...]`, `\d`, `\w`.
fn bounded_regex_full_match(pattern: &str, text: &str) -> bool {
    let p = pattern.trim_start_matches('^').trim_end_matches('$');
    let tchars: Vec<char> = text.chars().collect();
    for branch in p.split('|') {
        let mut budget = 10_000usize;
        let bchars: Vec<char> = branch.chars().collect();
        if match_here(&bchars, 0, &tchars, 0, &mut budget) {
            return true;
        }
    }
    false
}

fn match_here(p: &[char], pi: usize, t: &[char], ti: usize, budget: &mut usize) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    if pi >= p.len() {
        return ti == t.len();
    }
    let (atom_end, matcher) = parse_atom(p, pi);
    let quant = p.get(atom_end).copied();
    match quant {
        Some('*') => {
            if match_here(p, atom_end + 1, t, ti, budget) {
                return true;
            }
            if ti < t.len() && matcher(t[ti]) {
                return match_here(p, pi, t, ti + 1, budget);
            }
            false
        }
        Some('+') => {
            let mut k = ti;
            while k < t.len() && matcher(t[k]) {
                k += 1;
                if match_here(p, atom_end + 1, t, k, budget) {
                    return true;
                }
            }
            false
        }
        Some('?') => {
            if match_here(p, atom_end + 1, t, ti, budget) {
                return true;
            }
            ti < t.len() && matcher(t[ti]) && match_here(p, atom_end + 1, t, ti + 1, budget)
        }
        _ => ti < t.len() && matcher(t[ti]) && match_here(p, atom_end, t, ti + 1, budget),
    }
}

fn parse_atom(p: &[char], pi: usize) -> (usize, Box<dyn Fn(char) -> bool>) {
    match p[pi] {
        '.' => (pi + 1, Box::new(|_| true)),
        '\\' if pi + 1 < p.len() => {
            let esc = p[pi + 1];
            let f: Box<dyn Fn(char) -> bool> = match esc {
                'd' => Box::new(|c| c.is_ascii_digit()),
                'w' => Box::new(|c| c.is_ascii_alphanumeric() || c == '_'),
                's' => Box::new(|c| c.is_whitespace()),
                other => Box::new(move |c| c == other),
            };
            (pi + 2, f)
        }
        '[' => {
            let mut j = pi + 1;
            let negate = p.get(j) == Some(&'^');
            if negate {
                j += 1;
            }
            let mut ranges: Vec<(char, char)> = Vec::new();
            while j < p.len() && p[j] != ']' {
                let start = p[j];
                if j + 2 < p.len() && p[j + 1] == '-' && p[j + 2] != ']' {
                    ranges.push((start, p[j + 2]));
                    j += 3;
                } else {
                    ranges.push((start, start));
                    j += 1;
                }
            }
            let end = (j + 1).min(p.len());
            (
                end,
                Box::new(move |c| {
                    let hit = ranges.iter().any(|&(a, b)| c >= a && c <= b);
                    if negate {
                        !hit
                    } else {
                        hit
                    }
                }),
            )
        }
        ch => (pi + 1, Box::new(move |c| c == ch)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_six_ids_facets_and_restrictions() {
        let xml = r#"<ids:ids xmlns:ids="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
          <ids:info><ids:title>Bridge Mandate</ids:title></ids:info>
          <ids:specifications>
            <ids:specification name="Slab Requirements" ifcVersion="IFC4X3_ADD2">
              <ids:applicability>
                <ids:entity><ids:name><ids:simpleValue>IFCSLAB</ids:simpleValue></ids:name></ids:entity>
              </ids:applicability>
              <ids:requirements>
                <ids:attribute><ids:name><ids:simpleValue>Name</ids:simpleValue></ids:name><ids:value><xs:restriction><xs:pattern value="Deck-\d+"/></xs:restriction></ids:value></ids:attribute>
                <ids:property><ids:propertySet><ids:simpleValue>Pset_SlabCommon</ids:simpleValue></ids:propertySet><ids:baseName><ids:simpleValue>LoadRating</ids:simpleValue></ids:baseName><ids:value><xs:restriction><xs:minInclusive value="20"/><xs:maxInclusive value="100"/></xs:restriction></ids:value></ids:property>
                <ids:classification><ids:value><xs:restriction><xs:enumeration value="Ss_25_10"/><xs:enumeration value="Ss_25_20"/></xs:restriction></ids:value></ids:classification>
                <ids:material><ids:value><ids:simpleValue>Concrete</ids:simpleValue></ids:value></ids:material>
                <ids:partOf relation="IFCRELCONTAINEDINSPATIALSTRUCTURE"><ids:entity><ids:name><ids:simpleValue>IFCSITE</ids:simpleValue></ids:name></ids:entity></ids:partOf>
              </ids:requirements>
            </ids:specification>
          </ids:specifications>
        </ids:ids>"#;
        let doc = parse_ids_xml(xml).expect("parse ids");
        assert_eq!(doc.title, "Bridge Mandate");
        assert_eq!(doc.specifications.len(), 1);
        let spec = &doc.specifications[0];
        assert_eq!(spec.applicability.len(), 1);
        assert_eq!(spec.requirements.len(), 5);
        if let IdsFacet::Attribute { value: Some(c), .. } = &spec.requirements[0] {
            assert!(c.matches("Deck-12"));
            assert!(!c.matches("Wall-12"));
        } else {
            panic!("expected attribute facet");
        }
        if let IdsFacet::Property { value: Some(c), .. } = &spec.requirements[1] {
            assert!(c.matches("42.5"));
            assert!(!c.matches("12.0"));
        } else {
            panic!("expected property facet");
        }
    }
}
