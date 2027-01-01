//! Pure-Rust IFC structural hygiene + buildingSMART **IDS 1.0** pre-flight auditor.
//!
//! Emits `pcc.ifc_audit.v1` JSON, standalone HTML table reports, and BCF 2.1/3.0 issue decks
//! (reusing `bcf_export.rs`).

use crate::bcf_export::{deterministic_uuid, BcfCameraPose, BcfTopicInput};
use crate::ids_xml::{parse_ids_file, IdsFacet, IdsSpecification};
use crate::ifc_step_read::{is_valid_ifc_guid, parse_ifc_file, IfcIndexedEntity, IfcModelIndex};
use crate::{sha256_file, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Options controlling [`audit_ifc_file`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfcAuditOptions {
    pub ids_path: Option<PathBuf>,
    pub expected_unit: Option<String>,
    pub max_issues_per_rule: usize,
}

impl Default for IfcAuditOptions {
    fn default() -> Self {
        Self {
            ids_path: None,
            expected_unit: None,
            max_issues_per_rule: 50,
        }
    }
}

/// Built-in structural hygiene violation (runs even with no `.ids` file).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HygieneFinding {
    pub rule: String,
    pub severity: String,
    pub message: String,
    pub count: usize,
    pub sample_guids: Vec<String>,
}

/// Evaluation summary for a single IDS 1.0 `<specification>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdsSpecResult {
    pub name: String,
    pub applicable_count: usize,
    pub passed_count: usize,
    pub failed_count: usize,
    pub sample_failed_guids: Vec<String>,
    pub failure_reasons: Vec<String>,
}

/// Complete `pcc.ifc_audit.v1` audit report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfcAuditReport {
    pub schema: String,
    pub ifc_path: String,
    pub ifc_sha256: Option<String>,
    pub ifc_schema: String,
    pub entity_count: usize,
    pub product_count: usize,
    pub unit_length: Option<String>,
    pub has_projected_crs: bool,
    pub has_map_conversion: bool,
    pub hygiene_findings: Vec<HygieneFinding>,
    pub ids_results: Vec<IdsSpecResult>,
    pub passed: bool,
    pub total_failures: usize,
}

/// Run structural hygiene checks and optional IDS 1.0 XML evaluation on `ifc_path`.
pub fn audit_ifc_file(ifc_path: &Path, opts: &IfcAuditOptions) -> Result<IfcAuditReport> {
    let model = parse_ifc_file(ifc_path)?;
    let sha = sha256_file(ifc_path).ok();
    let ids_doc = match opts.ids_path.as_deref() {
        Some(p) => Some(parse_ids_file(p)?),
        None => None,
    };
    let hygiene_findings = run_hygiene_checks(&model, opts);
    let ids_results = match &ids_doc {
        Some(doc) => doc
            .specifications
            .iter()
            .map(|spec| evaluate_ids_spec(&model, spec, opts.max_issues_per_rule))
            .collect(),
        None => Vec::new(),
    };

    let hygiene_fails: usize = hygiene_findings.iter().map(|h| h.count).sum();
    let ids_fails: usize = ids_results.iter().map(|r| r.failed_count).sum();
    let total_failures = hygiene_fails + ids_fails;

    Ok(IfcAuditReport {
        schema: "pcc.ifc_audit.v1".into(),
        ifc_path: ifc_path.display().to_string(),
        ifc_sha256: sha,
        ifc_schema: model.schema,
        entity_count: model.entity_count,
        product_count: model.products.len(),
        unit_length: model.unit_length,
        has_projected_crs: model.projected_crs.is_some(),
        has_map_conversion: model.map_conversion.is_some(),
        hygiene_findings,
        ids_results,
        passed: total_failures == 0,
        total_failures,
    })
}

fn run_hygiene_checks(model: &IfcModelIndex, opts: &IfcAuditOptions) -> Vec<HygieneFinding> {
    let mut findings = Vec::new();
    let cap = opts.max_issues_per_rule.max(1);

    // 1. Duplicate & malformed GUIDs
    let mut guid_counts: HashMap<String, usize> = HashMap::new();
    let mut malformed: Vec<String> = Vec::new();
    for p in &model.products {
        let Some(g) = &p.global_id else {
            malformed.push(format!("#{} (missing)", p.id));
            continue;
        };
        if !is_valid_ifc_guid(g) {
            malformed.push(g.clone());
        } else {
            *guid_counts.entry(g.clone()).or_insert(0) += 1;
        }
    }
    let dups: Vec<String> = guid_counts
        .into_iter()
        .filter(|(_, c)| *c > 1)
        .map(|(g, _)| g)
        .collect();
    if !dups.is_empty() {
        findings.push(HygieneFinding {
            rule: "duplicate_guid".into(),
            severity: "error".into(),
            message: format!(
                "{} duplicate IfcGloballyUniqueId value(s) detected",
                dups.len()
            ),
            count: dups.len(),
            sample_guids: dups.into_iter().take(cap).collect(),
        });
    }
    if !malformed.is_empty() {
        findings.push(HygieneFinding {
            rule: "malformed_guid".into(),
            severity: "error".into(),
            message: format!(
                "{} malformed or missing IfcGloballyUniqueId value(s)",
                malformed.len()
            ),
            count: malformed.len(),
            sample_guids: malformed.into_iter().take(cap).collect(),
        });
    }

    // 2. Missing or non-finite CRS / IfcMapConversion
    let crs_ok = model.projected_crs.is_some();
    let mc_ok = model
        .map_conversion
        .as_ref()
        .is_some_and(|mc| mc.is_finite_and_valid());
    if !crs_ok || !mc_ok {
        findings.push(HygieneFinding {
            rule: "missing_or_non_finite_crs".into(),
            severity: "error".into(),
            message: "Missing or non-finite IfcProjectedCRS / IfcMapConversion georeferencing"
                .into(),
            count: 1,
            sample_guids: Vec::new(),
        });
    }

    // 3. Unit mismatch (when expected_unit is provided)
    if let Some(expected) = opts.expected_unit.as_deref() {
        let norm_exp = expected.trim().to_ascii_lowercase();
        let actual = model
            .unit_length
            .as_deref()
            .unwrap_or("missing")
            .to_ascii_lowercase();
        if actual != norm_exp {
            findings.push(HygieneFinding {
                rule: "unit_mismatch".into(),
                severity: "error".into(),
                message: format!("Expected length unit '{}', found '{}'", norm_exp, actual),
                count: 1,
                sample_guids: Vec::new(),
            });
        }
    }

    // 4. Orphan elements (IfcProduct excluding IfcProject/IfcSite with no spatial parent)
    let orphans: Vec<String> = model
        .products
        .iter()
        .filter(|p| {
            p.kind != "IFCPROJECT"
                && p.kind != "IFCSITE"
                && !model.parent_by_entity.contains_key(&p.id)
        })
        .map(|p| p.global_id.clone().unwrap_or_else(|| format!("#{}", p.id)))
        .collect();
    if !orphans.is_empty() {
        findings.push(HygieneFinding {
            rule: "orphan_element".into(),
            severity: "warning".into(),
            message: format!(
                "{} element(s) lack an IfcRelContainedInSpatialStructure, IfcRelAggregates, or IfcRelNests parent",
                orphans.len()
            ),
            count: orphans.len(),
            sample_guids: orphans.into_iter().take(cap).collect(),
        });
    }

    // 5. Empty Pset_* values
    let mut empty_psets: Vec<String> = Vec::new();
    for (&eid, props) in &model.psets_by_entity {
        for pr in props {
            if pr.pset_name.starts_with("Pset_")
                && pr.value.as_deref().is_none_or(|v| v.trim().is_empty())
            {
                let guid = model
                    .products
                    .iter()
                    .find(|p| p.id == eid)
                    .and_then(|p| p.global_id.clone())
                    .unwrap_or_else(|| format!("#{}", eid));
                empty_psets.push(format!("{}:{}.{}", guid, pr.pset_name, pr.prop_name));
            }
        }
    }
    if !empty_psets.is_empty() {
        findings.push(HygieneFinding {
            rule: "empty_pset_value".into(),
            severity: "warning".into(),
            message: format!(
                "{} empty Pset_* property value(s) detected",
                empty_psets.len()
            ),
            count: empty_psets.len(),
            sample_guids: empty_psets.into_iter().take(cap).collect(),
        });
    }

    findings
}

fn evaluate_ids_spec(
    model: &IfcModelIndex,
    spec: &IdsSpecification,
    max_issues: usize,
) -> IdsSpecResult {
    let mut applicable = 0usize;
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut failed_guids = Vec::new();
    let mut reasons = Vec::new();

    for prod in &model.products {
        let matches_app = spec
            .applicability
            .iter()
            .all(|f| facet_matches(model, prod, f));
        if !matches_app {
            continue;
        }
        applicable += 1;
        let mut ok = true;
        for req in &spec.requirements {
            if !facet_matches(model, prod, req) {
                ok = false;
                if reasons.len() < max_issues {
                    reasons.push(format!(
                        "{} failed requirement {:?}",
                        prod.global_id.as_deref().unwrap_or("?"),
                        facet_label(req)
                    ));
                }
            }
        }
        if ok {
            passed += 1;
        } else {
            failed += 1;
            if failed_guids.len() < max_issues {
                failed_guids.push(
                    prod.global_id
                        .clone()
                        .unwrap_or_else(|| format!("#{}", prod.id)),
                );
            }
        }
    }

    IdsSpecResult {
        name: spec.name.clone(),
        applicable_count: applicable,
        passed_count: passed,
        failed_count: failed,
        sample_failed_guids: failed_guids,
        failure_reasons: reasons,
    }
}

fn facet_label(f: &IdsFacet) -> &'static str {
    match f {
        IdsFacet::Entity { .. } => "entity",
        IdsFacet::Attribute { .. } => "attribute",
        IdsFacet::Property { .. } => "property",
        IdsFacet::Classification { .. } => "classification",
        IdsFacet::Material { .. } => "material",
        IdsFacet::PartOf { .. } => "partOf",
    }
}

fn facet_matches(model: &IfcModelIndex, prod: &IfcIndexedEntity, facet: &IdsFacet) -> bool {
    match facet {
        IdsFacet::Entity {
            name,
            predefined_type,
        } => {
            if !name.matches(&prod.kind) {
                return false;
            }
            if let Some(pt) = predefined_type {
                return prod
                    .predefined_type
                    .as_deref()
                    .is_some_and(|v| pt.matches(v));
            }
            true
        }
        IdsFacet::Attribute { name, value } => {
            let attr_val = if name.matches("Name") {
                prod.name.as_deref()
            } else if name.matches("Description") {
                prod.description.as_deref()
            } else if name.matches("ObjectType") {
                prod.object_type.as_deref()
            } else if name.matches("GlobalId") {
                prod.global_id.as_deref()
            } else {
                None
            };
            let Some(v) = attr_val else { return false };
            value.as_ref().is_none_or(|c| c.matches(v))
        }
        IdsFacet::Property {
            property_set,
            base_name,
            value,
            data_type,
        } => {
            let Some(props) = model.psets_by_entity.get(&prod.id) else {
                return false;
            };
            props.iter().any(|pr| {
                property_set.matches(&pr.pset_name)
                    && base_name.matches(&pr.prop_name)
                    && data_type
                        .as_deref()
                        .is_none_or(|dt| pr.data_type.as_deref() == Some(dt))
                    && value
                        .as_ref()
                        .is_none_or(|c| pr.value.as_deref().is_some_and(|v| c.matches(v)))
            })
        }
        IdsFacet::Classification { system, value } => {
            let Some(items) = model.classifications_by_entity.get(&prod.id) else {
                return false;
            };
            items.iter().any(|it| {
                system.as_ref().is_none_or(|s| s.matches(&it.system))
                    && value.as_ref().is_none_or(|v| v.matches(&it.value))
            })
        }
        IdsFacet::Material { value } => {
            let Some(mats) = model.materials_by_entity.get(&prod.id) else {
                return false;
            };
            if mats.is_empty() {
                return false;
            }
            value
                .as_ref()
                .is_none_or(|c| mats.iter().any(|m| c.matches(m)))
        }
        IdsFacet::PartOf { entity, relation } => {
            let Some((pid, rel_kind)) = model.parent_by_entity.get(&prod.id) else {
                return false;
            };
            if let Some(rel) = relation {
                if rel_kind != rel {
                    return false;
                }
            }
            model
                .entities
                .get(pid)
                .is_some_and(|pe| entity.matches(&pe.kind))
        }
    }
}

/// Render a self-contained HTML pre-flight audit report.
pub fn render_ifc_audit_html(report: &IfcAuditReport) -> String {
    let esc = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };
    let mut out = String::new();
    out.push_str("<!doctype html><html><head><meta charset=\"utf-8\"><title>PointCloudCraft IFC / IDS Audit</title>");
    out.push_str("<style>body{font-family:system-ui,sans-serif;background:#0f141a;color:#e6edf3;padding:24px}table{border-collapse:collapse;width:100%;margin-top:12px}th,td{border:1px solid #30363d;padding:8px;text-align:left}th{background:#161b22}.pass{color:#3fb950}.fail{color:#f85149}</style></head><body>");
    out.push_str(&format!(
        "<h1>IFC / IDS Pre-Flight Audit — <span class=\"{}\">{}</span></h1>",
        if report.passed { "pass" } else { "fail" },
        if report.passed { "PASS" } else { "FAIL" }
    ));
    out.push_str(&format!(
        "<p>Schema: <b>{}</b> | Entities: <b>{}</b> | Products: <b>{}</b> | Unit: <b>{}</b> | CRS: <b>{}</b></p>",
        esc(&report.ifc_schema),
        report.entity_count,
        report.product_count,
        esc(report.unit_length.as_deref().unwrap_or("missing")),
        if report.has_projected_crs && report.has_map_conversion {
            "present"
        } else {
            "missing"
        }
    ));
    out.push_str("<h2>Structural Hygiene</h2><table><tr><th>Rule</th><th>Severity</th><th>Count</th><th>Message</th></tr>");
    for h in &report.hygiene_findings {
        out.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            esc(&h.rule),
            esc(&h.severity),
            h.count,
            esc(&h.message)
        ));
    }
    out.push_str("</table><h2>IDS 1.0 Specifications</h2><table><tr><th>Specification</th><th>Applicable</th><th>Passed</th><th>Failed</th></tr>");
    for s in &report.ids_results {
        out.push_str(&format!(
            "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
            esc(&s.name),
            s.applicable_count,
            s.passed_count,
            s.failed_count
        ));
    }
    out.push_str("</table></body></html>\n");
    out
}

/// Convert failing hygiene & IDS findings into BCF topics for downstream BIM issue tracking.
pub fn bcf_topics_from_ifc_audit(
    report: &IfcAuditReport,
    author: &str,
    max_topics: usize,
) -> Vec<BcfTopicInput> {
    let mut out = Vec::new();
    let cam = BcfCameraPose {
        position_world: [20.0, -20.0, 15.0],
        direction: [-0.6, 0.6, -0.45],
        up: [0.0, 0.0, 1.0],
        fov_deg: 55.0,
    };
    for h in &report.hygiene_findings {
        if out.len() >= max_topics {
            break;
        }
        out.push(BcfTopicInput {
            guid: deterministic_uuid(&format!("audit:hygiene:{}:{}", h.rule, h.count)),
            title: format!("[Hygiene] {} ({})", h.rule, h.count),
            description: format!(
                "{}\nIFC Schema: {}\nReceipt SHA-256: {}",
                h.message,
                report.ifc_schema,
                report.ifc_sha256.as_deref().unwrap_or("none")
            ),
            status: "Open".into(),
            author: author.to_string(),
            element_guids: h
                .sample_guids
                .iter()
                .filter(|g| is_valid_ifc_guid(g))
                .cloned()
                .collect(),
            deviation_m: None,
            camera: cam,
            snapshot_png: None,
        });
    }
    for s in report.ids_results.iter().filter(|r| r.failed_count > 0) {
        if out.len() >= max_topics {
            break;
        }
        out.push(BcfTopicInput {
            guid: deterministic_uuid(&format!("audit:ids:{}:{}", s.name, s.failed_count)),
            title: format!("[IDS] {} ({} failed)", s.name, s.failed_count),
            description: format!(
                "IDS specification '{}' failed {} of {} applicable element(s).\n{}",
                s.name,
                s.failed_count,
                s.applicable_count,
                s.failure_reasons.join("\n")
            ),
            status: "Open".into(),
            author: author.to_string(),
            element_guids: s
                .sample_failed_guids
                .iter()
                .filter(|g| is_valid_ifc_guid(g))
                .cloned()
                .collect(),
            deviation_m: None,
            camera: cam,
            snapshot_png: None,
        });
    }
    out
}
