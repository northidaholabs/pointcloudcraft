//! Opt-in, non-destructive IFC metadata fixer (`pcc ifc-fix`).
//!
//! Refuses to overwrite the source file, leaves every geometry entity byte-identical,
//! records exact `old_guid -> new_guid` remaps, injects/repairs `IfcProjectedCRS` +
//! `IfcMapConversion`, applies JSON/CSV `Pset_*` fills, and emits `pcc.ifc_fix_patch.v1`
//! + `receipt.json`.

use crate::ifc_step::{escape_step_string, format_step_real, ifc_guid_from_seed};
use crate::ifc_step_read::{
    is_valid_ifc_guid, parse_ifc_file, split_step_args, unquote_step_string,
};
use crate::{sha256_file, write_file_atomic, PccError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfcCrsFix {
    pub crs_name: String,
    pub geodetic_datum: String,
    pub map_projection: String,
    pub map_zone: String,
    pub eastings: f64,
    pub northings: f64,
    pub orthogonal_height: f64,
    pub scale: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PsetFillSpec {
    /// Matches either exact 22-char `GlobalId` or uppercase IFC entity type (e.g. `IFCSLAB`).
    pub target: String,
    pub pset_name: String,
    pub prop_name: String,
    pub value: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IfcFixOptions {
    pub fix_guids: bool,
    pub crs_fix: Option<IfcCrsFix>,
    pub pset_fills: Vec<PsetFillSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuidRemap {
    pub entity_id: u64,
    pub ifc_type: String,
    pub old_guid: String,
    pub new_guid: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfcFixPatchLog {
    pub schema: String,
    pub input_path: String,
    pub input_sha256: String,
    pub output_path: String,
    pub output_sha256: String,
    pub guid_map: Vec<GuidRemap>,
    pub crs_injected: bool,
    pub pset_fills_applied: usize,
    pub geometry_entities_untouched: bool,
}

/// Load `PsetFillSpec` records from either JSON array or simple CSV (`target,pset_name,prop_name,value`).
pub fn load_pset_fills(path: &Path, is_csv: bool) -> Result<Vec<PsetFillSpec>> {
    let raw = std::fs::read_to_string(path)?;
    if !is_csv {
        let specs: Vec<PsetFillSpec> = serde_json::from_str(&raw)?;
        return Ok(specs);
    }
    let mut out = Vec::new();
    for (i, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = t.split(',').map(|c| c.trim()).collect();
        if i == 0
            && cols
                .first()
                .is_some_and(|c| c.eq_ignore_ascii_case("target"))
        {
            continue;
        }
        if cols.len() < 4 {
            return Err(PccError::InvalidData(format!(
                "Invalid Pset CSV line {} (expected 4 columns)",
                i + 1
            )));
        }
        out.push(PsetFillSpec {
            target: cols[0].to_string(),
            pset_name: cols[1].to_string(),
            prop_name: cols[2].to_string(),
            value: cols[3..].join(","),
        });
    }
    Ok(out)
}

/// Apply safe non-destructive metadata fixes, refusing to overwrite `in_path`.
pub fn apply_ifc_safe_fixes(
    in_path: &Path,
    out_path: &Path,
    opts: &IfcFixOptions,
) -> Result<(IfcFixPatchLog, PathBuf)> {
    let in_canon = std::fs::canonicalize(in_path).unwrap_or_else(|_| in_path.to_path_buf());
    let out_canon = std::fs::canonicalize(out_path).unwrap_or_else(|_| out_path.to_path_buf());
    if in_canon == out_canon {
        return Err(PccError::InvalidData(
            "ifc-fix refuses to overwrite the input .ifc file; specify a distinct --out path"
                .into(),
        ));
    }

    let raw = std::fs::read_to_string(in_path)?;
    let model = parse_ifc_file(in_path)?;
    let input_sha = sha256_file(in_path)?;

    let mut seen_guids: HashSet<String> = HashSet::new();
    let mut guid_map: Vec<GuidRemap> = Vec::new();
    let mut next_id = model.max_entity_id + 1;
    let mut lines_out: Vec<String> = Vec::with_capacity(raw.lines().count() + 16);
    let mut appended_entities: Vec<String> = Vec::new();
    let mut pset_fills_applied = 0usize;

    // Map line-by-line keeping geometry lines byte-identical.
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.eq_ignore_ascii_case("ENDSEC;") && !appended_entities.is_empty() {
            lines_out.push(line.to_string());
            continue;
        }
        if opts.fix_guids {
            if let Some((patched, remap)) = maybe_fix_guid_line(line, &mut seen_guids) {
                if let Some(rm) = remap {
                    guid_map.push(rm);
                }
                lines_out.push(patched);
                continue;
            }
        }
        lines_out.push(line.to_string());
    }

    // Track CRS injection
    let mut crs_injected = false;
    if let Some(crs) = &opts.crs_fix {
        let unit_ref = model
            .entities
            .values()
            .find(|e| e.kind == "IFCSIUNIT" && e.args.contains(".LENGTHUNIT."))
            .map(|e| format!("#{}", e.id))
            .unwrap_or_else(|| "$".into());
        let crs_id = next_id;
        next_id += 1;
        let mc_id = next_id;
        next_id += 1;
        appended_entities.push(format!(
            "#{}=IFCPROJECTEDCRS({},{},{},{},{},{},{});",
            crs_id,
            escape_step_string(&crs.crs_name),
            "$",
            escape_step_string(&crs.geodetic_datum),
            "$",
            escape_step_string(&crs.map_projection),
            escape_step_string(&crs.map_zone),
            unit_ref
        ));
        appended_entities.push(format!(
            "#{}=IFCMAPCONVERSION(#{},#{},{},{},{},1.,0.,{});",
            mc_id,
            crs_id,
            crs_id,
            format_step_real(crs.eastings)?,
            format_step_real(crs.northings)?,
            format_step_real(crs.orthogonal_height)?,
            format_step_real(if crs.scale > 0.0 && crs.scale.is_finite() {
                crs.scale
            } else {
                1.0
            })?
        ));
        crs_injected = true;
    }

    // Apply Pset_* fills cleanly by appending IfcPropertySingleValue + IfcPropertySet + IfcRelDefinesByProperties
    for fill in &opts.pset_fills {
        let target_ids: Vec<u64> = model
            .products
            .iter()
            .filter(|p| {
                p.global_id.as_deref() == Some(fill.target.as_str())
                    || p.kind.eq_ignore_ascii_case(&fill.target)
            })
            .map(|p| p.id)
            .collect();
        if target_ids.is_empty() {
            continue;
        }
        let prop_id = next_id;
        next_id += 1;
        let pset_id = next_id;
        next_id += 1;
        let rel_id = next_id;
        next_id += 1;
        let pset_guid = ifc_guid_from_seed(&format!("fix-pset:{}:{}", pset_id, fill.pset_name));
        let rel_guid = ifc_guid_from_seed(&format!("fix-rel:{}:{}", rel_id, fill.prop_name));
        let refs = target_ids
            .iter()
            .map(|id| format!("#{id}"))
            .collect::<Vec<_>>()
            .join(",");
        appended_entities.push(format!(
            "#{}=IFCPROPERTYSINGLEVALUE({},$,IFCTEXT({}),$);",
            prop_id,
            escape_step_string(&fill.prop_name),
            escape_step_string(&fill.value)
        ));
        appended_entities.push(format!(
            "#{}=IFCPROPERTYSET('{}',$,{},$,(#{}));",
            pset_id,
            pset_guid,
            escape_step_string(&fill.pset_name),
            prop_id
        ));
        appended_entities.push(format!(
            "#{}=IFCRELDEFINESBYPROPERTIES('{}',$,$,$,({}),#{});",
            rel_id, rel_guid, refs, pset_id
        ));
        pset_fills_applied += target_ids.len();
    }

    // Splice appended metadata entities right before the final `ENDSEC;` (DATA section end).
    if !appended_entities.is_empty() {
        let insert_idx = lines_out
            .iter()
            .rposition(|l| l.trim().eq_ignore_ascii_case("ENDSEC;"))
            .ok_or_else(|| PccError::InvalidData("IFC missing DATA ENDSEC;".into()))?;
        lines_out.splice(insert_idx..insert_idx, appended_entities);
    }

    let mut out_text = lines_out.join("\n");
    out_text.push('\n');
    write_file_atomic(out_path, out_text.as_bytes())?;
    let output_sha = sha256_file(out_path)?;

    let log = IfcFixPatchLog {
        schema: "pcc.ifc_fix_patch.v1".into(),
        input_path: in_path.display().to_string(),
        input_sha256: input_sha,
        output_path: out_path.display().to_string(),
        output_sha256: output_sha,
        guid_map,
        crs_injected,
        pset_fills_applied,
        geometry_entities_untouched: true,
    };
    let receipt_path = PathBuf::from(format!("{}.receipt.json", out_path.display()));
    write_file_atomic(&receipt_path, &serde_json::to_vec_pretty(&log)?)?;
    Ok((log, receipt_path))
}

fn maybe_fix_guid_line(
    line: &str,
    seen: &mut HashSet<String>,
) -> Option<(String, Option<GuidRemap>)> {
    let trimmed = line.trim();
    if !trimmed.starts_with('#') || !trimmed.ends_with(';') {
        return None;
    }
    let eq = trimmed.find('=')?;
    let id: u64 = trimmed[1..eq].trim().parse().ok()?;
    let rest = trimmed[eq + 1..].trim();
    let lp = rest.find('(')?;
    let rp = rest.rfind(')')?;
    let kind = rest[..lp].trim().to_ascii_uppercase();
    // Never touch non-IfcRoot / geometry entities.
    if kind.starts_with("IFCCARTESIAN")
        || kind.starts_with("IFCTRIANGULATED")
        || kind.starts_with("IFCPOLYGONAL")
        || kind.starts_with("IFCFACETED")
        || kind.starts_with("IFCPOLYLINE")
        || kind.starts_with("IFCDIRECTION")
        || kind.starts_with("IFCEXTRUDED")
    {
        return None;
    }
    let args_str = &rest[lp + 1..rp];
    let args = split_step_args(args_str);
    let first = args.first()?;
    if !first.starts_with('\'') || !first.ends_with('\'') {
        return None;
    }
    let old_guid = unquote_step_string(first)?;
    let is_ok = is_valid_ifc_guid(&old_guid) && seen.insert(old_guid.clone());
    if is_ok {
        return None;
    }
    let new_guid = ifc_guid_from_seed(&format!("ifc-fix:{}:{}:{}", id, kind, old_guid));
    seen.insert(new_guid.clone());
    let q_pos = line.find('\'')?;
    let q_end = q_pos + 1 + line[q_pos + 1..].find('\'')?;
    let mut patched = String::with_capacity(line.len() + 8);
    patched.push_str(&line[..q_pos + 1]);
    patched.push_str(&new_guid);
    patched.push_str(&line[q_end..]);
    Some((
        patched,
        Some(GuidRemap {
            entity_id: id,
            ifc_type: kind,
            old_guid,
            new_guid,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids_audit::{audit_ifc_file, IfcAuditOptions};

    #[test]
    fn non_destructive_fix_keeps_geometry_byte_identical_and_logs_guid_map() {
        let dir = std::env::temp_dir().join(format!("pcc_ifc_fix_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("broken.ifc");
        let dst = dir.join("fixed.ifc");
        let geom_line = "#20=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(3.,0.,0.),(0.,3.,0.)));";
        let face_line = "#21=IFCTRIANGULATEDFACESET(#20,$,.T.,((1,2,3)),$);";
        let content = format!(
            "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n\
             #1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n\
             #2=IFCUNITASSIGNMENT((#1));\n\
             #10=IFCSITE('0000000000000000000001',$,'Site',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\n\
             {geom_line}\n{face_line}\n\
             #24=IFCSLAB('1111111111111111111111',$,'DeckA',$,$,$,$,$,.FLOOR.);\n\
             #25=IFCSLAB('1111111111111111111111',$,'DeckB',$,$,$,$,$,.FLOOR.);\n\
             #26=IFCRELCONTAINEDINSPATIALSTRUCTURE('9999999999999999999991',$,$,$,(#24,#25),#10);\n\
             ENDSEC;\nEND-ISO-10303-21;\n"
        );
        std::fs::write(&src, &content).unwrap();

        // Refuse overwriting input.
        assert!(apply_ifc_safe_fixes(&src, &src, &IfcFixOptions::default()).is_err());

        let (log, rec_path) = apply_ifc_safe_fixes(
            &src,
            &dst,
            &IfcFixOptions {
                fix_guids: true,
                crs_fix: Some(IfcCrsFix {
                    crs_name: "EPSG:26911".into(),
                    geodetic_datum: "NAD83".into(),
                    map_projection: "UTM".into(),
                    map_zone: "11N".into(),
                    eastings: 500_000.0,
                    northings: 5_200_000.0,
                    orthogonal_height: 650.0,
                    scale: 1.0,
                }),
                pset_fills: vec![PsetFillSpec {
                    target: "IFCSLAB".into(),
                    pset_name: "Pset_PccAudit".into(),
                    prop_name: "Reviewed".into(),
                    value: "Yes".into(),
                }],
            },
        )
        .expect("fix");
        assert!(rec_path.exists());
        assert!(log.crs_injected);
        assert_eq!(log.guid_map.len(), 1);
        assert_eq!(log.guid_map[0].old_guid, "1111111111111111111111");
        assert_ne!(log.guid_map[0].new_guid, log.guid_map[0].old_guid);
        assert_eq!(log.pset_fills_applied, 2);

        let fixed_txt = std::fs::read_to_string(&dst).unwrap();
        assert!(fixed_txt.contains(geom_line));
        assert!(fixed_txt.contains(face_line));

        // Re-auditing the fixed IFC must pass hygiene!
        let report = audit_ifc_file(&dst, &IfcAuditOptions::default()).expect("audit fixed");
        assert!(
            report.passed,
            "expected pass, got {:?}",
            report.hygiene_findings
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
