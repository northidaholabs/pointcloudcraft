//! Headless CLI handlers for `pcc ifc-audit` and `pcc ifc-fix` (v1.4 PR 3).

use clap::Args;
use pcc_core::{
    apply_ifc_safe_fixes, audit_ifc_file, bcf_topics_from_ifc_audit, export_bcfzip,
    load_pset_fills, render_ifc_audit_html, write_file_atomic, BcfVersion, IfcAuditOptions,
    IfcAuditReport, IfcCrsFix, IfcFixOptions, IfcFixPatchLog,
};
use serde_json::json;
use std::path::PathBuf;

#[derive(Args, Debug, Clone)]
pub(crate) struct IfcAuditArgs {
    /// Input IFC STEP file (.ifc)
    pub ifc: PathBuf,
    /// Optional buildingSMART IDS 1.0 XML specification (.ids / .xml)
    #[arg(long)]
    pub ids: Option<PathBuf>,
    /// Optional expected linear unit (m | mm | cm | us-ft | intl-ft)
    #[arg(long)]
    pub expected_unit: Option<String>,
    /// Optional JSON audit report output path
    #[arg(long)]
    pub out_json: Option<PathBuf>,
    /// Optional standalone HTML audit report output path
    #[arg(long)]
    pub out_html: Option<PathBuf>,
    /// Optional BCF 2.1/3.0 (.bcfzip) issue deck output path
    #[arg(long)]
    pub bcf_out: Option<PathBuf>,
    /// BCF version when --bcf-out is passed (2.1 or 3.0)
    #[arg(long, default_value = "2.1")]
    pub bcf_version: String,
    /// Maximum failing GUIDs recorded per rule
    #[arg(long, default_value_t = 50)]
    pub max_issues: usize,
}

#[derive(Args, Debug, Clone)]
pub(crate) struct IfcFixArgs {
    /// Input IFC STEP file (.ifc) — never modified in place
    pub ifc: PathBuf,
    /// Output repaired IFC STEP file path (must differ from input)
    #[arg(short, long)]
    pub out: PathBuf,
    /// Deterministically repair duplicate or malformed 22-char GlobalIds
    #[arg(long)]
    pub fix_guids: bool,
    /// Inject IfcProjectedCRS + IfcMapConversion using this CRS label (e.g. EPSG:26911)
    #[arg(long)]
    pub crs: Option<String>,
    /// Map conversion origin as E,N,H (used with --crs)
    #[arg(long)]
    pub origin: Option<String>,
    /// Map conversion scale factor (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    pub scale: f64,
    /// Optional JSON file of PsetFillSpec entries
    #[arg(long)]
    pub pset_json: Option<PathBuf>,
    /// Optional CSV file of PsetFillSpec entries (target,pset_name,prop_name,value)
    #[arg(long)]
    pub pset_csv: Option<PathBuf>,
    /// Optional explicit path for the JSON patch log
    #[arg(long)]
    pub patch_log: Option<PathBuf>,
}

pub(crate) fn run_ifc_audit_core(
    args: &IfcAuditArgs,
) -> Result<IfcAuditReport, Box<dyn std::error::Error>> {
    let report = audit_ifc_file(
        &args.ifc,
        &IfcAuditOptions {
            ids_path: args.ids.clone(),
            expected_unit: args.expected_unit.clone(),
            max_issues_per_rule: args.max_issues,
        },
    )?;
    if let Some(jp) = args.out_json.as_deref() {
        write_file_atomic(jp, &serde_json::to_vec_pretty(&report)?)?;
    }
    if let Some(hp) = args.out_html.as_deref() {
        write_file_atomic(hp, render_ifc_audit_html(&report).as_bytes())?;
    }
    if let Some(bp) = args.bcf_out.as_deref() {
        let topics = bcf_topics_from_ifc_audit(&report, "PointCloudCraft", args.max_issues);
        let ver = BcfVersion::parse_loose(&args.bcf_version);
        export_bcfzip(bp, &topics, ver)?;
    }
    Ok(report)
}

pub(crate) fn run_ifc_audit_cmd(args: IfcAuditArgs) -> Result<(), Box<dyn std::error::Error>> {
    let report = run_ifc_audit_core(&args)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub(crate) fn run_ifc_fix_core(
    args: &IfcFixArgs,
) -> Result<(IfcFixPatchLog, PathBuf), Box<dyn std::error::Error>> {
    let crs_fix = match args.crs.as_deref() {
        Some(crs_name) => {
            let (e, n, h) = match args.origin.as_deref() {
                Some(raw) => {
                    let parts: Vec<f64> = raw
                        .split(',')
                        .map(|s| s.trim().parse::<f64>())
                        .collect::<Result<Vec<_>, _>>()?;
                    if parts.len() != 3 {
                        return Err("--origin must have 3 comma-separated floats: E,N,H".into());
                    }
                    (parts[0], parts[1], parts[2])
                }
                None => (0.0, 0.0, 0.0),
            };
            Some(IfcCrsFix {
                crs_name: crs_name.to_string(),
                geodetic_datum: "UNKNOWN".into(),
                map_projection: "TRANSVERSE_MERCATOR".into(),
                map_zone: String::new(),
                eastings: e,
                northings: n,
                orthogonal_height: h,
                scale: args.scale,
            })
        }
        None => None,
    };

    let mut pset_fills = Vec::new();
    if let Some(pj) = args.pset_json.as_deref() {
        pset_fills.extend(load_pset_fills(pj, false)?);
    }
    if let Some(pc) = args.pset_csv.as_deref() {
        pset_fills.extend(load_pset_fills(pc, true)?);
    }

    let (log, rec_path) = apply_ifc_safe_fixes(
        &args.ifc,
        &args.out,
        &IfcFixOptions {
            fix_guids: args.fix_guids,
            crs_fix,
            pset_fills,
        },
    )?;
    if let Some(pl) = args.patch_log.as_deref() {
        write_file_atomic(pl, &serde_json::to_vec_pretty(&log)?)?;
    }
    Ok((log, rec_path))
}

pub(crate) fn run_ifc_fix_cmd(args: IfcFixArgs) -> Result<(), Box<dyn std::error::Error>> {
    let (log, rec_path) = run_ifc_fix_core(&args)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "patch_log": log,
            "receipt_path": rec_path.display().to_string(),
        }))?
    );
    Ok(())
}
