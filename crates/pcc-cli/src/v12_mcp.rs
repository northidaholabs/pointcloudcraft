//! MCP tool schemas and headless/live dispatchers for PointCloudCraft v1.2 features.

use pcc_core::{
    align_cloud_helmert, align_icp_point_to_plane, apply_vertical_bias_to_cloud,
    classify_ground_csf_no_deltas, evaluate_gcps_with_tolerance, export_cloud_las_laz,
    parse_correspondences_csv, parse_gcp_csv, receipt_path_for_export, send_control_request,
    sha256_file, validate_export_path, write_export_receipt_with_meta, CsfParams,
    ExportReceiptMeta, GcpCoordOrder, IcpParams, PointCloud, QaQueue, SurveyExportFormat,
    DEFAULT_GCP_SEARCH_RADIUS, DEFAULT_GCP_TOLERANCE,
};
use serde_json::{json, Value};
use std::path::PathBuf;

pub(crate) fn v12_mcp_tool_defs() -> Vec<Value> {
    vec![
        json!({
            "name": "pcc_classify_ground",
            "description": "Classify raw/unclassified point clouds into ASPRS Ground (2) vs Non-Ground using the pure-Rust Cloth Simulation Filter (CSF). Pass path+out (with live!=true) for headless LAZ/LAS output + receipt.json, or omit path / pass live:true to classify the live PointCloudCraft window undoably.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional input .las/.laz path (headless mode)" },
                    "out": { "type": "string", "description": "Output .laz/.las path (required for headless mode)" },
                    "cloth_resolution": { "type": "number", "description": "Cloth grid spacing (0.1..=50.0, default 1.0)" },
                    "rigidness": { "type": "integer", "minimum": 1, "maximum": 3, "description": "1=steep, 2=relief, 3=flat" },
                    "class_threshold": { "type": "number", "description": "Vertical ground threshold above cloth (default 0.5)" },
                    "max_iterations": { "type": "integer", "description": "Max CSF iterations (default 500)" },
                    "non_ground_class": { "type": "integer", "description": "ASPRS class for non-ground returns (default 1)" },
                    "preserve_existing_non_ground": { "type": "boolean" },
                    "slope_smooth": { "type": "boolean" },
                    "use_slice": { "type": "boolean", "description": "Restrict to active 3D slice box in live mode" },
                    "live": { "type": "boolean", "description": "Force routing to live window" }
                }
            }
        }),
        json!({
            "name": "pcc_align",
            "description": "Apply vertical datum shift (dz or GCP bias), 3D Helmert/rigid control registration, or voxelized point-to-plane ICP alignment, recording before/after RMSE and transform provenance in receipt.json.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional input .las/.laz path (headless mode)" },
                    "out": { "type": "string", "description": "Output .laz/.las path (required for headless mode)" },
                    "dz": { "type": "number", "description": "Manual vertical shift ΔZ" },
                    "apply_gcp_bias": { "type": "boolean", "description": "Live mode: apply -mean_dz from loaded GCP Check-Shots" },
                    "gcp": { "type": "string", "description": "Headless mode: GCP check-shot CSV path to compute and remove mean ΔZ bias" },
                    "order": { "type": "string", "description": "GCP coordinate order: auto|pnezd|penzd" },
                    "radius": { "type": "number", "description": "GCP horizontal search radius" },
                    "correspondences": { "type": "string", "description": "Control correspondences CSV (id,sx,sy,sz,tx,ty,tz) for Helmert/rigid registration" },
                    "allow_scale": { "type": "boolean", "description": "Enable 7-parameter Helmert similarity (uniform scale)" },
                    "reference": { "type": "string", "description": "Reference .las/.laz cloud path for point-to-plane ICP" },
                    "voxel_size": { "type": "number" },
                    "max_correspondence_dist": { "type": "number" },
                    "max_iterations": { "type": "integer" },
                    "live": { "type": "boolean" }
                }
            }
        }),
    ]
}

fn infer_fmt(path: &std::path::Path) -> SurveyExportFormat {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("las"))
    {
        SurveyExportFormat::Las
    } else {
        SurveyExportFormat::Laz
    }
}

pub(crate) fn try_handle_v12_mcp_tool(
    name: &str,
    args: &Value,
    port: u16,
) -> Option<Result<Value, String>> {
    match name {
        "pcc_classify_ground" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(in_path), false) = (path, live) {
                let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
                    return Some(Err(
                        "Headless pcc_classify_ground requires 'out' path".into()
                    ));
                };
                let res = (|| -> Result<Value, String> {
                    let out_path = PathBuf::from(out_s);
                    let fmt = infer_fmt(&out_path);
                    let validated =
                        validate_export_path(&out_path, fmt).map_err(|e| e.to_string())?;
                    let mut cloud =
                        PointCloud::from_las_path(&in_path).map_err(|e| e.to_string())?;
                    let mut params = CsfParams::default();
                    if let Some(v) = args.get("cloth_resolution").and_then(|v| v.as_f64()) {
                        params.cloth_resolution = v;
                    }
                    if let Some(v) = args.get("rigidness").and_then(|v| v.as_u64()) {
                        params.rigidness = v.min(u8::MAX as u64) as u8;
                    }
                    if let Some(v) = args.get("class_threshold").and_then(|v| v.as_f64()) {
                        params.class_threshold = v;
                    }
                    if let Some(v) = args.get("max_iterations").and_then(|v| v.as_u64()) {
                        params.max_iterations = v as usize;
                    }
                    if let Some(v) = args.get("non_ground_class").and_then(|v| v.as_u64()) {
                        params.non_ground_class = v.min(u8::MAX as u64) as u8;
                    }
                    if let Some(v) = args
                        .get("preserve_existing_non_ground")
                        .and_then(|v| v.as_bool())
                    {
                        params.preserve_existing_non_ground = v;
                    }
                    if let Some(v) = args.get("slope_smooth").and_then(|v| v.as_bool()) {
                        params.slope_smooth = v;
                    }
                    let csf_res = classify_ground_csf_no_deltas(&mut cloud, &params, None)
                        .map_err(|e| e.to_string())?;
                    let exported = export_cloud_las_laz(&cloud, &validated, u32::MAX, None)
                        .map_err(|e| e.to_string())?;
                    let rec_path = receipt_path_for_export(&validated);
                    let meta = ExportReceiptMeta {
                        format: Some(fmt),
                        exported_point_count: Some(exported),
                        export_scope: Some("csf_ground_classified".into()),
                        ..Default::default()
                    };
                    let rec = write_export_receipt_with_meta(
                        &cloud,
                        &validated,
                        &QaQueue::default(),
                        &rec_path,
                        &meta,
                    )
                    .map_err(|e| e.to_string())?;
                    Ok(json!({
                        "out": validated.display().to_string(),
                        "receipt": rec_path.display().to_string(),
                        "output_sha256": rec.output_sha256,
                        "exported_points": exported,
                        "result": csf_res,
                    }))
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.classify_ground", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        "pcc_align" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(in_path), false) = (path, live) {
                let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
                    return Some(Err("Headless pcc_align requires 'out' path".into()));
                };
                let res = (|| -> Result<Value, String> {
                    let out_path = PathBuf::from(out_s);
                    let fmt = infer_fmt(&out_path);
                    let validated =
                        validate_export_path(&out_path, fmt).map_err(|e| e.to_string())?;
                    let mut cloud =
                        PointCloud::from_las_path(&in_path).map_err(|e| e.to_string())?;
                    let mut gcp_summary = None;
                    let report = if let Some(dz) = args.get("dz").and_then(|v| v.as_f64()) {
                        apply_vertical_bias_to_cloud(
                            &mut cloud,
                            dz,
                            None,
                            DEFAULT_GCP_SEARCH_RADIUS,
                            u32::MAX,
                            DEFAULT_GCP_TOLERANCE,
                        )
                        .map_err(|e| e.to_string())?
                    } else if let Some(gcp_s) = args.get("gcp").and_then(|v| v.as_str()) {
                        let gcp_path = PathBuf::from(gcp_s);
                        let order = GcpCoordOrder::parse_loose(
                            args.get("order").and_then(|v| v.as_str()).unwrap_or("auto"),
                        )
                        .map_err(|e| e.to_string())?;
                        let radius = args
                            .get("radius")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(DEFAULT_GCP_SEARCH_RADIUS);
                        let gcps = parse_gcp_csv(&gcp_path, order).map_err(|e| e.to_string())?;
                        let initial = evaluate_gcps_with_tolerance(
                            &cloud,
                            &gcps,
                            radius,
                            u32::MAX,
                            DEFAULT_GCP_TOLERANCE,
                        );
                        if initial.summary.matched == 0 {
                            return Err("No matched GCP check-shots found".into());
                        }
                        let rep = apply_vertical_bias_to_cloud(
                            &mut cloud,
                            -initial.summary.mean_dz,
                            Some(&gcps),
                            radius,
                            u32::MAX,
                            DEFAULT_GCP_TOLERANCE,
                        )
                        .map_err(|e| e.to_string())?;
                        let mut after = evaluate_gcps_with_tolerance(
                            &cloud,
                            &gcps,
                            radius,
                            u32::MAX,
                            DEFAULT_GCP_TOLERANCE,
                        );
                        after.set_source(
                            Some(gcp_s.to_string()),
                            sha256_file(&gcp_path).ok(),
                            order,
                        );
                        gcp_summary = Some(after.summary);
                        rep
                    } else if let Some(csv) = args.get("correspondences").and_then(|v| v.as_str()) {
                        let csv_path = PathBuf::from(csv);
                        let pairs =
                            parse_correspondences_csv(&csv_path).map_err(|e| e.to_string())?;
                        let allow_scale = args
                            .get("allow_scale")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        align_cloud_helmert(
                            &mut cloud,
                            &pairs,
                            allow_scale,
                            Some(csv.to_string()),
                            sha256_file(&csv_path).ok(),
                        )
                        .map_err(|e| e.to_string())?
                    } else if let Some(ref_s) = args.get("reference").and_then(|v| v.as_str()) {
                        let reference = PointCloud::from_las_path(PathBuf::from(ref_s))
                            .map_err(|e| e.to_string())?;
                        let mut params = IcpParams::default();
                        if let Some(v) = args.get("voxel_size").and_then(|v| v.as_f64()) {
                            params.voxel_size = v;
                        }
                        if let Some(v) =
                            args.get("max_correspondence_dist").and_then(|v| v.as_f64())
                        {
                            params.max_correspondence_dist = v;
                        }
                        if let Some(v) = args.get("max_iterations").and_then(|v| v.as_u64()) {
                            params.max_iterations = v as usize;
                        }
                        align_icp_point_to_plane(
                            &mut cloud,
                            &reference,
                            &params,
                            Some(ref_s.to_string()),
                        )
                        .map_err(|e| e.to_string())?
                    } else {
                        return Err("Provide one of dz, gcp, correspondences, or reference".into());
                    };
                    let exported = export_cloud_las_laz(&cloud, &validated, u32::MAX, None)
                        .map_err(|e| e.to_string())?;
                    let rec_path = receipt_path_for_export(&validated);
                    let meta = ExportReceiptMeta {
                        format: Some(fmt),
                        exported_point_count: Some(exported),
                        export_scope: Some(format!("aligned_{}", report.provenance.method)),
                        gcp_summary,
                        registration: Some(report.provenance.clone()),
                        ..Default::default()
                    };
                    let rec = write_export_receipt_with_meta(
                        &cloud,
                        &validated,
                        &QaQueue::default(),
                        &rec_path,
                        &meta,
                    )
                    .map_err(|e| e.to_string())?;
                    Ok(json!({
                        "out": validated.display().to_string(),
                        "receipt": rec_path.display().to_string(),
                        "output_sha256": rec.output_sha256,
                        "exported_points": exported,
                        "report": report,
                    }))
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.align", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        _ => None,
    }
}
