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
                    "ground_only": { "type": "boolean", "description": "Sample GCP Z from ASPRS Ground (2) and Road (11) only" },
                    "class_mask": { "type": "integer", "description": "ASPRS class bitmask for GCP Z sampling (default: all classes)" },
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
        json!({
            "name": "pcc_volume",
            "description": "Compute earthwork Cut / Fill / Net volumes (m³/yd³/ft³) and 2D/3D areas inside a closed polygon against a fixed datum, best-fit plane, LandXML (.xml) surface, or reference cloud.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional input .las/.laz path (headless mode)" },
                    "polygon_xy": { "type": "array", "items": { "type": "array", "items": { "type": "number" } } },
                    "polygon_file": { "type": "string" },
                    "datum_z": { "type": "number" },
                    "reference": { "type": "string" },
                    "cell_size": { "type": "number" },
                    "live": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "pcc_diff",
            "description": "Compute signed Cloud-to-Cloud (ΔZ / Δ3D) or Cloud-to-Surface (LandXML) change detection with P50/P95/RMSE stats, 21-bin histogram, and optional QA flags.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional input .las/.laz path (headless mode)" },
                    "reference": { "type": "string" },
                    "mode": { "type": "string", "enum": ["c2c_dz", "c2c_3d", "c2s_dz"] },
                    "tolerance": { "type": "number" },
                    "cell_size": { "type": "number" },
                    "max_distance": { "type": "number" },
                    "colorize": { "type": "boolean" },
                    "push_qa": { "type": "boolean" },
                    "use_loaded_dtm": { "type": "boolean" },
                    "live": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "pcc_alignment",
            "description": "Import a DXF or LandXML 1.2 corridor alignment for curved stationing (STA XX+XX.X, RT/LT) and tangent-perpendicular cross-sections.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "layer": { "type": "string" },
                    "station": { "type": "number" },
                    "live": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "pcc_template_step",
            "description": "Run semi-auto curb template stepping (TOP_CURB, FLOW_LINE, LIP_GUTTER, EOP) along a corridor alignment, pausing on low-confidence breaks.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "alignment": { "type": "string" },
                    "edge_offset": { "type": "number" },
                    "step_dist": { "type": "number" },
                    "auto": { "type": "boolean" },
                    "commit_draft": { "type": "boolean" },
                    "live": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "pcc_clearance",
            "description": "Analyze vertical overhead (bridge/wire/canopy) or horizontal curb/centerline clearance, optionally exporting CSV/3D DXF or pushing violation QA flags.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "alignment": { "type": "string" },
                    "mode": { "type": "string", "enum": ["vertical", "horizontal"] },
                    "threshold": { "type": "number" },
                    "step": { "type": "number" },
                    "half_width": { "type": "number" },
                    "out_csv": { "type": "string" },
                    "out_dxf": { "type": "string" },
                    "push_qa": { "type": "boolean" },
                    "live": { "type": "boolean" }
                }
            }
        }),
        json!({
            "name": "pcc_export_raster",
            "description": "Export a pure-Rust georeferenced GeoTIFF 1.1 raster (dsm, dtm, chm, hillshade, ortho_rgb, ortho_intensity) with .tfw worldfile and receipt.json.",
            "inputSchema": {
                "type": "object",
                "required": ["out"],
                "properties": {
                    "path": { "type": "string" },
                    "out": { "type": "string" },
                    "product": { "type": "string", "enum": ["dsm", "dtm", "chm", "hillshade", "ortho_rgb", "ortho_intensity"] },
                    "cell_size": { "type": "number" },
                    "deflate": { "type": "boolean" },
                    "fill_dtm_gaps": { "type": "boolean" },
                    "use_slice": { "type": "boolean" },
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
                        let class_mask = crate::ground_align_cmd::gcp_align_class_mask(
                            args.get("ground_only").and_then(|v| v.as_bool()) == Some(true),
                            args.get("class_mask")
                                .and_then(|v| v.as_u64())
                                .map(|v| v as u32),
                        );
                        let gcps = parse_gcp_csv(&gcp_path, order).map_err(|e| e.to_string())?;
                        let initial = evaluate_gcps_with_tolerance(
                            &cloud,
                            &gcps,
                            radius,
                            class_mask,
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
                            class_mask,
                            DEFAULT_GCP_TOLERANCE,
                        )
                        .map_err(|e| e.to_string())?;
                        let mut after = evaluate_gcps_with_tolerance(
                            &cloud,
                            &gcps,
                            radius,
                            class_mask,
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
        "pcc_volume" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(in_path), false) = (path, live) {
                let res = (|| -> Result<Value, String> {
                    let cloud = PointCloud::from_las_path(in_path).map_err(|e| e.to_string())?;
                    let poly = if let Some(pf) = args.get("polygon_file").and_then(|v| v.as_str()) {
                        pcc_core::parse_polygon_file(std::path::Path::new(pf))
                            .map_err(|e| e.to_string())?
                    } else if let Some(arr) = args.get("polygon_xy").and_then(|v| v.as_array()) {
                        arr.iter()
                            .filter_map(|p| {
                                let pair = p.as_array()?;
                                Some([pair.first()?.as_f64()?, pair.get(1)?.as_f64()?])
                            })
                            .collect()
                    } else {
                        return Err(
                            "Headless pcc_volume requires polygon_xy or polygon_file".into()
                        );
                    };
                    let params = pcc_core::VolumeParams {
                        cell_size: args
                            .get("cell_size")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.5),
                        ..Default::default()
                    };
                    let vr = if let Some(z) = args.get("datum_z").and_then(|v| v.as_f64()) {
                        pcc_core::compute_earthwork_volume(
                            &cloud,
                            &poly,
                            &params,
                            pcc_core::VolumeBaseMode::FixedDatum(z),
                        )
                    } else if let Some(rs) = args.get("reference").and_then(|v| v.as_str()) {
                        let rp = PathBuf::from(rs);
                        if rp
                            .extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("xml"))
                        {
                            let surf =
                                pcc_core::parse_landxml_surface(&rp).map_err(|e| e.to_string())?;
                            pcc_core::compute_earthwork_volume(
                                &cloud,
                                &poly,
                                &params,
                                pcc_core::VolumeBaseMode::ReferenceSurface(&surf),
                            )
                        } else {
                            let rc = PointCloud::from_las_path(&rp).map_err(|e| e.to_string())?;
                            pcc_core::compute_earthwork_volume(
                                &cloud,
                                &poly,
                                &params,
                                pcc_core::VolumeBaseMode::ReferenceCloud(&rc),
                            )
                        }
                    } else {
                        pcc_core::compute_earthwork_volume(
                            &cloud,
                            &poly,
                            &params,
                            pcc_core::VolumeBaseMode::BestFitPlane,
                        )
                    }
                    .map_err(|e| e.to_string())?;
                    let mut val = serde_json::to_value(&vr).map_err(|e| e.to_string())?;
                    if let Some(obj) = val.as_object_mut() {
                        obj.remove("cells");
                    }
                    Ok(val)
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.volume", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        "pcc_diff" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(in_path), false) = (path, live) {
                let Some(ref_s) = args.get("reference").and_then(|v| v.as_str()) else {
                    return Some(Err("Headless pcc_diff requires 'reference' path".into()));
                };
                let res = (|| -> Result<Value, String> {
                    let cloud = PointCloud::from_las_path(in_path).map_err(|e| e.to_string())?;
                    let mode = match args
                        .get("mode")
                        .and_then(|v| v.as_str())
                        .unwrap_or("c2c_dz")
                    {
                        "c2c_3d" | "3d" => pcc_core::DiffMode::CloudToCloud3d,
                        "c2s_dz" | "surface" => pcc_core::DiffMode::CloudToSurfaceDz,
                        _ => pcc_core::DiffMode::CloudToCloudDz,
                    };
                    let params = pcc_core::DiffParams {
                        mode,
                        tolerance: args
                            .get("tolerance")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.05),
                        cell_size: args
                            .get("cell_size")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.5),
                        max_distance: args
                            .get("max_distance")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(5.0),
                        ..Default::default()
                    };
                    let rp = PathBuf::from(ref_s);
                    let dr = if rp
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("xml"))
                    {
                        let surf =
                            pcc_core::parse_landxml_surface(&rp).map_err(|e| e.to_string())?;
                        pcc_core::compute_cloud_to_surface_diff(&cloud, &surf, &params)
                    } else {
                        let rc = PointCloud::from_las_path(&rp).map_err(|e| e.to_string())?;
                        pcc_core::compute_cloud_diff(&cloud, &rc, &params)
                    }
                    .map_err(|e| e.to_string())?;
                    Ok(json!({
                        "summary": dr.summary,
                        "qa_flag_count": dr.qa_flags.len(),
                    }))
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.diff", args.clone()).map_err(|e| e.to_string()),
                )
            }
        }
        "pcc_alignment" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(al_path), false) = (path, live) {
                let res = (|| -> Result<Value, String> {
                    let ext = al_path
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let al = if ext == "xml" {
                        pcc_core::parse_landxml_alignment(&al_path)
                    } else {
                        let doc = pcc_core::DxfDocument::from_dxf_path(&al_path)
                            .map_err(|e| e.to_string())?;
                        pcc_core::CorridorAlignment::from_dxf_document(
                            &doc,
                            args.get("layer").and_then(|v| v.as_str()),
                        )
                    }
                    .map_err(|e| e.to_string())?;
                    Ok(json!({
                        "name": al.name,
                        "start_station": al.start_station,
                        "end_station": al.end_station(),
                        "total_length": al.total_length,
                        "vertex_count": al.vertices_world.len(),
                    }))
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.alignment", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        "pcc_template_step" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(cloud_p), false) = (path, live) {
                let Some(al_s) = args.get("alignment").and_then(|v| v.as_str()) else {
                    return Some(Err(
                        "Headless pcc_template_step requires 'alignment' path".into()
                    ));
                };
                let res = (|| -> Result<Value, String> {
                    let cloud = PointCloud::from_las_path(cloud_p).map_err(|e| e.to_string())?;
                    let al_p = PathBuf::from(al_s);
                    let ext = al_p
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let al = if ext == "xml" {
                        pcc_core::parse_landxml_alignment(&al_p)
                    } else {
                        let doc = pcc_core::DxfDocument::from_dxf_path(&al_p)
                            .map_err(|e| e.to_string())?;
                        pcc_core::CorridorAlignment::from_dxf_document(&doc, None)
                    }
                    .map_err(|e| e.to_string())?;
                    let tmpl = pcc_core::CurbTemplate::standard_curb_and_gutter(
                        args.get("edge_offset")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(4.0),
                    );
                    let mut sess = pcc_core::TemplateStepSession::new(tmpl, al.start_station)
                        .map_err(|e| e.to_string())?;
                    let step = args
                        .get("step_dist")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(2.0);
                    let stepped = sess
                        .auto_step(&cloud, &al, step, al.end_station(), u32::MAX)
                        .map_err(|e| e.to_string())?;
                    Ok(json!({
                        "stepped": stepped,
                        "total_samples": sess.samples.len(),
                        "paused_reason": sess.paused_reason,
                        "breakline_count": sess.to_dxf_polylines().len(),
                    }))
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.template_step", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        "pcc_clearance" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(cloud_p), false) = (path, live) {
                let res = (|| -> Result<Value, String> {
                    let cloud = PointCloud::from_las_path(cloud_p).map_err(|e| e.to_string())?;
                    let al = if let Some(al_s) = args.get("alignment").and_then(|v| v.as_str()) {
                        let al_p = PathBuf::from(al_s);
                        let ext = al_p
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        Some(
                            if ext == "xml" {
                                pcc_core::parse_landxml_alignment(&al_p)
                            } else {
                                let doc = pcc_core::DxfDocument::from_dxf_path(&al_p)
                                    .map_err(|e| e.to_string())?;
                                pcc_core::CorridorAlignment::from_dxf_document(&doc, None)
                            }
                            .map_err(|e| e.to_string())?,
                        )
                    } else {
                        None
                    };
                    let mode = if args
                        .get("mode")
                        .and_then(|v| v.as_str())
                        .is_some_and(|m| m.eq_ignore_ascii_case("horizontal"))
                    {
                        pcc_core::ClearanceMode::Horizontal
                    } else {
                        pcc_core::ClearanceMode::Vertical
                    };
                    let params = pcc_core::ClearanceParams {
                        mode,
                        threshold: args
                            .get("threshold")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(5.0),
                        step: args.get("step").and_then(|v| v.as_f64()).unwrap_or(2.0),
                        half_width: args
                            .get("half_width")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(10.0),
                        ..Default::default()
                    };
                    let rep = pcc_core::analyze_clearance(&cloud, al.as_ref(), &params, None)
                        .map_err(|e| e.to_string())?;
                    if let Some(p) = args.get("out_csv").and_then(|v| v.as_str()) {
                        pcc_core::write_clearance_csv(&rep, std::path::Path::new(p))
                            .map_err(|e| e.to_string())?;
                    }
                    if let Some(p) = args.get("out_dxf").and_then(|v| v.as_str()) {
                        pcc_core::write_clearance_dxf(&rep, &cloud, std::path::Path::new(p))
                            .map_err(|e| e.to_string())?;
                    }
                    serde_json::to_value(&rep).map_err(|e| e.to_string())
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.clearance", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        "pcc_export_raster" => {
            let live = args.get("live").and_then(|v| v.as_bool()) == Some(true);
            let path = args.get("path").and_then(|v| v.as_str()).map(PathBuf::from);
            if let (Some(cloud_p), false) = (path, live) {
                let Some(out_s) = args.get("out").and_then(|v| v.as_str()) else {
                    return Some(Err("Headless pcc_export_raster requires 'out' path".into()));
                };
                let res = (|| -> Result<Value, String> {
                    let cloud = PointCloud::from_las_path(cloud_p).map_err(|e| e.to_string())?;
                    let product = args
                        .get("product")
                        .and_then(|v| v.as_str())
                        .and_then(pcc_core::RasterProduct::from_str_loose)
                        .unwrap_or(pcc_core::RasterProduct::Dsm);
                    let params = pcc_core::RasterParams {
                        product,
                        cell_size: args
                            .get("cell_size")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.5),
                        deflate: args
                            .get("deflate")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true),
                        fill_dtm_gaps: args
                            .get("fill_dtm_gaps")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true),
                        ..Default::default()
                    };
                    let sum = pcc_core::export_geotiff_raster(
                        &cloud,
                        &params,
                        None,
                        std::path::Path::new(out_s),
                    )
                    .map_err(|e| e.to_string())?;
                    serde_json::to_value(&sum).map_err(|e| e.to_string())
                })();
                Some(res)
            } else {
                Some(
                    send_control_request(port, "pcc.export_raster", args.clone())
                        .map_err(|e| e.to_string()),
                )
            }
        }
        _ => None,
    }
}
