use pcc_core::{
    adapt_local, build_bare_earth_surface, build_batch_items, default_inventory_path,
    export_cloud_las_laz, export_geojson, export_scope_for_cloud, export_survey_csv,
    load_and_verify_manifest, qa::sha256_file, receipt_path_for_export, run_batch_fifo,
    run_native_extraction_path_with_profile, validate_export_path, validate_surface_output_path,
    write_contours_dxf, write_export_receipt_with_meta, write_landxml_1_2, AdaptOutcome,
    AdaptRequest, BatchItemState, CsvCoordOrder, DxfDocument, ExportReceiptMeta, NarrowAiConfig,
    NarrowAiTarget, NarrowAiWorkflow, PointCloud, ProcessedInventory, QaQueue, SensorProfile,
    SurfaceParams, SurveyExportFormat, DEFAULT_INCLUDE_POLYLINE_VERTICES, SURFACE_DISCLAIMER,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

pub(crate) fn run_batch_cmd(
    workflows: Vec<String>,
    target: String,
    files: Vec<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut parsed_wfs = Vec::new();
    for w in &workflows {
        let wf = NarrowAiWorkflow::from_str_loose(w)
            .ok_or_else(|| format!("Unknown workflow '{}' (expected corridor|canopy)", w))?;
        if !parsed_wfs.contains(&wf) {
            parsed_wfs.push(wf);
        }
    }
    let tgt = NarrowAiTarget::from_str_loose(&target)
        .ok_or_else(|| format!("Unknown target '{}' (expected local|cloud|auto)", target))?;
    let mut cfg = NarrowAiConfig::from_env();
    cfg.target = tgt;
    let items = build_batch_items(&files, &parsed_wfs);
    let cancel = AtomicBool::new(false);
    let done = run_batch_fifo(&cfg, items, &cancel, |it| {
        eprintln!(
            "[batch #{}] {:?} {} ({})",
            it.id,
            it.state,
            it.workflow.display_name(),
            it.file.display()
        );
    });
    let completed = done
        .iter()
        .filter(|i| i.state == BatchItemState::Completed)
        .count();
    let failed = done
        .iter()
        .filter(|i| i.state == BatchItemState::Failed)
        .count();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "total": done.len(),
            "completed": completed,
            "failed": failed,
            "items": done,
        }))?
    );
    Ok(())
}

pub(crate) fn run_history_cmd(limit: usize) -> Result<(), Box<dyn std::error::Error>> {
    let path = default_inventory_path()?;
    let inv = ProcessedInventory::load(&path)?;
    let runs: Vec<Value> = inv
        .runs
        .iter()
        .take(limit)
        .map(|r| {
            let mut val = serde_json::to_value(r).unwrap_or_else(|_| json!({}));
            if let Some(obj) = val.as_object_mut() {
                obj.insert("cloud_exists".into(), json!(r.cloud_path.is_file()));
                obj.insert(
                    "dxf_exists".into(),
                    json!(r.dxf_path.as_ref().is_some_and(|p| p.is_file())),
                );
            }
            val
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "inventory_path": path,
            "total": inv.runs.len(),
            "shown": runs.len(),
            "runs": runs,
        }))?
    );
    Ok(())
}

pub(crate) fn run_adapt_cmd(
    receipt: PathBuf,
    job_id: Option<String>,
    cloud: Option<PathBuf>,
    qa_flags: Option<PathBuf>,
    name: Option<String>,
    no_activate: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if job_id.is_none() && cloud.is_none() {
        return Err("Either --job-id or --cloud is required".into());
    }
    let receipt_val: Value = serde_json::from_str(&std::fs::read_to_string(&receipt)?)?;
    let qa_flags_val = match qa_flags {
        Some(p) => Some(serde_json::from_str::<Value>(&std::fs::read_to_string(
            &p,
        )?)?),
        None => None,
    };
    let req = AdaptRequest {
        job_id,
        cloud_path: cloud.map(|p| p.display().to_string()),
        receipt: receipt_val,
        qa_flags: qa_flags_val,
        adapter_name: name,
        activate: !no_activate,
    };
    let cfg = NarrowAiConfig::from_env();
    let outcome = adapt_local(&cfg, &req)?;
    println!("{}", serde_json::to_string_pretty(&outcome)?);
    if matches!(outcome, AdaptOutcome::GateRefused(_)) {
        return Err("Local adaptation refused by non-regression safety gate".into());
    }
    Ok(())
}

pub(crate) fn resolve_extract_native_out_path(cloud: &Path, out: &Path) -> PathBuf {
    if out.is_dir() {
        let stem = cloud
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("corridor");
        out.join(format!("{}.dxf", stem))
    } else {
        out.to_path_buf()
    }
}

fn default_headless_native_out_path(cloud: &Path) -> PathBuf {
    let stem = cloud
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("corridor");
    let parent = cloud
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("pcc_extract"));
    parent.join(format!("{}-native.dxf", stem))
}

pub(crate) fn run_extract_native_cmd(
    cloud: PathBuf,
    out: PathBuf,
    model_dir: Option<PathBuf>,
    profile: String,
) -> Result<(), Box<dyn std::error::Error>> {
    let parsed_profile = SensorProfile::from_str_loose(&profile)
        .ok_or_else(|| format!("Unknown profile '{}' (expected auto|mls|airborne)", profile))?;
    let out_dxf = resolve_extract_native_out_path(&cloud, &out);
    let cancel = AtomicBool::new(false);
    let res = run_native_extraction_path_with_profile(
        &cloud,
        &out_dxf,
        model_dir.as_deref(),
        parsed_profile,
        &cancel,
        |prog| {
            if let Some(pct) = prog.percent {
                eprintln!("[native {:3.0}%] {}", pct, prog.message);
            } else {
                eprintln!("[native] {}", prog.message);
            }
        },
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "model_version": res.model_version,
            "sensor_profile": res.active_profile.as_str(),
            "profile_requested": res.profile_decision.requested.as_str(),
            "profile_reason": res.profile_decision.reason,
            "profile_metrics": res.profile_decision.metrics,
            "profile_fallback_note": res.fallback_note,
            "tile_count": res.tile_count,
            "dxf_path": res.artifacts.dxf_path,
            "qa_json_path": res.artifacts.qa_json_path,
            "asprs_grid_path": res.artifacts.asprs_grid_path,
            "receipt_path": res.artifacts.receipt_path,
            "polyline_count": res.summary.polyline_count,
            "point_count": res.summary.point_count,
            "qa_flag_count": res.summary.qa_flag_count,
            "classified_points": res.summary.classified_points,
        }))?
    );
    Ok(())
}

pub(crate) fn run_headless_extract_native_mcp(
    cloud: &Path,
    out_dxf: Option<&Path>,
    model_dir: Option<&Path>,
    profile: Option<&str>,
) -> std::result::Result<Value, String> {
    let parsed_profile = match profile {
        None => SensorProfile::Auto,
        Some(raw) => SensorProfile::from_str_loose(raw)
            .ok_or_else(|| format!("Unknown profile '{}' (expected auto|mls|airborne)", raw))?,
    };
    if let Some(explicit_dir) = model_dir {
        load_and_verify_manifest(explicit_dir).map_err(|e| e.to_string())?;
    }
    let resolved_out = match out_dxf {
        Some(p) => resolve_extract_native_out_path(cloud, p),
        None => default_headless_native_out_path(cloud),
    };
    let cancel = AtomicBool::new(false);
    let res = run_native_extraction_path_with_profile(
        cloud,
        &resolved_out,
        model_dir,
        parsed_profile,
        &cancel,
        |_| {},
    )
    .map_err(|e| e.to_string())?;
    Ok(json!({
        "ok": true,
        "mode": "headless",
        "dxf_path": res.artifacts.dxf_path,
        "qa_path": res.artifacts.qa_json_path,
        "receipt_path": res.artifacts.receipt_path,
        "asprs_grid_path": res.artifacts.asprs_grid_path,
        "model_version": res.model_version,
        "sensor_profile": res.active_profile.as_str(),
        "profile_requested": res.profile_decision.requested.as_str(),
        "profile_reason": res.profile_decision.reason,
        "profile_metrics": res.profile_decision.metrics,
        "profile_fallback_note": res.fallback_note,
        "tile_count": res.tile_count,
        "polyline_count": res.summary.polyline_count,
        "point_count": res.summary.point_count,
        "qa_flag_count": res.summary.qa_flag_count,
        "classified_points": res.summary.classified_points,
        "disclaimer": "Drafting aid for licensed QA review — not a sealed survey."
    }))
}

pub(crate) struct ExtractNativeMcpArgs {
    pub(crate) path: Option<PathBuf>,
    pub(crate) out_dxf: Option<PathBuf>,
    pub(crate) model_dir: Option<PathBuf>,
    pub(crate) profile: Option<String>,
    pub(crate) live: Option<bool>,
}

pub(crate) fn set_units_input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "source_units": {
                "type": ["string", "null"],
                "description": "Optional linear unit override: meters|m|us_ft|us_survey_feet|ft_us|intl_ft|ft|international_feet, or 'auto'/null to revert to header (omit to keep current)"
            },
            "export_units": {
                "type": ["string", "null"],
                "description": "Optional DXF export linear unit (same tokens, or 'same'/null to match source; omit to keep current)"
            },
            "crs_label": {
                "type": ["string", "null"],
                "description": "Optional CRS display label override (null or empty string reverts to header; omit to keep current)"
            }
        }
    })
}

pub(crate) fn parse_extract_native_mcp_args(
    args_val: &Value,
) -> std::result::Result<ExtractNativeMcpArgs, String> {
    let opt_str = |key: &str, msg: &str| -> std::result::Result<Option<String>, String> {
        match args_val.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.clone())),
            Some(_) => Err(msg.to_string()),
        }
    };
    let path =
        opt_str("path", "Invalid params: 'path' must be a non-empty string")?.map(PathBuf::from);
    let out_dxf = opt_str(
        "out_dxf",
        "Invalid params: 'out_dxf' must be a non-empty string",
    )?
    .map(PathBuf::from);
    let model_dir = opt_str(
        "model_dir",
        "Invalid params: 'model_dir' must be a non-empty string",
    )?
    .map(PathBuf::from);
    let profile = opt_str(
        "profile",
        "Invalid params: 'profile' must be a non-empty string (auto|mls|airborne)",
    )?;
    let live = match args_val.get("live") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err("Invalid params: 'live' must be a boolean".into()),
    };
    Ok(ExtractNativeMcpArgs {
        path,
        out_dxf,
        model_dir,
        profile,
        live,
    })
}

pub(crate) fn mcp_tool_result(id: Value, res: std::result::Result<Value, String>) -> Value {
    match res {
        Ok(val) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "content": [{
                    "type": "text",
                    "text": serde_json::to_string_pretty(&val).unwrap_or_default()
                }]
            }
        }),
        Err(msg) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "isError": true,
                "content": [{ "type": "text", "text": msg }]
            }
        }),
    }
}

pub(crate) fn run_mcp_stdio(handle_line: impl Fn(&str) -> Option<Value>) -> std::io::Result<()> {
    use std::io::{self, BufRead, Write};
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        if let Some(resp) = handle_line(&line) {
            writeln!(stdout, "{}", resp)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

#[derive(clap::Args)]
pub(crate) struct ExportArgs {
    /// Input .las/.laz/.tzf/.ply point cloud file
    pub(crate) cloud: PathBuf,
    /// Output deliverable file path
    #[arg(short, long)]
    pub(crate) out: PathBuf,
    /// Export format: laz|las|csv_pnezd|csv_penzd|geojson|dxf
    #[arg(short, long)]
    pub(crate) format: String,
    /// Optional 3D DXF overlay geometry for CSV/GeoJSON/DXF exports
    #[arg(long)]
    pub(crate) dxf: Option<PathBuf>,
    /// Include 3D polyline vertices as numbered rows in CSV exports (default: true)
    #[arg(long, conflicts_with = "no_polyline_vertices")]
    pub(crate) include_polyline_vertices: bool,
    /// Exclude 3D polyline vertices from CSV exports (export only standalone points)
    #[arg(long, conflicts_with = "include_polyline_vertices")]
    pub(crate) no_polyline_vertices: bool,
    /// Optional ASPRS class bitmask for LAS/LAZ exports (default: all classes)
    #[arg(long, default_value_t = u32::MAX)]
    pub(crate) class_mask: u32,
}

pub(crate) fn run_export_cmd(args: ExportArgs) -> Result<(), Box<dyn std::error::Error>> {
    let fmt = SurveyExportFormat::from_str_loose(&args.format).ok_or_else(|| {
        format!(
            "Unknown export format '{}' (expected laz|las|csv_pnezd|csv_penzd|geojson|dxf)",
            args.format
        )
    })?;
    let out_path = validate_export_path(&args.out, fmt)?;
    let include_polyline_vertices = if args.no_polyline_vertices {
        false
    } else if args.include_polyline_vertices {
        true
    } else {
        DEFAULT_INCLUDE_POLYLINE_VERTICES
    };
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let qa = QaQueue::default();
    let mut receipt_meta = ExportReceiptMeta {
        format: Some(fmt),
        ..Default::default()
    };
    let count = match fmt {
        SurveyExportFormat::Laz | SurveyExportFormat::Las => {
            let exported = export_cloud_las_laz(&cloud, &out_path, args.class_mask, None)?;
            receipt_meta.exported_point_count = Some(exported);
            receipt_meta.export_scope = Some(export_scope_for_cloud(args.class_mask, None).into());
            receipt_meta.class_mask = (args.class_mask != u32::MAX).then_some(args.class_mask);
            exported
        }
        SurveyExportFormat::CsvPnezd
        | SurveyExportFormat::CsvPenzd
        | SurveyExportFormat::GeoJson
        | SurveyExportFormat::Dxf => {
            let doc = match &args.dxf {
                Some(p) => {
                    receipt_meta.overlay_source_path = Some(p.clone());
                    receipt_meta.overlay_sha256 = Some(sha256_file(p)?);
                    receipt_meta.export_scope = Some("overlay_dxf".into());
                    DxfDocument::from_dxf_path(p)?
                }
                None => {
                    receipt_meta.export_scope = Some("cloud_derived".into());
                    DxfDocument::from_cloud_and_qa(&cloud, &qa)?
                }
            };
            if doc.points.is_empty() && doc.polylines.is_empty() {
                return Err(format!(
                    "Nothing to export for format '{}': resulting document has 0 points and 0 polylines (pass --dxf with extracted vector geometry)",
                    fmt.as_str()
                )
                .into());
            }
            match fmt {
                SurveyExportFormat::CsvPnezd => export_survey_csv(
                    &doc,
                    &out_path,
                    CsvCoordOrder::Pnezd,
                    include_polyline_vertices,
                )?,
                SurveyExportFormat::CsvPenzd => export_survey_csv(
                    &doc,
                    &out_path,
                    CsvCoordOrder::Penzd,
                    include_polyline_vertices,
                )?,
                SurveyExportFormat::GeoJson => export_geojson(&doc, &cloud.crs, &out_path)?,
                SurveyExportFormat::Dxf => {
                    doc.write_dxf(&out_path)?;
                    doc.polylines.len() + doc.points.len()
                }
                SurveyExportFormat::Laz | SurveyExportFormat::Las => 0,
            }
        }
    };
    let receipt_path = receipt_path_for_export(&out_path);
    let receipt =
        write_export_receipt_with_meta(&cloud, &out_path, &qa, &receipt_path, &receipt_meta)?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "exported": true,
            "format": fmt.as_str(),
            "path": out_path,
            "receipt_path": receipt_path,
            "output_sha256": receipt.output_sha256,
            "count": count,
            "disclaimer": "Drafting aid for licensed PLS review — not a sealed survey."
        }))?
    );
    Ok(())
}

#[derive(clap::Args)]
pub(crate) struct SurfaceArgs {
    /// Input .las/.laz/.tzf/.ply point cloud file
    cloud: PathBuf,
    /// Horizontal grid spacing in cloud linear units (must be finite and > 0)
    #[arg(long, default_value_t = 1.0)]
    cell_size: f64,
    /// Vertical elevation spacing between contours (must be finite and > 0)
    #[arg(long, default_value_t = 0.5)]
    contour_interval: f64,
    /// Emit CONTOUR_MAJOR every Nth multiple of contour_interval
    #[arg(long, default_value_t = 5)]
    major_every: usize,
    /// Use only ASPRS class 2 (Ground) points
    #[arg(long)]
    ground_only: bool,
    /// Optional output LandXML 1.2 (.xml) path
    #[arg(long)]
    out_landxml: Option<String>,
    /// Optional output 3D contours R12 DXF (.dxf) path
    #[arg(long)]
    out_dxf: Option<String>,
}

pub(crate) fn run_surface_cmd(args: SurfaceArgs) -> Result<(), Box<dyn std::error::Error>> {
    let out_xml = match args.out_landxml.as_deref() {
        Some(raw) => Some(validate_surface_output_path(raw, "xml")?),
        None => None,
    };
    let out_dxf = match args.out_dxf.as_deref() {
        Some(raw) => Some(validate_surface_output_path(raw, "dxf")?),
        None => None,
    };
    let cloud = PointCloud::from_las_path(&args.cloud)?;
    let params = SurfaceParams {
        cell_size: args.cell_size,
        low_percentile: 0.10,
        ground_classes: if args.ground_only {
            vec![2]
        } else {
            Vec::new()
        },
        class_mask: u32::MAX,
        contour_interval: args.contour_interval,
        major_every: args.major_every,
    };
    let surface = build_bare_earth_surface(&cloud, &params, None)?;
    if let Some(ref path) = out_xml {
        write_landxml_1_2(&surface, &cloud.crs, path)?;
    }
    if let Some(ref path) = out_dxf {
        write_contours_dxf(&surface, path)?;
    }
    let summary = surface.summary();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "origin_world": summary.origin_world,
            "node_count": summary.node_count,
            "face_count": summary.face_count,
            "contour_count": summary.contour_count,
            "major_contour_count": summary.major_contour_count,
            "minor_contour_count": summary.minor_contour_count,
            "z_min": summary.z_min,
            "z_max": summary.z_max,
            "out_landxml": out_xml.map(|p| p.display().to_string()),
            "out_dxf": out_dxf.map(|p| p.display().to_string()),
            "disclaimer": SURFACE_DISCLAIMER,
        }))?
    );
    Ok(())
}

pub(crate) fn export_survey_mcp_schema() -> Value {
    json!({
        "type": "object",
        "required": ["format", "path"],
        "properties": {
            "format": { "type": "string", "description": "dxf | laz | las | csv_pnezd | csv_penzd | geojson" },
            "path": { "type": "string", "description": "Destination output file path" },
            "apply_slice": { "type": "boolean", "description": "Apply active 3D slice box filter to LAS/LAZ export" },
            "apply_class_mask": { "type": "boolean", "description": "Apply active ASPRS class visibility mask to LAS/LAZ export" },
            "include_polyline_vertices": { "type": "boolean", "description": "Include 3D polyline vertices as rows in CSV exports (default: true)" }
        }
    })
}

pub(crate) fn build_surface_mcp_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "cell_size": { "type": "number", "description": "Horizontal grid spacing (> 0, default 1.0)" },
            "contour_interval": { "type": "number", "description": "Contour vertical spacing (> 0, default 0.5)" },
            "major_every": { "type": "integer", "description": "Major contour cadence (default 5)" },
            "low_percentile": { "type": "number", "description": "Favor-low-points quantile in [0, 1] (default 0.10)" },
            "ground_only": { "type": "boolean", "description": "Use only ASPRS class 2 (Ground) points" },
            "use_slice": { "type": "boolean", "description": "Restrict surface to active 3D slice box (default true)" },
            "show_overlay": { "type": "boolean", "description": "Toggle live 3D contour overlay (default true)" },
            "out_landxml": { "type": "string", "description": "Optional LandXML 1.2 (.xml) export path" },
            "out_dxf": { "type": "string", "description": "Optional 3D contours R12 DXF (.dxf) export path" }
        }
    })
}
