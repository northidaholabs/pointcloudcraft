//! Headless CLI handler for `pcc export-ifc` (`IFC4X3_ADD2` corridor, surface & asset export).

use clap::Args;
use pcc_core::{
    build_bare_earth_surface, export_ifc43, parse_landxml_alignment, parse_landxml_surface,
    parse_linear_unit, receipt_path_for_export, sha256_file, validate_ifc_output_path,
    write_file_atomic, BareEarthSurface, CorridorAlignment, DxfDocument, IfcExportOptions,
    IfcExportSummary, IfcFacilityKind, PointCloud, SurfaceParams,
};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Args, Debug, Clone)]
pub(crate) struct ExportIfcArgs {
    /// Output IFC 4.3 STEP file path (.ifc)
    #[arg(short, long)]
    pub out: PathBuf,
    /// Optional input point cloud (.las/.laz/.e57/.xyz/.txt/.csv/.asc/.pts)
    #[arg(long)]
    pub cloud: Option<PathBuf>,
    /// Optional input 3D DXF features overlay
    #[arg(long)]
    pub dxf: Option<PathBuf>,
    /// Optional input LandXML 1.2 TIN surface (.xml)
    #[arg(long)]
    pub surface_xml: Option<PathBuf>,
    /// Optional input corridor alignment (LandXML 1.2 .xml or .dxf)
    #[arg(long)]
    pub alignment: Option<PathBuf>,
    /// Build bare-earth TIN surface directly from --cloud before exporting
    #[arg(long)]
    pub build_surface: bool,
    /// Surface grid cell size when --build-surface is set (default 1.0)
    #[arg(long, default_value_t = 1.0)]
    pub cell_size: f64,
    /// Top-level IFC facility type: road (default) or facility
    #[arg(long, default_value = "road")]
    pub facility: String,
    /// IFC project name
    #[arg(long, default_value = "PointCloudCraft Export")]
    pub project_name: String,
    /// Export linear units override (m|us-ft|intl-ft)
    #[arg(long)]
    pub units: Option<String>,
    /// Optional CRS label override (e.g. EPSG:26911)
    #[arg(long)]
    pub crs: Option<String>,
}

fn load_alignment(path: &Path) -> Result<CorridorAlignment, Box<dyn std::error::Error>> {
    let is_dxf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dxf"));
    if is_dxf {
        let doc = DxfDocument::from_dxf_path(path)?;
        Ok(CorridorAlignment::from_dxf_document(&doc, None)?)
    } else {
        Ok(parse_landxml_alignment(path)?)
    }
}

pub(crate) fn run_export_ifc_core(
    args: &ExportIfcArgs,
) -> Result<(IfcExportSummary, PathBuf), Box<dyn std::error::Error>> {
    let out_path = validate_ifc_output_path(&args.out)?;
    let facility_kind = IfcFacilityKind::from_str_loose(&args.facility).ok_or_else(|| {
        format!(
            "Invalid --facility '{}' (expected road|facility)",
            args.facility
        )
    })?;
    let export_unit = match args.units.as_deref() {
        Some(raw) => Some(parse_linear_unit(raw)?),
        None => None,
    };

    let mut input_hashes: Vec<Value> = Vec::new();
    let cloud: Option<PointCloud> = match args.cloud.as_deref() {
        Some(p) => {
            let c = PointCloud::from_las_path(p)?;
            if let Ok(h) = sha256_file(p) {
                input_hashes
                    .push(json!({ "role": "cloud", "path": p.display().to_string(), "sha256": h }));
            }
            Some(c)
        }
        None => None,
    };
    let dxf: Option<DxfDocument> = match args.dxf.as_deref() {
        Some(p) => {
            let d = DxfDocument::from_dxf_path(p)?;
            if let Ok(h) = sha256_file(p) {
                input_hashes
                    .push(json!({ "role": "dxf", "path": p.display().to_string(), "sha256": h }));
            }
            Some(d)
        }
        None => None,
    };
    let surface: Option<BareEarthSurface> = match args.surface_xml.as_deref() {
        Some(p) => {
            let s = parse_landxml_surface(p)?;
            if let Ok(h) = sha256_file(p) {
                input_hashes.push(
                    json!({ "role": "surface_xml", "path": p.display().to_string(), "sha256": h }),
                );
            }
            Some(s)
        }
        None if args.build_surface => {
            let c = cloud
                .as_ref()
                .ok_or("--build-surface requires --cloud <path>")?;
            let params = SurfaceParams {
                cell_size: args.cell_size,
                ..SurfaceParams::default()
            };
            Some(build_bare_earth_surface(c, &params, None)?)
        }
        None => None,
    };
    let alignment: Option<CorridorAlignment> = match args.alignment.as_deref() {
        Some(p) => {
            let a = load_alignment(p)?;
            if let Ok(h) = sha256_file(p) {
                input_hashes.push(
                    json!({ "role": "alignment", "path": p.display().to_string(), "sha256": h }),
                );
            }
            Some(a)
        }
        None => None,
    };

    let opts = IfcExportOptions {
        project_name: args.project_name.clone(),
        facility_kind,
        source_unit: None,
        export_unit,
        crs_override: args.crs.clone(),
        receipt_sha256: cloud.as_ref().and_then(|c| c.input_sha256.clone()),
    };

    let summary = export_ifc43(
        &out_path,
        cloud.as_ref(),
        surface.as_ref(),
        alignment.as_ref(),
        dxf.as_ref(),
        None,
        &opts,
    )?;

    let receipt_path = receipt_path_for_export(&out_path);
    let receipt = json!({
        "schema": "pcc.ifc_receipt.v1",
        "ifc_schema": summary.schema,
        "output_file": summary.path.display().to_string(),
        "output_sha256": summary.sha256,
        "entity_count": summary.entity_count,
        "surface_vertices": summary.surface_vertices,
        "surface_faces": summary.surface_faces,
        "alignment_segments": summary.alignment_segments,
        "feature_count": summary.feature_count,
        "unit": summary.unit,
        "crs": summary.crs,
        "map_conversion_origin": summary.map_conversion_origin,
        "registration": cloud.as_ref().and_then(|c| c.registration.clone()),
        "inputs": input_hashes,
    });
    write_file_atomic(
        &receipt_path,
        serde_json::to_string_pretty(&receipt)?.as_bytes(),
    )?;
    Ok((summary, receipt_path))
}

pub(crate) fn run_export_ifc_cmd(args: ExportIfcArgs) -> Result<(), Box<dyn std::error::Error>> {
    let (summary, receipt_path) = run_export_ifc_core(&args)?;
    let out = json!({
        "ifc_schema": summary.schema,
        "path": summary.path.display().to_string(),
        "sha256": summary.sha256,
        "receipt_path": receipt_path.display().to_string(),
        "entity_count": summary.entity_count,
        "surface_vertices": summary.surface_vertices,
        "surface_faces": summary.surface_faces,
        "alignment_segments": summary.alignment_segments,
        "feature_count": summary.feature_count,
        "unit": summary.unit,
        "crs": summary.crs,
        "map_conversion_origin": summary.map_conversion_origin,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}
