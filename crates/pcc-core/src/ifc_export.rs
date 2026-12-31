//! Pure-Rust `IFC4X3_ADD2` STEP exporter for civil corridors, bare-earth TIN surfaces,
//! and extracted CAD/QA features with `IfcMapConversion` `f64` georeferencing.

use crate::ifc_entities::{export_alignment_entity, export_dxf_features, export_surface_entity};
use crate::ifc_step::{
    escape_step_string, format_step_real, ifc_guid_from_seed, StepId, StepWriter, IFC4X3_SCHEMA,
};
use crate::surface::atomic_write_bytes;
use crate::units::{convert_scale_factor, LinearUnit, ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT};
use crate::{
    sha256_bytes, BareEarthSurface, CorridorAlignment, DxfDocument, PccError, PointCloud, QaQueue,
    Result,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Top-level facility container written beneath `IfcSite`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IfcFacilityKind {
    #[default]
    Road,
    Facility,
}

impl IfcFacilityKind {
    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "road" | "corridor" | "ifcroad" => Some(Self::Road),
            "facility" | "site" | "ifcfacility" => Some(Self::Facility),
            _ => None,
        }
    }

    pub fn entity_name(self) -> &'static str {
        match self {
            Self::Road => "IFCROAD",
            Self::Facility => "IFCFACILITY",
        }
    }
}

/// Options controlling `IFC4X3_ADD2` export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfcExportOptions {
    pub project_name: String,
    pub facility_kind: IfcFacilityKind,
    pub source_unit: Option<LinearUnit>,
    pub export_unit: Option<LinearUnit>,
    pub crs_override: Option<String>,
    pub receipt_sha256: Option<String>,
}

impl Default for IfcExportOptions {
    fn default() -> Self {
        Self {
            project_name: "PointCloudCraft Export".into(),
            facility_kind: IfcFacilityKind::Road,
            source_unit: None,
            export_unit: None,
            crs_override: None,
            receipt_sha256: None,
        }
    }
}

/// Summary returned after writing an `IFC4X3_ADD2` deliverable.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IfcExportSummary {
    pub schema: String,
    pub path: PathBuf,
    pub sha256: String,
    pub entity_count: usize,
    pub surface_vertices: usize,
    pub surface_faces: usize,
    pub alignment_segments: usize,
    pub feature_count: usize,
    pub unit: String,
    pub crs: String,
    pub map_conversion_origin: [f64; 3],
}

/// Shared spatial hierarchy & representation context references during export.
pub(crate) struct IfcBackbone {
    pub(crate) owner_history: StepId,
    pub(crate) ctx_body: StepId,
    pub(crate) ctx_axis: StepId,
    pub(crate) site_placement: StepId,
    pub(crate) facility_placement: StepId,
    pub(crate) facility_id: StepId,
    pub(crate) origin_world: [f64; 3],
    pub(crate) unit_label: String,
    pub(crate) crs_name: String,
}

/// Validate destination path for an `.ifc` export (symlink-safe, case-insensitive extension).
pub fn validate_ifc_output_path(out_path: &Path) -> Result<PathBuf> {
    let raw = out_path.to_string_lossy();
    if raw.trim().is_empty() || raw.chars().any(|c| c.is_control()) {
        return Err(PccError::InvalidData("Invalid IFC output path".into()));
    }
    let ext_ok = out_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("ifc"));
    if !ext_ok {
        return Err(PccError::InvalidData(
            "IFC export requires a .ifc file extension".into(),
        ));
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty()
            && std::fs::symlink_metadata(parent).is_ok_and(|m| m.file_type().is_symlink())
        {
            return Err(PccError::InvalidData(
                "Refusing to export IFC through a symlink parent directory".into(),
            ));
        }
    }
    if let Ok(meta) = std::fs::symlink_metadata(out_path) {
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(
                "Refusing to overwrite a symlink IFC target".into(),
            ));
        }
        if meta.is_dir() {
            return Err(PccError::InvalidData(
                "IFC export destination path is a directory".into(),
            ));
        }
    }
    Ok(out_path.to_path_buf())
}

fn resolve_scale_and_unit(
    cloud: Option<&PointCloud>,
    opts: &IfcExportOptions,
) -> Result<(f64, LinearUnit)> {
    let source = opts
        .source_unit
        .or_else(|| cloud.and_then(|c| LinearUnit::from_crs_units_opt(&c.crs.units)));
    match (source, opts.export_unit) {
        (Some(src), Some(dst)) => Ok((convert_scale_factor(src, dst), dst)),
        (Some(src), None) => Ok((1.0, src)),
        (None, Some(_)) => Err(PccError::InvalidData(
            ERR_UNKNOWN_SOURCE_UNITS_FOR_EXPORT.into(),
        )),
        (None, None) => Ok((1.0, LinearUnit::Meters)),
    }
}

fn choose_origin_world(
    cloud: Option<&PointCloud>,
    surface: Option<&BareEarthSurface>,
    alignment: Option<&CorridorAlignment>,
    dxf: Option<&DxfDocument>,
    scale: f64,
) -> [f64; 3] {
    let raw = if let Some(c) = cloud {
        c.origin_world.to_array()
    } else if let Some(s) = surface {
        s.origin_world
    } else if let Some(a) = alignment.and_then(|al| al.vertices_world.first()) {
        *a
    } else if let Some(pl) = dxf.and_then(|d| d.polylines.first().and_then(|p| p.vertices.first()))
    {
        *pl
    } else if let Some(pt) = dxf.and_then(|d| d.points.first()) {
        pt.pos
    } else {
        [0.0, 0.0, 0.0]
    };
    [raw[0] * scale, raw[1] * scale, raw[2] * scale]
}

fn build_backbone(
    w: &mut StepWriter,
    cloud: Option<&PointCloud>,
    origin_world: [f64; 3],
    unit: LinearUnit,
    opts: &IfcExportOptions,
) -> Result<IfcBackbone> {
    let person = w.add("IFCPERSON", "$,$,'PointCloudCraft',$,$,$,$,$");
    let org = w.add("IFCORGANIZATION", "$,'North Idaho Labs',$,$,$");
    let p_and_o = w.add("IFCPERSONANDORGANIZATION", &format!("{},{},$", person, org));
    let app = w.add(
        "IFCAPPLICATION",
        &format!(
            "{},'{}','PointCloudCraft','pcc'",
            org,
            env!("CARGO_PKG_VERSION")
        ),
    );
    let owner_history = w.add(
        "IFCOWNERHISTORY",
        &format!("{},{},$,.NOCHANGE.,$,$,$,0", p_and_o, app),
    );

    let si_metre = w.add("IFCSIUNIT", "*,.LENGTHUNIT.,$,.METRE.");
    let length_unit = match unit {
        LinearUnit::Meters => si_metre,
        LinearUnit::InternationalFeet => {
            let dim = w.add("IFCDIMENSIONALEXPONENTS", "1,0,0,0,0,0,0");
            let factor = format_step_real(LinearUnit::InternationalFeet.meters_per_unit())?;
            let meas = w.add(
                "IFCMEASUREWITHUNIT",
                &format!("IFCLENGTHMEASURE({}),{}", factor, si_metre),
            );
            w.add(
                "IFCCONVERSIONBASEDUNIT",
                &format!("{},.LENGTHUNIT.,'FOOT',{}", dim, meas),
            )
        }
        LinearUnit::UsSurveyFeet => {
            let dim = w.add("IFCDIMENSIONALEXPONENTS", "1,0,0,0,0,0,0");
            let factor = format_step_real(LinearUnit::UsSurveyFeet.meters_per_unit())?;
            let meas = w.add(
                "IFCMEASUREWITHUNIT",
                &format!("IFCLENGTHMEASURE({}),{}", factor, si_metre),
            );
            w.add(
                "IFCCONVERSIONBASEDUNIT",
                &format!("{},.LENGTHUNIT.,'US SURVEY FOOT',{}", dim, meas),
            )
        }
    };
    let angle_unit = w.add("IFCSIUNIT", "*,.PLANEANGLEUNIT.,$,.RADIAN.");
    let units = w.add(
        "IFCUNITASSIGNMENT",
        &format!("({},{})", length_unit, angle_unit),
    );

    let origin_3d = w.add("IFCCARTESIANPOINT", "(0.,0.,0.)");
    let dir_z = w.add("IFCDIRECTION", "(0.,0.,1.)");
    let dir_x = w.add("IFCDIRECTION", "(1.,0.,0.)");
    let world_ax = w.add(
        "IFCAXIS2PLACEMENT3D",
        &format!("{},{},{}", origin_3d, dir_z, dir_x),
    );
    let ctx_model = w.add(
        "IFCGEOMETRICREPRESENTATIONCONTEXT",
        &format!("$,'Model',3,1.E-5,{},$", world_ax),
    );
    let ctx_body = w.add(
        "IFCGEOMETRICREPRESENTATIONSUBCONTEXT",
        &format!("'Body','Model',*,*,*,*,{},$,.MODEL_VIEW.,$", ctx_model),
    );
    let ctx_axis = w.add(
        "IFCGEOMETRICREPRESENTATIONSUBCONTEXT",
        &format!("'Axis','Model',*,*,*,*,{},$,.MODEL_VIEW.,$", ctx_model),
    );

    let crs_name = opts
        .crs_override
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| cloud.map(|c| c.crs.label.clone()))
        .unwrap_or_else(|| "LOCAL".into());
    let projected_crs = w.add(
        "IFCPROJECTEDCRS",
        &format!(
            "{},'PointCloudCraft CRS',$,$,$,$,{}",
            escape_step_string(&crs_name),
            length_unit
        ),
    );
    w.add(
        "IFCMAPCONVERSION",
        &format!(
            "{},{},{},{},{},1.,0.,1.",
            ctx_model,
            projected_crs,
            format_step_real(origin_world[0])?,
            format_step_real(origin_world[1])?,
            format_step_real(origin_world[2])?
        ),
    );

    let proj_guid = ifc_guid_from_seed(&format!("pcc:project:{}", opts.project_name));
    let project = w.add(
        "IFCPROJECT",
        &format!(
            "{},{},{},$,$,$,$,({}),{}",
            escape_step_string(&proj_guid),
            owner_history,
            escape_step_string(&opts.project_name),
            ctx_model,
            units
        ),
    );

    let site_placement = w.add("IFCLOCALPLACEMENT", &format!("$,{}", world_ax));
    let site_guid = ifc_guid_from_seed(&format!("pcc:site:{}", opts.project_name));
    let site = w.add(
        "IFCSITE",
        &format!(
            "{},{},'Site',$,$,{},$,$,.ELEMENT.,$,$,$,$,$",
            escape_step_string(&site_guid),
            owner_history,
            site_placement
        ),
    );
    let rel_ps_guid = ifc_guid_from_seed(&format!("pcc:rel:proj-site:{}", opts.project_name));
    w.add(
        "IFCRELAGGREGATES",
        &format!(
            "{},{},$,$,{},({})",
            escape_step_string(&rel_ps_guid),
            owner_history,
            project,
            site
        ),
    );

    let facility_ax = w.add(
        "IFCAXIS2PLACEMENT3D",
        &format!("{},{},{}", origin_3d, dir_z, dir_x),
    );
    let facility_placement = w.add(
        "IFCLOCALPLACEMENT",
        &format!("{},{}", site_placement, facility_ax),
    );
    let facility_guid = ifc_guid_from_seed(&format!("pcc:facility:{}", opts.project_name));
    let facility_label = match opts.facility_kind {
        IfcFacilityKind::Road => "Corridor Road",
        IfcFacilityKind::Facility => "Site Facility",
    };
    let facility_id = w.add(
        opts.facility_kind.entity_name(),
        &format!(
            "{},{},{},$,$,{},$,$,.ELEMENT.",
            escape_step_string(&facility_guid),
            owner_history,
            escape_step_string(facility_label),
            facility_placement
        ),
    );
    let rel_sf_guid = ifc_guid_from_seed(&format!("pcc:rel:site-facility:{}", opts.project_name));
    w.add(
        "IFCRELAGGREGATES",
        &format!(
            "{},{},$,$,{},({})",
            escape_step_string(&rel_sf_guid),
            owner_history,
            site,
            facility_id
        ),
    );

    Ok(IfcBackbone {
        owner_history,
        ctx_body,
        ctx_axis,
        site_placement,
        facility_placement,
        facility_id,
        origin_world,
        unit_label: unit.short_unit().to_string(),
        crs_name,
    })
}

/// Export bare-earth TIN surface, corridor alignment, and/or CAD/QA features as `IFC4X3_ADD2`.
pub fn export_ifc43(
    out_path: &Path,
    cloud: Option<&PointCloud>,
    surface: Option<&BareEarthSurface>,
    alignment: Option<&CorridorAlignment>,
    dxf: Option<&DxfDocument>,
    qa: Option<&QaQueue>,
    opts: &IfcExportOptions,
) -> Result<IfcExportSummary> {
    let valid_path = validate_ifc_output_path(out_path)?;
    let has_surface = surface.is_some_and(|s| !s.nodes.is_empty() && !s.faces.is_empty());
    let has_alignment = alignment.is_some();
    let has_dxf = dxf.is_some_and(|d| !d.polylines.is_empty() || !d.points.is_empty());
    if !has_surface && !has_alignment && !has_dxf {
        return Err(PccError::InvalidData(
            "IFC 4.3 export requires at least one of surface, alignment, or non-empty DXF features"
                .into(),
        ));
    }

    let (scale, unit) = resolve_scale_and_unit(cloud, opts)?;
    let origin_world = choose_origin_world(cloud, surface, alignment, dxf, scale);
    let mut w = StepWriter::new();
    let bb = build_backbone(&mut w, cloud, origin_world, unit, opts)?;
    let receipt_sha = opts.receipt_sha256.as_deref();

    let mut contained = Vec::new();
    let mut surface_vertices = 0;
    let mut surface_faces = 0;
    let mut alignment_segments = 0;
    let mut feature_count = 0;

    if let Some(s) = surface.filter(|s| !s.nodes.is_empty() && !s.faces.is_empty()) {
        let (elem, nv, nf) = export_surface_entity(&mut w, &bb, s, scale, receipt_sha)?;
        contained.push(elem);
        surface_vertices = nv;
        surface_faces = nf;
    }
    if let Some(a) = alignment {
        let (elem, ns) = export_alignment_entity(&mut w, &bb, a, scale, receipt_sha)?;
        contained.push(elem);
        alignment_segments = ns;
    }
    if let Some(d) = dxf.filter(|d| !d.polylines.is_empty() || !d.points.is_empty()) {
        let elems = export_dxf_features(&mut w, &bb, d, qa, cloud, scale, receipt_sha)?;
        feature_count = elems.len();
        contained.extend(elems);
    }

    if !contained.is_empty() {
        let list = contained
            .iter()
            .map(|e| e.to_string())
            .collect::<Vec<_>>()
            .join(",");
        w.add(
            "IFCRELCONTAINEDINSPATIALSTRUCTURE",
            &format!(
                "{},{},'PCC Elements',$,({}),{}",
                escape_step_string(&ifc_guid_from_seed(&format!(
                    "pcc:contain:{}",
                    opts.project_name
                ))),
                bb.owner_history,
                list,
                bb.facility_id
            ),
        );
    }

    let fname = valid_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("export.ifc");
    let step_text = w.finish(fname, "PointCloudCraft IFC 4.3 Export", IFC4X3_SCHEMA);
    let bytes = step_text.as_bytes();
    atomic_write_bytes(&valid_path, bytes)?;

    Ok(IfcExportSummary {
        schema: IFC4X3_SCHEMA.to_string(),
        path: valid_path,
        sha256: sha256_bytes(bytes),
        entity_count: w.entity_count(),
        surface_vertices,
        surface_faces,
        alignment_segments,
        feature_count,
        unit: bb.unit_label,
        crs: bb.crs_name,
        map_conversion_origin: bb.origin_world,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DxfPoint3d, DxfPolyline3d};

    fn sample_surface() -> BareEarthSurface {
        BareEarthSurface {
            origin_world: [500_000.0, 5_100_000.0, 750.0],
            nodes: vec![
                [500_000.0, 5_100_000.0, 750.0],
                [500_010.0, 5_100_000.0, 750.2],
                [500_000.0, 5_100_010.0, 750.1],
                [500_010.0, 5_100_010.0, 750.4],
            ],
            faces: vec![[0, 1, 2], [1, 3, 2]],
            contours: Vec::new(),
            z_min: 750.0,
            z_max: 750.4,
        }
    }

    fn sample_dxf() -> DxfDocument {
        DxfDocument {
            polylines: vec![DxfPolyline3d {
                layer: "CURB".into(),
                vertices: vec![
                    [500_000.0, 5_100_000.0, 750.15],
                    [500_010.0, 5_100_000.0, 750.25],
                ],
                closed: false,
            }],
            points: vec![
                DxfPoint3d {
                    layer: "POLE".into(),
                    pos: [500_002.0, 5_100_005.0, 750.2],
                },
                DxfPoint3d {
                    layer: "SIGN".into(),
                    pos: [500_004.0, 5_100_005.0, 750.3],
                },
                DxfPoint3d {
                    layer: "ADA_CURB_RAMP".into(),
                    pos: [500_006.0, 5_100_001.0, 750.1],
                },
                DxfPoint3d {
                    layer: "STORM_INLET".into(),
                    pos: [500_008.0, 5_100_002.0, 750.0],
                },
            ],
            header_comment: None,
        }
    }

    fn check_balanced_parens(step: &str) {
        let mut depth = 0i32;
        let mut in_str = false;
        let chars: Vec<char> = step.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if in_str {
                if c == '\'' {
                    if i + 1 < chars.len() && chars[i + 1] == '\'' {
                        i += 1;
                    } else {
                        in_str = false;
                    }
                }
            } else {
                match c {
                    '\'' => in_str = true,
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        assert!(depth >= 0, "unmatched ')'");
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        assert_eq!(depth, 0, "unbalanced parens");
        assert!(!in_str, "unterminated STEP string");
    }

    #[test]
    fn export_ifc43_writes_surface_alignment_assets_and_map_conversion() {
        let dir = std::env::temp_dir().join(format!("pcc_ifc_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("corridor.ifc");

        let surf = sample_surface();
        let align = CorridorAlignment::from_polyline(
            "Main St",
            vec![
                [500_000.0, 5_100_000.0, 750.0],
                [500_010.0, 5_100_000.0, 750.2],
                [500_010.0, 5_100_010.0, 750.4],
            ],
            100.0,
        )
        .unwrap();
        let dxf = sample_dxf();
        let opts = IfcExportOptions {
            project_name: "Test Corridor".into(),
            facility_kind: IfcFacilityKind::Road,
            source_unit: Some(LinearUnit::Meters),
            export_unit: Some(LinearUnit::UsSurveyFeet),
            crs_override: Some("EPSG:26911".into()),
            receipt_sha256: Some("abc123".into()),
        };

        let s1 = export_ifc43(
            &out,
            None,
            Some(&surf),
            Some(&align),
            Some(&dxf),
            None,
            &opts,
        )
        .unwrap();
        let text1 = std::fs::read_to_string(&out).unwrap();
        check_balanced_parens(&text1);

        assert_eq!(s1.schema, "IFC4X3_ADD2");
        assert_eq!(s1.surface_vertices, 4);
        assert_eq!(s1.surface_faces, 2);
        assert_eq!(s1.alignment_segments, 2);
        assert_eq!(s1.feature_count, 5);
        assert_eq!(s1.unit, "us-ft");
        assert!(text1.contains("FILE_SCHEMA(('IFC4X3_ADD2'));"));
        assert!(text1.contains("US SURVEY FOOT"));
        assert!(text1.contains("IFCPROJECTEDCRS('EPSG:26911'"));
        assert!(text1.contains("IFCMAPCONVERSION("));
        assert!(text1.contains("IFCTRIANGULATEDFACESET("));
        assert!(text1.contains("IFCALIGNMENT("));
        assert!(text1.contains("IFCKERB("));
        assert!(text1.contains("IFCSIGN("));
        assert!(text1.contains("IFCRAMP("));
        assert!(text1.contains("IFCPIPEFITTING("));
        assert!(text1.contains("Pset_PccExtraction"));
        assert!(text1.contains("abc123"));

        let expected_e = 500_000.0 * (3937.0 / 1200.0);
        assert!((s1.map_conversion_origin[0] - expected_e).abs() < 1e-6);

        let s2 = export_ifc43(
            &out,
            None,
            Some(&surf),
            Some(&align),
            Some(&dxf),
            None,
            &opts,
        )
        .unwrap();
        assert_eq!(s1.sha256, s2.sha256);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_ifc43_rejects_empty_and_bad_extension() {
        let dir = std::env::temp_dir().join(format!("pcc_ifc_err_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let bad_ext = dir.join("out.dxf");
        assert!(export_ifc43(
            &bad_ext,
            None,
            Some(&sample_surface()),
            None,
            None,
            None,
            &IfcExportOptions::default()
        )
        .is_err());

        let empty = dir.join("empty.ifc");
        assert!(export_ifc43(
            &empty,
            None,
            None,
            None,
            None,
            None,
            &IfcExportOptions::default()
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
