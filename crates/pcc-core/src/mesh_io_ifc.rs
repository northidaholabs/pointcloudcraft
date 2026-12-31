//! Pure-Rust explicit-mesh `.ifc` reader (`IfcTriangulatedFaceSet`, `IfcPolygonalFaceSet`,
//! `IfcFacetedBrep`) with recursive `IfcLocalPlacement`, `IfcMapConversion` world origin shift,
//! `IfcGloballyUniqueId` attribution, and structured skip warnings for implicit CSG/swept solids.

use crate::mesh::{MeshElementMeta, MeshImportWarning, ReferenceMesh};
use crate::{PccError, Result};
use glam::{DMat4, DVec3};
use std::collections::HashMap;
use std::path::Path;

const IMPLICIT_SOLID_TYPES: &[&str] = &[
    "IFCEXTRUDEDAREASOLID",
    "IFCREVOLVEDAREASOLID",
    "IFCSWEPTDISKSOLID",
    "IFCBOOLEANRESULT",
    "IFCBOOLEANCLIPPINGRESULT",
    "IFCCSGSOLID",
    "IFCFACETEDBREPWITHVOIDS",
];

const NON_PRODUCT_ENTITIES: &[&str] = &[
    "IFCPROJECT",
    "IFCSITE",
    "IFCBUILDING",
    "IFCBUILDINGSTOREY",
    "IFCSPACE",
    "IFCPRODUCTDEFINITIONSHAPE",
    "IFCSHAPEREPRESENTATION",
    "IFCLOCALPLACEMENT",
    "IFCAXIS2PLACEMENT3D",
    "IFCCARTESIANPOINT",
    "IFCDIRECTION",
];

#[derive(Debug, Clone)]
struct RawEntity {
    kind: String,
    args: String,
}

/// Load explicit tessellated geometry from an ISO-10303-21 `.ifc` file.
pub fn load_explicit_ifc_mesh(path: &Path) -> Result<ReferenceMesh> {
    let raw = std::fs::read_to_string(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ifc_model")
        .to_string();
    parse_explicit_ifc_str(&raw, &stem)
}

/// Parse explicit tessellated geometry from an ISO-10303-21 `.ifc` string.
pub fn parse_explicit_ifc_str(raw: &str, name: &str) -> Result<ReferenceMesh> {
    if !raw.contains("ISO-10303-21") {
        return Err(PccError::InvalidData(
            "Input .ifc file is missing ISO-10303-21 header".into(),
        ));
    }
    let entities = scan_step_entities(raw);
    let map_conv = parse_map_conversion(&entities);

    let mut out = ReferenceMesh {
        name: name.to_string(),
        source_format: "ifc".into(),
        origin_world: map_conv.origin,
        vertices: Vec::new(),
        triangles: Vec::new(),
        element_idx: Vec::new(),
        elements: Vec::new(),
        warnings: Vec::new(),
    };

    let mut skipped_count = 0usize;
    let mut skipped_guids: Vec<String> = Vec::new();

    let mut sorted_ids: Vec<u64> = entities.keys().copied().collect();
    sorted_ids.sort_unstable();

    for id in sorted_ids {
        let ent = &entities[&id];
        if NON_PRODUCT_ENTITIES.contains(&ent.kind.as_str()) {
            continue;
        }
        let args = split_top_level_args(&ent.args);
        if args.len() < 7 {
            continue;
        }
        // Heuristic matching IFC product attribute layout:
        // (GlobalId, OwnerHistory, Name, Description, ObjectType, ObjectPlacement, Representation, ...)
        let Some(guid) = unquote_step_str(args[0]) else {
            continue;
        };
        if guid.len() != 22 {
            continue;
        }
        let Some(rep_id) = parse_ref(args[6]) else {
            continue;
        };
        let Some(rep_ent) = entities.get(&rep_id) else {
            continue;
        };
        if rep_ent.kind != "IFCPRODUCTDEFINITIONSHAPE" {
            continue;
        }
        let placement_id = parse_ref(args[5]);
        let xform = resolve_local_placement(&entities, placement_id, 0);
        let elem_name = unquote_step_str(args[2])
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("{} #{}", ent.kind, id));

        let mut elem_tris: Vec<([f64; 3], [f64; 3], [f64; 3])> = Vec::new();
        let mut saw_implicit = false;
        collect_product_geometry(&entities, rep_id, &mut elem_tris, &mut saw_implicit);

        if elem_tris.is_empty() {
            if saw_implicit {
                skipped_count += 1;
                if skipped_guids.len() < 50 {
                    skipped_guids.push(guid);
                }
            }
            continue;
        }

        let eidx = out.elements.len() as u32;
        out.elements.push(MeshElementMeta {
            guid: Some(guid),
            name: elem_name,
            ifc_type: Some(ent.kind.clone()),
        });
        for (a, b, c) in elem_tris {
            let base = out.vertices.len() as u32;
            for pt in [a, b, c] {
                let local = xform.transform_point3(DVec3::from_array(pt));
                let scaled = apply_map_conv_local(&map_conv, local);
                out.vertices.push(scaled.to_array());
            }
            out.triangles.push([base, base + 1, base + 2]);
            out.element_idx.push(eidx);
        }
    }

    if skipped_count > 0 {
        out.warnings.push(MeshImportWarning {
            code: "unsupported_implicit_ifc_solids_skipped".into(),
            message: format!(
                "Skipped {} IFC element(s) with implicit CSG/swept solids; export explicit triangulated meshes or .glb for full comparison.",
                skipped_count
            ),
            count: skipped_count,
            sample_guids: skipped_guids,
        });
    }

    if out.elements.is_empty() {
        out.elements.push(MeshElementMeta {
            guid: None,
            name: name.to_string(),
            ifc_type: None,
        });
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct MapConv {
    origin: DVec3,
    cos_a: f64,
    sin_a: f64,
    scale: f64,
}

impl Default for MapConv {
    fn default() -> Self {
        Self {
            origin: DVec3::ZERO,
            cos_a: 1.0,
            sin_a: 0.0,
            scale: 1.0,
        }
    }
}

fn apply_map_conv_local(mc: &MapConv, p: DVec3) -> DVec3 {
    let sx = p.x * mc.scale;
    let sy = p.y * mc.scale;
    DVec3::new(
        sx * mc.cos_a - sy * mc.sin_a,
        sx * mc.sin_a + sy * mc.cos_a,
        p.z * mc.scale,
    )
}

fn parse_map_conversion(entities: &HashMap<u64, RawEntity>) -> MapConv {
    for ent in entities.values() {
        if ent.kind == "IFCMAPCONVERSION" {
            let args = split_top_level_args(&ent.args);
            if args.len() >= 5 {
                let e = parse_step_f64(args[2]).unwrap_or(0.0);
                let n = parse_step_f64(args[3]).unwrap_or(0.0);
                let h = parse_step_f64(args[4]).unwrap_or(0.0);
                let xa = args.get(5).and_then(|s| parse_step_f64(s)).unwrap_or(1.0);
                let xo = args.get(6).and_then(|s| parse_step_f64(s)).unwrap_or(0.0);
                let sc = args.get(7).and_then(|s| parse_step_f64(s)).unwrap_or(1.0);
                let norm = (xa * xa + xo * xo).sqrt();
                let (cos_a, sin_a) = if norm > 1e-12 {
                    (xa / norm, xo / norm)
                } else {
                    (1.0, 0.0)
                };
                return MapConv {
                    origin: DVec3::new(e, n, h),
                    cos_a,
                    sin_a,
                    scale: if sc.is_finite() && sc > 0.0 { sc } else { 1.0 },
                };
            }
        }
    }
    MapConv::default()
}

fn collect_product_geometry(
    entities: &HashMap<u64, RawEntity>,
    pds_id: u64,
    out_tris: &mut Vec<([f64; 3], [f64; 3], [f64; 3])>,
    saw_implicit: &mut bool,
) {
    let Some(pds) = entities.get(&pds_id) else {
        return;
    };
    let args = split_top_level_args(&pds.args);
    let Some(reps_raw) = args.get(2) else { return };
    for rep_id in parse_ref_list(reps_raw) {
        let Some(rep) = entities.get(&rep_id) else {
            continue;
        };
        if rep.kind != "IFCSHAPEREPRESENTATION" {
            continue;
        }
        let rargs = split_top_level_args(&rep.args);
        let Some(items_raw) = rargs.get(3) else {
            continue;
        };
        for item_id in parse_ref_list(items_raw) {
            extract_item_geometry(
                entities,
                item_id,
                DMat4::IDENTITY,
                out_tris,
                saw_implicit,
                0,
            );
        }
    }
}

fn extract_item_geometry(
    entities: &HashMap<u64, RawEntity>,
    item_id: u64,
    xform: DMat4,
    out_tris: &mut Vec<([f64; 3], [f64; 3], [f64; 3])>,
    saw_implicit: &mut bool,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    let Some(ent) = entities.get(&item_id) else {
        return;
    };
    let args = split_top_level_args(&ent.args);
    match ent.kind.as_str() {
        "IFCTRIANGULATEDFACESET" => {
            if let (Some(pts_id), Some(idx_raw)) =
                (args.first().and_then(|s| parse_ref(s)), args.get(3))
            {
                let pts = read_point_list_3d(entities, pts_id);
                for face in parse_int_tuple_list(idx_raw) {
                    if face.len() >= 3 {
                        push_fan_tris(&pts, &face, xform, out_tris);
                    }
                }
            }
        }
        "IFCPOLYGONALFACESET" => {
            if let (Some(pts_id), Some(faces_raw)) =
                (args.first().and_then(|s| parse_ref(s)), args.get(2))
            {
                let pts = read_point_list_3d(entities, pts_id);
                for fid in parse_ref_list(faces_raw) {
                    if let Some(fent) = entities.get(&fid) {
                        if fent.kind == "IFCINDEXEDPOLYGONALFACE" {
                            let fargs = split_top_level_args(&fent.args);
                            if let Some(idx_raw) = fargs.first() {
                                let face = parse_int_list(idx_raw);
                                push_fan_tris(&pts, &face, xform, out_tris);
                            }
                        }
                    }
                }
            }
        }
        "IFCFACETEDBREP" => {
            if let Some(shell_id) = args.first().and_then(|s| parse_ref(s)) {
                extract_faceted_brep_shell(entities, shell_id, xform, out_tris);
            }
        }
        kind if IMPLICIT_SOLID_TYPES.contains(&kind) => {
            *saw_implicit = true;
        }
        _ => {}
    }
}

fn push_fan_tris(
    pts: &[[f64; 3]],
    one_based: &[usize],
    xform: DMat4,
    out_tris: &mut Vec<([f64; 3], [f64; 3], [f64; 3])>,
) {
    if one_based.len() < 3 {
        return;
    }
    let get = |idx1: usize| -> Option<[f64; 3]> {
        let idx = idx1.checked_sub(1)?;
        let p = *pts.get(idx)?;
        Some(xform.transform_point3(DVec3::from_array(p)).to_array())
    };
    let Some(v0) = get(one_based[0]) else { return };
    for k in 1..one_based.len() - 1 {
        if let (Some(v1), Some(v2)) = (get(one_based[k]), get(one_based[k + 1])) {
            out_tris.push((v0, v1, v2));
        }
    }
}

fn extract_faceted_brep_shell(
    entities: &HashMap<u64, RawEntity>,
    shell_id: u64,
    xform: DMat4,
    out_tris: &mut Vec<([f64; 3], [f64; 3], [f64; 3])>,
) {
    let Some(shell) = entities.get(&shell_id) else {
        return;
    };
    let sargs = split_top_level_args(&shell.args);
    let Some(faces_raw) = sargs.first() else {
        return;
    };
    for face_id in parse_ref_list(faces_raw) {
        let Some(face) = entities.get(&face_id) else {
            continue;
        };
        let fargs = split_top_level_args(&face.args);
        let Some(bounds_raw) = fargs.first() else {
            continue;
        };
        for bound_id in parse_ref_list(bounds_raw) {
            let Some(bound) = entities.get(&bound_id) else {
                continue;
            };
            if bound.kind != "IFCFACEOUTERBOUND" && bound.kind != "IFCFACEBOUND" {
                continue;
            }
            let bargs = split_top_level_args(&bound.args);
            let Some(loop_id) = bargs.first().and_then(|s| parse_ref(s)) else {
                continue;
            };
            let Some(ploop) = entities.get(&loop_id) else {
                continue;
            };
            let largs = split_top_level_args(&ploop.args);
            let Some(pts_raw) = largs.first() else {
                continue;
            };
            let mut ring: Vec<[f64; 3]> = Vec::new();
            for pid in parse_ref_list(pts_raw) {
                if let Some(p) = read_cartesian_point(entities, pid) {
                    ring.push(xform.transform_point3(p).to_array());
                }
            }
            for k in 1..ring.len().saturating_sub(1) {
                out_tris.push((ring[0], ring[k], ring[k + 1]));
            }
        }
    }
}

fn read_point_list_3d(entities: &HashMap<u64, RawEntity>, id: u64) -> Vec<[f64; 3]> {
    let Some(ent) = entities.get(&id) else {
        return Vec::new();
    };
    let args = split_top_level_args(&ent.args);
    let Some(list_raw) = args.first() else {
        return Vec::new();
    };
    parse_float_tuple_list(list_raw)
}

fn read_cartesian_point(entities: &HashMap<u64, RawEntity>, id: u64) -> Option<DVec3> {
    let ent = entities.get(&id)?;
    let args = split_top_level_args(&ent.args);
    let nums = parse_float_list(args.first()?);
    Some(DVec3::new(
        nums.first().copied().unwrap_or(0.0),
        nums.get(1).copied().unwrap_or(0.0),
        nums.get(2).copied().unwrap_or(0.0),
    ))
}

fn read_direction(entities: &HashMap<u64, RawEntity>, id: u64) -> Option<DVec3> {
    let v = read_cartesian_point(entities, id)?;
    let l = v.length();
    if l > 1e-12 {
        Some(v / l)
    } else {
        None
    }
}

fn resolve_local_placement(
    entities: &HashMap<u64, RawEntity>,
    placement_id: Option<u64>,
    depth: usize,
) -> DMat4 {
    if depth > 64 {
        return DMat4::IDENTITY;
    }
    let Some(pid) = placement_id else {
        return DMat4::IDENTITY;
    };
    let Some(ent) = entities.get(&pid) else {
        return DMat4::IDENTITY;
    };
    if ent.kind != "IFCLOCALPLACEMENT" {
        return DMat4::IDENTITY;
    }
    let args = split_top_level_args(&ent.args);
    let parent =
        resolve_local_placement(entities, args.first().and_then(|s| parse_ref(s)), depth + 1);
    let rel = args
        .get(1)
        .and_then(|s| parse_ref(s))
        .map(|id| read_axis2_placement_3d(entities, id))
        .unwrap_or(DMat4::IDENTITY);
    parent * rel
}

fn read_axis2_placement_3d(entities: &HashMap<u64, RawEntity>, id: u64) -> DMat4 {
    let Some(ent) = entities.get(&id) else {
        return DMat4::IDENTITY;
    };
    let args = split_top_level_args(&ent.args);
    let loc = args
        .first()
        .and_then(|s| parse_ref(s))
        .and_then(|r| read_cartesian_point(entities, r))
        .unwrap_or(DVec3::ZERO);
    let z = args
        .get(1)
        .and_then(|s| parse_ref(s))
        .and_then(|r| read_direction(entities, r))
        .unwrap_or(DVec3::Z);
    let ref_x = args
        .get(2)
        .and_then(|s| parse_ref(s))
        .and_then(|r| read_direction(entities, r))
        .unwrap_or_else(|| if z.x.abs() < 0.9 { DVec3::X } else { DVec3::Y });
    let y = z.cross(ref_x).normalize_or_zero();
    let x = if y.length_squared() > 1e-12 {
        y.cross(z).normalize()
    } else {
        DVec3::X
    };
    let y = z.cross(x).normalize();
    DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), loc.extend(1.0))
}

fn scan_step_entities(raw: &str) -> HashMap<u64, RawEntity> {
    let mut map = HashMap::new();
    let mut buf = String::new();
    let mut in_data = false;
    let mut in_str = false;

    for line in raw.lines() {
        let t = line.trim();
        if t.eq_ignore_ascii_case("DATA;") {
            in_data = true;
            continue;
        }
        if t.eq_ignore_ascii_case("ENDSEC;") && in_data {
            break;
        }
        if !in_data || t.is_empty() || t.starts_with("/*") {
            continue;
        }
        for ch in line.chars() {
            buf.push(ch);
            if ch == '\'' {
                in_str = !in_str;
            } else if ch == ';' && !in_str {
                if let Some((id, ent)) = parse_step_statement(buf.trim()) {
                    map.insert(id, ent);
                }
                buf.clear();
            }
        }
        buf.push(' ');
    }
    map
}

fn parse_step_statement(stmt: &str) -> Option<(u64, RawEntity)> {
    let s = stmt.strip_prefix('#')?.strip_suffix(';')?.trim();
    let eq = s.find('=')?;
    let id: u64 = s[..eq].trim().parse().ok()?;
    let rest = s[eq + 1..].trim();
    let lp = rest.find('(')?;
    let rp = rest.rfind(')')?;
    if rp < lp {
        return None;
    }
    let kind = rest[..lp].trim().to_ascii_uppercase();
    let args = rest[lp + 1..rp].to_string();
    Some((id, RawEntity { kind, args }))
}

fn split_top_level_args(s: &str) -> Vec<&str> {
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
    if start <= s.len() && !s[start..].trim().is_empty() {
        out.push(s[start..].trim());
    }
    out
}

fn unquote_step_str(tok: &str) -> Option<String> {
    let t = tok.trim();
    if t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2 {
        Some(t[1..t.len() - 1].replace("''", "'"))
    } else {
        None
    }
}

fn parse_ref(tok: &str) -> Option<u64> {
    tok.trim().strip_prefix('#')?.trim().parse().ok()
}

fn parse_ref_list(raw: &str) -> Vec<u64> {
    raw.trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .filter_map(parse_ref)
        .collect()
}

fn parse_step_f64(tok: &str) -> Option<f64> {
    tok.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_float_list(raw: &str) -> Vec<f64> {
    raw.trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .filter_map(parse_step_f64)
        .collect()
}

fn parse_int_list(raw: &str) -> Vec<usize> {
    raw.trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .split(',')
        .filter_map(|t| t.trim().parse::<usize>().ok())
        .collect()
}

fn parse_tuple_slices(raw: &str) -> Vec<&str> {
    let inner = raw.trim();
    let inner = inner
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(inner);
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    for (i, ch) in inner.char_indices() {
        if ch == '(' {
            if depth == 0 {
                start = Some(i + 1);
            }
            depth += 1;
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                if let Some(s) = start.take() {
                    out.push(&inner[s..i]);
                }
            }
        }
    }
    out
}

fn parse_float_tuple_list(raw: &str) -> Vec<[f64; 3]> {
    parse_tuple_slices(raw)
        .into_iter()
        .filter_map(|t| {
            let v = parse_float_list(t);
            if v.len() >= 3 {
                Some([v[0], v[1], v[2]])
            } else {
                None
            }
        })
        .collect()
}

fn parse_int_tuple_list(raw: &str) -> Vec<Vec<usize>> {
    parse_tuple_slices(raw)
        .into_iter()
        .map(parse_int_list)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_ifc_triangulated_with_map_conversion_and_implicit_warning() {
        let ifc = r#"ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4X3_ADD2'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCDIRECTION((0.,0.,1.));
#3=IFCDIRECTION((1.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);
#5=IFCLOCALPLACEMENT($,#4);
#6=IFCMAPCONVERSION(#10,#11,500000.,5200000.,650.,1.,0.,1.);
#20=IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(2.,0.,0.),(0.,2.,0.)));
#21=IFCTRIANGULATEDFACESET(#20,$,.T.,((1,2,3)),$);
#22=IFCSHAPEREPRESENTATION(#12,'Body','Tessellation',(#21));
#23=IFCPRODUCTDEFINITIONSHAPE($,$,(#22));
#24=IFCSLAB('1111111111111111111111',$,'DeckSlab',$,$,#5,#23,$);
#30=IFCEXTRUDEDAREASOLID(#31,#4,#2,3.0);
#32=IFCSHAPEREPRESENTATION(#12,'Body','SweptSolid',(#30));
#33=IFCPRODUCTDEFINITIONSHAPE($,$,(#32));
#34=IFCCOLUMN('2222222222222222222222',$,'ImplicitCol',$,$,#5,#33,$);
ENDSEC;
END-ISO-10303-21;
"#;
        let mesh = parse_explicit_ifc_str(ifc, "bridge").expect("ifc parse");
        assert!((mesh.origin_world.x - 500_000.0).abs() < 1e-9);
        assert!((mesh.origin_world.y - 5_200_000.0).abs() < 1e-9);
        assert_eq!(mesh.triangles.len(), 1);
        assert_eq!(mesh.elements.len(), 1);
        assert_eq!(
            mesh.elements[0].guid.as_deref(),
            Some("1111111111111111111111")
        );
        assert_eq!(mesh.elements[0].ifc_type.as_deref(), Some("IFCSLAB"));
        assert_eq!(mesh.warnings.len(), 1);
        assert_eq!(
            mesh.warnings[0].code,
            "unsupported_implicit_ifc_solids_skipped"
        );
        assert_eq!(mesh.warnings[0].count, 1);
        assert_eq!(
            mesh.warnings[0].sample_guids,
            vec!["2222222222222222222222"]
        );
    }
}
