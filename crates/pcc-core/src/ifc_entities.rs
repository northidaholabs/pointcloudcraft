//! Entity writers for `IFC4X3_ADD2` export (`TIN` terrain, `IfcAlignment`, DXF/QA assets,
//! and `Pset_PccExtraction` property sets).

use crate::ifc_export::IfcBackbone;
use crate::ifc_step::{
    escape_step_string, format_step_real, format_step_vec2, format_step_vec3, ifc_guid_from_seed,
    StepId, StepWriter,
};
use crate::{
    feature_id_for_point, feature_id_for_polyline, BareEarthSurface, CorridorAlignment,
    DxfDocument, PccError, PointCloud, QaQueue, Result,
};
use std::collections::HashMap;

struct PsetMeta<'a> {
    seed: &'a str,
    layer: &'a str,
    feature_id: &'a str,
    qa_status: Option<&'a str>,
    receipt_sha256: Option<&'a str>,
}

fn attach_pset_extraction(
    w: &mut StepWriter,
    owner_history: StepId,
    element: StepId,
    meta: PsetMeta<'_>,
) {
    let mut props = Vec::with_capacity(4);
    props.push(w.add(
        "IFCPROPERTYSINGLEVALUE",
        &format!("'Layer',$,IFCTEXT({}),$", escape_step_string(meta.layer)),
    ));
    props.push(w.add(
        "IFCPROPERTYSINGLEVALUE",
        &format!(
            "'FeatureId',$,IFCTEXT({}),$",
            escape_step_string(meta.feature_id)
        ),
    ));
    if let Some(status) = meta.qa_status {
        props.push(w.add(
            "IFCPROPERTYSINGLEVALUE",
            &format!("'QaStatus',$,IFCTEXT({}),$", escape_step_string(status)),
        ));
    }
    if let Some(hash) = meta.receipt_sha256 {
        props.push(w.add(
            "IFCPROPERTYSINGLEVALUE",
            &format!(
                "'SourceReceiptSha256',$,IFCTEXT({}),$",
                escape_step_string(hash)
            ),
        ));
    }
    let prop_list = props
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let pset = w.add(
        "IFCPROPERTYSET",
        &format!(
            "{},{},'Pset_PccExtraction',$,({})",
            escape_step_string(&ifc_guid_from_seed(&format!("pset:{}", meta.seed))),
            owner_history,
            prop_list
        ),
    );
    w.add(
        "IFCRELDEFINESBYPROPERTIES",
        &format!(
            "{},{},$,$,({}),{}",
            escape_step_string(&ifc_guid_from_seed(&format!("reldef:{}", meta.seed))),
            owner_history,
            element,
            pset
        ),
    );
}

pub(crate) fn export_surface_entity(
    w: &mut StepWriter,
    bb: &IfcBackbone,
    surface: &BareEarthSurface,
    scale: f64,
    receipt_sha: Option<&str>,
) -> Result<(StepId, usize, usize)> {
    let mut coords = Vec::with_capacity(surface.nodes.len());
    for n in &surface.nodes {
        coords.push(format_step_vec3([
            n[0] * scale - bb.origin_world[0],
            n[1] * scale - bb.origin_world[1],
            n[2] * scale - bb.origin_world[2],
        ])?);
    }
    let point_list = w.add(
        "IFCCARTESIANPOINTLIST3D",
        &format!("({})", coords.join(",")),
    );
    let mut face_strs = Vec::with_capacity(surface.faces.len());
    for f in &surface.faces {
        if f[0] >= surface.nodes.len() || f[1] >= surface.nodes.len() || f[2] >= surface.nodes.len()
        {
            return Err(PccError::InvalidData(
                "TIN face references out-of-range node index".into(),
            ));
        }
        face_strs.push(format!("({},{},{})", f[0] + 1, f[1] + 1, f[2] + 1));
    }
    let tfs = w.add(
        "IFCTRIANGULATEDFACESET",
        &format!("{},$,.F.,({}),$", point_list, face_strs.join(",")),
    );
    let shape_rep = w.add(
        "IFCSHAPEREPRESENTATION",
        &format!("{},'Body','Tessellation',({})", bb.ctx_body, tfs),
    );
    let prod_shape = w.add("IFCPRODUCTDEFINITIONSHAPE", &format!("$,$,({})", shape_rep));
    let seed = format!(
        "pcc:terrain:{}:{}",
        surface.nodes.len(),
        surface.faces.len()
    );
    let elem = w.add(
        "IFCGEOGRAPHICELEMENT",
        &format!(
            "{},{},'Bare-Earth TIN DTM',$,$,{},{},$,.TERRAIN.",
            escape_step_string(&ifc_guid_from_seed(&seed)),
            bb.owner_history,
            bb.site_placement,
            prod_shape
        ),
    );
    attach_pset_extraction(
        w,
        bb.owner_history,
        elem,
        PsetMeta {
            seed: &seed,
            layer: "TERRAIN_TIN",
            feature_id: &seed,
            qa_status: None,
            receipt_sha256: receipt_sha,
        },
    );
    Ok((elem, surface.nodes.len(), surface.faces.len()))
}

pub(crate) fn export_alignment_entity(
    w: &mut StepWriter,
    bb: &IfcBackbone,
    alignment: &CorridorAlignment,
    scale: f64,
    receipt_sha: Option<&str>,
) -> Result<(StepId, usize)> {
    let mut pt_ids = Vec::with_capacity(alignment.vertices_world.len());
    let mut seg_ids = Vec::new();
    for v in &alignment.vertices_world {
        let local = [
            v[0] * scale - bb.origin_world[0],
            v[1] * scale - bb.origin_world[1],
            v[2] * scale - bb.origin_world[2],
        ];
        pt_ids.push(w.add("IFCCARTESIANPOINT", &format_step_vec3(local)?));
    }
    let poly_args = pt_ids
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let polyline = w.add("IFCPOLYLINE", &format!("({})", poly_args));
    let axis_rep = w.add(
        "IFCSHAPEREPRESENTATION",
        &format!("{},'Axis','Curve3D',({})", bb.ctx_axis, polyline),
    );
    let prod_shape = w.add("IFCPRODUCTDEFINITIONSHAPE", &format!("$,$,({})", axis_rep));
    let al_seed = format!("pcc:alignment:{}", alignment.name);
    let al_id = w.add(
        "IFCALIGNMENT",
        &format!(
            "{},{},{},$,$,{},{},$,.USERDEFINED.",
            escape_step_string(&ifc_guid_from_seed(&al_seed)),
            bb.owner_history,
            escape_step_string(&alignment.name),
            bb.facility_placement,
            prod_shape
        ),
    );

    let hz_seed = format!("{}:horizontal", al_seed);
    let hz_id = w.add(
        "IFCALIGNMENTHORIZONTAL",
        &format!(
            "{},{},{},$,$,{},$,$",
            escape_step_string(&ifc_guid_from_seed(&hz_seed)),
            bb.owner_history,
            escape_step_string(&format!("{} Horizontal", alignment.name)),
            bb.facility_placement
        ),
    );
    w.add(
        "IFCRELAGGREGATES",
        &format!(
            "{},{},$,$,{},({})",
            escape_step_string(&ifc_guid_from_seed(&format!("{}:rel-hz", al_seed))),
            bb.owner_history,
            al_id,
            hz_id
        ),
    );

    for idx in 0..alignment.vertices_world.len().saturating_sub(1) {
        let a = alignment.vertices_world[idx];
        let b = alignment.vertices_world[idx + 1];
        let dx = (b[0] - a[0]) * scale;
        let dy = (b[1] - a[1]) * scale;
        let len = dx.hypot(dy);
        if len < 1e-9 {
            continue;
        }
        let dir_rad = dy.atan2(dx);
        let start_2d = w.add(
            "IFCCARTESIANPOINT",
            &format_step_vec2([
                a[0] * scale - bb.origin_world[0],
                a[1] * scale - bb.origin_world[1],
            ])?,
        );
        let hz_seg = w.add(
            "IFCALIGNMENTHORIZONTALSEGMENT",
            &format!(
                "$,$,{},{},0.,0.,{},$,.LINE.",
                start_2d,
                format_step_real(dir_rad)?,
                format_step_real(len)?
            ),
        );
        let seg_seed = format!("{}:seg:{}", hz_seed, idx);
        let seg_id = w.add(
            "IFCALIGNMENTSEGMENT",
            &format!(
                "{},{},$,$,$,{},$,{}",
                escape_step_string(&ifc_guid_from_seed(&seg_seed)),
                bb.owner_history,
                bb.facility_placement,
                hz_seg
            ),
        );
        seg_ids.push(seg_id);
    }

    if !seg_ids.is_empty() {
        let seg_list = seg_ids
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(",");
        w.add(
            "IFCRELNESTS",
            &format!(
                "{},{},$,$,{},({})",
                escape_step_string(&ifc_guid_from_seed(&format!("{}:nests", hz_seed))),
                bb.owner_history,
                hz_id,
                seg_list
            ),
        );
    }

    attach_pset_extraction(
        w,
        bb.owner_history,
        al_id,
        PsetMeta {
            seed: &al_seed,
            layer: "ALIGNMENT",
            feature_id: &al_seed,
            qa_status: None,
            receipt_sha256: receipt_sha,
        },
    );
    Ok((al_id, seg_ids.len()))
}

fn polyline_ifc_entity(layer: &str) -> &'static str {
    let up = layer.to_ascii_uppercase();
    if up.starts_with("CURB") || up.starts_with("KERB") {
        "IFCKERB"
    } else if up.starts_with("EDGE") || up.starts_with("EP") || up.starts_with("PAVEMENT") {
        "IFCPAVEMENT"
    } else if up.starts_with("CONTOUR") {
        "IFCANNOTATION"
    } else {
        "IFCBUILDINGELEMENTPROXY"
    }
}

fn point_ifc_entity(layer: &str) -> &'static str {
    let up = layer.to_ascii_uppercase();
    if up.starts_with("SIGNAL") {
        "IFCSIGNAL"
    } else if up.starts_with("SIGN") {
        "IFCSIGN"
    } else if up.starts_with("POLE") || up.starts_with("LIGHT") {
        "IFCDISTRIBUTIONELEMENT"
    } else if up.starts_with("ADA_CURB_RAMP") || up.starts_with("CURB_RAMP") {
        "IFCRAMP"
    } else if up.starts_with("STORM_INLET") || up.starts_with("INLET") {
        "IFCPIPEFITTING"
    } else {
        "IFCBUILDINGELEMENTPROXY"
    }
}

fn qa_status_by_feature(
    qa: Option<&QaQueue>,
    cloud: Option<&PointCloud>,
) -> HashMap<String, (String, f32)> {
    let mut map = HashMap::new();
    let origin = cloud.map(|c| c.origin_world.to_array()).unwrap_or([0.0; 3]);
    if let Some(q) = qa {
        for flag in &q.flags {
            let status = format!("{:?}", flag.status).to_ascii_lowercase();
            map.entry(flag.id.clone())
                .or_insert_with(|| (status.clone(), flag.confidence));
            let pos_w = [
                origin[0] + flag.pos_local[0] as f64,
                origin[1] + flag.pos_local[1] as f64,
                origin[2] + flag.pos_local[2] as f64,
            ];
            map.entry(feature_id_for_point(&flag.layer, pos_w))
                .or_insert_with(|| (status.clone(), flag.confidence));
            if flag.polyline_local.len() >= 2 {
                let verts_w: Vec<[f64; 3]> = flag
                    .polyline_local
                    .iter()
                    .map(|p| {
                        [
                            origin[0] + p[0] as f64,
                            origin[1] + p[1] as f64,
                            origin[2] + p[2] as f64,
                        ]
                    })
                    .collect();
                map.entry(feature_id_for_polyline(&flag.layer, &verts_w))
                    .or_insert_with(|| (status.clone(), flag.confidence));
            }
        }
    }
    map
}

pub(crate) fn export_dxf_features(
    w: &mut StepWriter,
    bb: &IfcBackbone,
    dxf: &DxfDocument,
    qa: Option<&QaQueue>,
    cloud: Option<&PointCloud>,
    scale: f64,
    receipt_sha: Option<&str>,
) -> Result<Vec<StepId>> {
    let qa_map = qa_status_by_feature(qa, cloud);
    let mut contained = Vec::with_capacity(dxf.polylines.len() + dxf.points.len());
    let dir_z = w.add("IFCDIRECTION", "(0.,0.,1.)");
    let dir_x = w.add("IFCDIRECTION", "(1.,0.,0.)");

    for (idx, pl) in dxf.polylines.iter().enumerate() {
        if pl.vertices.len() < 2 {
            continue;
        }
        let mut pts = Vec::with_capacity(pl.vertices.len() + usize::from(pl.closed));
        for v in &pl.vertices {
            let local = [
                v[0] * scale - bb.origin_world[0],
                v[1] * scale - bb.origin_world[1],
                v[2] * scale - bb.origin_world[2],
            ];
            pts.push(w.add("IFCCARTESIANPOINT", &format_step_vec3(local)?));
        }
        if pl.closed {
            if let Some(&first) = pts.first() {
                pts.push(first);
            }
        }
        let list = pts
            .iter()
            .map(|p| p.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let poly = w.add("IFCPOLYLINE", &format!("({})", list));
        let rep = w.add(
            "IFCSHAPEREPRESENTATION",
            &format!("{},'Axis','Curve3D',({})", bb.ctx_axis, poly),
        );
        let prod_shape = w.add("IFCPRODUCTDEFINITIONSHAPE", &format!("$,$,({})", rep));
        let fid = feature_id_for_polyline(&pl.layer, &pl.vertices);
        let seed = format!("pcc:pl:{}:{}", idx, fid);
        let entity = polyline_ifc_entity(&pl.layer);
        let elem = if entity == "IFCANNOTATION" {
            w.add(
                entity,
                &format!(
                    "{},{},{},$,$,{},{}",
                    escape_step_string(&ifc_guid_from_seed(&seed)),
                    bb.owner_history,
                    escape_step_string(&pl.layer),
                    bb.facility_placement,
                    prod_shape
                ),
            )
        } else {
            w.add(
                entity,
                &format!(
                    "{},{},{},$,$,{},{},$,$",
                    escape_step_string(&ifc_guid_from_seed(&seed)),
                    bb.owner_history,
                    escape_step_string(&pl.layer),
                    bb.facility_placement,
                    prod_shape
                ),
            )
        };
        let qa_st = qa_map.get(&fid).map(|(s, _)| s.as_str());
        attach_pset_extraction(
            w,
            bb.owner_history,
            elem,
            PsetMeta {
                seed: &seed,
                layer: &pl.layer,
                feature_id: &fid,
                qa_status: qa_st,
                receipt_sha256: receipt_sha,
            },
        );
        contained.push(elem);
    }

    let zero_pt = w.add("IFCCARTESIANPOINT", "(0.,0.,0.)");
    for (idx, pt) in dxf.points.iter().enumerate() {
        let local = [
            pt.pos[0] * scale - bb.origin_world[0],
            pt.pos[1] * scale - bb.origin_world[1],
            pt.pos[2] * scale - bb.origin_world[2],
        ];
        let loc_pt = w.add("IFCCARTESIANPOINT", &format_step_vec3(local)?);
        let ax = w.add(
            "IFCAXIS2PLACEMENT3D",
            &format!("{},{},{}", loc_pt, dir_z, dir_x),
        );
        let place = w.add(
            "IFCLOCALPLACEMENT",
            &format!("{},{}", bb.facility_placement, ax),
        );
        let gset = w.add("IFCGEOMETRICSET", &format!("({})", zero_pt));
        let rep = w.add(
            "IFCSHAPEREPRESENTATION",
            &format!("{},'Axis','GeometricSet',({})", bb.ctx_axis, gset),
        );
        let prod_shape = w.add("IFCPRODUCTDEFINITIONSHAPE", &format!("$,$,({})", rep));
        let fid = feature_id_for_point(&pt.layer, pt.pos);
        let seed = format!("pcc:pt:{}:{}", idx, fid);
        let entity = point_ifc_entity(&pt.layer);
        let elem = w.add(
            entity,
            &format!(
                "{},{},{},$,$,{},{},$,$",
                escape_step_string(&ifc_guid_from_seed(&seed)),
                bb.owner_history,
                escape_step_string(&pt.layer),
                place,
                prod_shape
            ),
        );
        let qa_st = qa_map.get(&fid).map(|(s, _)| s.as_str());
        attach_pset_extraction(
            w,
            bb.owner_history,
            elem,
            PsetMeta {
                seed: &seed,
                layer: &pt.layer,
                feature_id: &fid,
                qa_status: qa_st,
                receipt_sha256: receipt_sha,
            },
        );
        contained.push(elem);
    }

    Ok(contained)
}
