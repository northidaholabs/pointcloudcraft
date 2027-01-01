//! Pure-Rust Survey-Locked **Sim & Robotics Export Pack** (`pcc export-sim`).
//!
//! Emits plain-text **OpenUSD (`.usda`)** with `UsdPhysics.CollisionAPI`, binary **glTF 2.0 (`.glb`)**
//! preserving `extras.ifc_guid`, **ROS 2 / Nav2** occupancy grid(s), voxelized **`anchor_static.laz`**
//! ICP localization prior (excluding noise classes `7, 18`), `sim_manifest.json`, and `receipt.json`.

use crate::export::export_cloud_las_laz;
use crate::mesh::ReferenceMesh;
use crate::sim_nav2::{generate_nav2_maps, Nav2MapArtifact, Nav2SliceOptions};
use crate::subsample::{subsample_point_cloud, SubsampleMethod};
use crate::{sha256_file, write_file_atomic, BareEarthSurface, PccError, PointCloud, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};

/// Options controlling [`export_sim_robotics_pack`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimExportOptions {
    pub scene_name: String,
    pub z_min: f64,
    pub z_max: f64,
    pub resolution: f64,
    pub floor_z: Vec<f64>,
    pub anchor_voxel_size: f64,
    pub exclude_classes: Vec<u8>,
}

impl Default for SimExportOptions {
    fn default() -> Self {
        Self {
            scene_name: "PointCloudCraftSim".into(),
            z_min: 0.15,
            z_max: 2.0,
            resolution: 0.05,
            floor_z: Vec::new(),
            anchor_voxel_size: 0.10,
            exclude_classes: vec![7, 18],
        }
    }
}

/// Complete manifest summary returned by [`export_sim_robotics_pack`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimExportSummary {
    pub out_dir: PathBuf,
    pub usda_path: PathBuf,
    pub usda_sha256: String,
    pub glb_path: PathBuf,
    pub glb_sha256: String,
    pub anchor_laz_path: PathBuf,
    pub anchor_laz_sha256: String,
    pub anchor_point_count: usize,
    pub nav2_maps: Vec<Nav2MapArtifact>,
    pub manifest_path: PathBuf,
    pub receipt_path: PathBuf,
    pub world_origin: [f64; 3],
    pub crs_label: String,
}

#[derive(Debug, Clone)]
struct SimMeshGroup {
    name: String,
    ifc_guid: Option<String>,
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

/// Compile a survey-locked Sim & Robotics pack into `out_dir`.
pub fn export_sim_robotics_pack(
    out_dir: &Path,
    cloud: &PointCloud,
    surface: Option<&BareEarthSurface>,
    mesh: Option<&ReferenceMesh>,
    opts: &SimExportOptions,
) -> Result<SimExportSummary> {
    if !opts.anchor_voxel_size.is_finite() || opts.anchor_voxel_size <= 0.0 {
        return Err(PccError::InvalidData(
            "anchor_voxel_size must be finite and > 0".into(),
        ));
    }
    std::fs::create_dir_all(out_dir)?;

    let groups = build_sim_mesh_groups(cloud, surface, mesh);
    let world_origin = cloud.origin_world.to_array();
    let crs_label = cloud.crs.label.clone();

    // 1. Static ICP anchor cloud (noise classes excluded, voxel subsampled, datum preserved)
    let mut class_mask = u32::MAX;
    for &c in &opts.exclude_classes {
        if c < 32 {
            class_mask &= !(1u32 << c);
        }
    }
    let anchor_path = out_dir.join("anchor_static.laz");
    let anchor_point_count = if cloud.points.is_empty() {
        0
    } else {
        let (thinned, _) = subsample_point_cloud(
            cloud,
            SubsampleMethod::Voxel {
                voxel_size: opts.anchor_voxel_size,
            },
        )?;
        export_cloud_las_laz(&thinned, &anchor_path, class_mask, None)?
    };
    let anchor_sha = if anchor_path.is_file() {
        sha256_file(&anchor_path)?
    } else {
        String::new()
    };

    // 2. ROS 2 / Nav2 occupancy grid(s)
    let nav2_maps = if cloud.points.is_empty() {
        Vec::new()
    } else {
        generate_nav2_maps(
            cloud,
            surface,
            out_dir,
            &Nav2SliceOptions {
                z_min: opts.z_min,
                z_max: opts.z_max,
                resolution: opts.resolution,
                floor_z: opts.floor_z.clone(),
                exclude_classes: opts.exclude_classes.clone(),
            },
        )?
    };

    // 3. Binary glTF 2.0 (scene.glb)
    let glb_path = out_dir.join("scene.glb");
    let glb_bytes = encode_sim_glb(&groups, world_origin, &crs_label)?;
    write_file_atomic(&glb_path, &glb_bytes)?;
    let glb_sha = sha256_file(&glb_path)?;

    // 4. Plain-text OpenUSD (scene.usda) with UsdPhysics.CollisionAPI
    let receipt_seed = cloud.input_sha256.as_deref().unwrap_or(anchor_sha.as_str());
    let usda_path = out_dir.join("scene.usda");
    let usda_text = render_sim_usda(
        &opts.scene_name,
        &groups,
        world_origin,
        &crs_label,
        receipt_seed,
    );
    write_file_atomic(&usda_path, usda_text.as_bytes())?;
    let usda_sha = sha256_file(&usda_path)?;

    // 5. sim_manifest.json + receipt.json
    let manifest_path = out_dir.join("sim_manifest.json");
    let receipt_path = out_dir.join("receipt.json");
    let manifest = json!({
        "schema": "pcc.sim_manifest.v1",
        "scene_name": opts.scene_name,
        "world_origin": world_origin,
        "crs": crs_label,
        "registration": cloud.registration,
        "slice_bounds": { "z_min": opts.z_min, "z_max": opts.z_max, "resolution": opts.resolution, "floor_z": opts.floor_z },
        "anchor_voxel_size": opts.anchor_voxel_size,
        "exclude_classes": opts.exclude_classes,
        "artifacts": {
            "usda": { "path": "scene.usda", "sha256": usda_sha },
            "glb": { "path": "scene.glb", "sha256": glb_sha },
            "anchor_static_laz": { "path": "anchor_static.laz", "sha256": anchor_sha, "point_count": anchor_point_count },
            "nav2_maps": nav2_maps,
        },
        "mesh_groups": groups.iter().map(|g| json!({
            "name": g.name,
            "ifc_guid": g.ifc_guid,
            "vertex_count": g.positions.len(),
            "triangle_count": g.indices.len() / 3,
        })).collect::<Vec<_>>(),
    });
    write_file_atomic(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)?;

    let receipt = json!({
        "schema": "pcc.sim_receipt.v1",
        "source_cloud_name": cloud.name,
        "source_cloud_sha256": cloud.input_sha256,
        "world_origin": world_origin,
        "crs": crs_label,
        "registration": cloud.registration,
        "usda_sha256": usda_sha,
        "glb_sha256": glb_sha,
        "anchor_laz_sha256": anchor_sha,
        "manifest_sha256": sha256_file(&manifest_path)?,
        "nav2_map_count": nav2_maps.len(),
    });
    write_file_atomic(&receipt_path, &serde_json::to_vec_pretty(&receipt)?)?;

    Ok(SimExportSummary {
        out_dir: out_dir.to_path_buf(),
        usda_path,
        usda_sha256: usda_sha,
        glb_path,
        glb_sha256: glb_sha,
        anchor_laz_path: anchor_path,
        anchor_laz_sha256: anchor_sha,
        anchor_point_count,
        nav2_maps,
        manifest_path,
        receipt_path,
        world_origin,
        crs_label,
    })
}

fn build_sim_mesh_groups(
    cloud: &PointCloud,
    surface: Option<&BareEarthSurface>,
    mesh: Option<&ReferenceMesh>,
) -> Vec<SimMeshGroup> {
    let mut groups = Vec::new();
    if let Some(m) = mesh {
        let shift = m.origin_world - cloud.origin_world;
        let mut by_elem: std::collections::BTreeMap<u32, SimMeshGroup> =
            std::collections::BTreeMap::new();
        for (ti, &tri) in m.triangles.iter().enumerate() {
            let eidx = m.element_idx[ti];
            let entry = by_elem.entry(eidx).or_insert_with(|| {
                let meta = m.elements.get(eidx as usize);
                SimMeshGroup {
                    name: meta
                        .map(|e| e.name.clone())
                        .unwrap_or_else(|| format!("Element_{eidx}")),
                    ifc_guid: meta.and_then(|e| e.guid.clone()),
                    positions: Vec::new(),
                    indices: Vec::new(),
                }
            });
            let base = entry.positions.len() as u32;
            for vi in tri {
                let v = m.vertices[vi as usize];
                entry.positions.push([
                    (v[0] + shift.x) as f32,
                    (v[1] + shift.y) as f32,
                    (v[2] + shift.z) as f32,
                ]);
            }
            entry.indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        groups.extend(by_elem.into_values());
    }
    if let Some(s) = surface {
        if !s.nodes.is_empty() && !s.faces.is_empty() {
            let positions = s
                .nodes
                .iter()
                .map(|v| {
                    [
                        (v[0] - cloud.origin_world.x) as f32,
                        (v[1] - cloud.origin_world.y) as f32,
                        (v[2] - cloud.origin_world.z) as f32,
                    ]
                })
                .collect();
            let mut indices = Vec::with_capacity(s.faces.len() * 3);
            for f in &s.faces {
                indices.extend_from_slice(&[f[0] as u32, f[1] as u32, f[2] as u32]);
            }
            groups.push(SimMeshGroup {
                name: "BareEarthTIN".into(),
                ifc_guid: None,
                positions,
                indices,
            });
        }
    }
    if groups.is_empty() {
        let lo = cloud.bounds.min_local;
        let hi = cloud.bounds.max_local;
        let z = lo[2];
        groups.push(SimMeshGroup {
            name: "GroundBounds".into(),
            ifc_guid: None,
            positions: vec![
                [lo[0], lo[1], z],
                [hi[0], lo[1], z],
                [hi[0], hi[1], z],
                [lo[0], hi[1], z],
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
        });
    }
    groups
}

fn sanitize_usd_prim(raw: &str, fallback_idx: usize) -> String {
    let mut s: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() || s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        s = format!("Prim_{fallback_idx}_{s}");
    }
    s
}

fn render_sim_usda(
    scene_name: &str,
    groups: &[SimMeshGroup],
    origin: [f64; 3],
    crs: &str,
    receipt_sha: &str,
) -> String {
    let esc_crs = crs.replace('"', "\\\"");
    let esc_sha = receipt_sha.replace('"', "\\\"");
    let mut out = String::new();
    out.push_str("#usda 1.0\n(\n");
    out.push_str(&format!(
        "    doc = \"PointCloudCraft Sim Export: {}\"\n",
        scene_name.replace('"', "\\\"")
    ));
    out.push_str("    defaultPrim = \"World\"\n");
    out.push_str("    metersPerUnit = 1.0\n");
    out.push_str("    upAxis = \"Z\"\n");
    out.push_str("    customLayerData = {\n");
    out.push_str(&format!(
        "        double3 worldOrigin = ({:.6}, {:.6}, {:.6})\n",
        origin[0], origin[1], origin[2]
    ));
    out.push_str(&format!("        string crs = \"{esc_crs}\"\n"));
    out.push_str(&format!("        string receiptSha256 = \"{esc_sha}\"\n"));
    out.push_str("    }\n)\n\ndef Xform \"World\"\n{\n");

    for (i, g) in groups.iter().enumerate() {
        let prim = sanitize_usd_prim(&g.name, i);
        let tri_count = g.indices.len() / 3;
        let counts = std::iter::repeat_n("3", tri_count)
            .collect::<Vec<_>>()
            .join(", ");
        let idx_str = g
            .indices
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let pts_str = g
            .positions
            .iter()
            .map(|p| format!("({:.5}, {:.5}, {:.5})", p[0], p[1], p[2]))
            .collect::<Vec<_>>()
            .join(", ");
        let meta_header = if let Some(guid) = &g.ifc_guid {
            format!(
                "(\n        prepend apiSchemas = [\"PhysicsCollisionAPI\"]\n        customData = {{\n            string ifcGuid = \"{}\"\n        }}\n    )",
                guid.replace('"', "\\\"")
            )
        } else {
            "(\n        prepend apiSchemas = [\"PhysicsCollisionAPI\"]\n    )".to_string()
        };
        out.push_str(&format!("    def Mesh \"{prim}\" {meta_header}\n    {{\n"));
        out.push_str("        custom string pcc:physicsSchema = \"UsdPhysics.CollisionAPI\"\n");
        out.push_str("        bool physics:collisionEnabled = true\n");
        out.push_str(&format!("        int[] faceVertexCounts = [{counts}]\n"));
        out.push_str(&format!("        int[] faceVertexIndices = [{idx_str}]\n"));
        out.push_str(&format!("        point3f[] points = [{pts_str}]\n"));
        out.push_str("    }\n");
    }
    out.push_str("}\n");
    out
}

fn encode_sim_glb(groups: &[SimMeshGroup], origin: [f64; 3], crs: &str) -> Result<Vec<u8>> {
    let mut bin: Vec<u8> = Vec::new();
    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = vec![json!({
        "name": "World",
        "children": (1..=groups.len()).collect::<Vec<_>>(),
        "extras": { "worldOrigin": origin, "crs": crs },
    })];

    for (gi, g) in groups.iter().enumerate() {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let pos_off = bin.len();
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for p in &g.positions {
            for k in 0..3 {
                min_p[k] = min_p[k].min(p[k]);
                max_p[k] = max_p[k].max(p[k]);
                bin.extend_from_slice(&p[k].to_le_bytes());
            }
        }
        let pos_len = bin.len() - pos_off;
        let pos_bv = buffer_views.len();
        buffer_views.push(
            json!({ "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len, "target": 34962 }),
        );
        let pos_acc = accessors.len();
        accessors.push(json!({
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": g.positions.len(),
            "type": "VEC3",
            "min": min_p,
            "max": max_p,
        }));

        let idx_off = bin.len();
        for &idx in &g.indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        let idx_len = bin.len() - idx_off;
        let idx_bv = buffer_views.len();
        buffer_views.push(
            json!({ "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len, "target": 34963 }),
        );
        let idx_acc = accessors.len();
        accessors.push(json!({
            "bufferView": idx_bv,
            "componentType": 5125,
            "count": g.indices.len(),
            "type": "SCALAR",
        }));

        meshes.push(json!({
            "name": g.name,
            "primitives": [{ "attributes": { "POSITION": pos_acc }, "indices": idx_acc, "mode": 4 }],
        }));
        let mut extras = serde_json::Map::new();
        if let Some(guid) = &g.ifc_guid {
            extras.insert("ifc_guid".into(), json!(guid));
        }
        nodes.push(json!({ "name": g.name, "mesh": gi, "extras": extras }));
    }
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }

    let doc = json!({
        "asset": { "version": "2.0", "generator": "PointCloudCraft" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": nodes,
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut json_bytes = serde_json::to_vec(&doc)?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes()); // glTF
    glb.extend_from_slice(&2_u32.to_le_bytes()); // v2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes()); // JSON
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes()); // BIN
    glb.extend_from_slice(&bin);
    Ok(glb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::MeshElementMeta;
    use crate::mesh_io::parse_glb_bytes;
    use crate::{CloudBounds, CloudPointGpu, CrsInfo};
    use glam::DVec3;
    use std::sync::Arc;

    #[test]
    fn sim_export_pack_writes_valid_usda_glb_nav2_anchor_and_manifest() {
        let origin = DVec3::new(500_000.0, 5_200_000.0, 650.0);
        let pts = vec![
            CloudPointGpu::new([0.0, 0.0, 0.0], 0.5, [255; 4], 2),
            CloudPointGpu::new([1.0, 0.0, 0.0], 0.5, [255; 4], 2),
            CloudPointGpu::new([0.5, 0.5, 1.0], 0.5, [255; 4], 1),
            CloudPointGpu::new([0.5, 0.5, 1.2], 0.5, [255; 4], 7), // noise excluded
            CloudPointGpu::new([0.8, 0.8, 1.2], 0.5, [255; 4], 18), // high noise excluded
        ];
        let cloud = PointCloud {
            id: 1,
            source_path: None,
            input_sha256: Some("deadbeef".into()),
            name: "warehouse".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [500_000.0, 5_200_000.0, 650.0],
                max_world: [500_001.0, 5_200_000.8, 651.2],
                min_local: [0.0, 0.0, 0.0],
                max_local: [1.0, 0.8, 1.2],
            },
            crs: CrsInfo {
                label: "EPSG:26911".into(),
                ..Default::default()
            },
            has_rgb: false,
            has_classifications: true,
            points: Arc::from(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };
        let ref_mesh = ReferenceMesh {
            name: "slab".into(),
            source_format: "ifc".into(),
            origin_world: origin,
            vertices: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            element_idx: vec![0],
            elements: vec![MeshElementMeta {
                guid: Some("3AbCdEfGhIjKlMnOpQrStU".into()),
                name: "Slab-01".into(),
                ifc_type: Some("IfcSlab".into()),
            }],
            warnings: Vec::new(),
        };
        let dir = std::env::temp_dir().join(format!("pcc_sim_pack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let summary = export_sim_robotics_pack(
            &dir,
            &cloud,
            None,
            Some(&ref_mesh),
            &SimExportOptions {
                resolution: 0.25,
                anchor_voxel_size: 0.1,
                ..Default::default()
            },
        )
        .expect("export sim pack");

        let usda = std::fs::read_to_string(&summary.usda_path).unwrap();
        assert!(usda.contains("metersPerUnit = 1.0"));
        assert!(usda.contains("upAxis = \"Z\""));
        assert!(usda.contains("UsdPhysics.CollisionAPI"));
        assert!(usda.contains("3AbCdEfGhIjKlMnOpQrStU"));
        let prim_header_end = usda
            .find("    {\n        custom string pcc:physicsSchema")
            .unwrap();
        let guid_pos = usda.find("customData = {").unwrap();
        assert!(
            guid_pos < prim_header_end,
            "OpenUSD customData must appear in the prim (...) metadata header, not the body"
        );
        assert!(usda.contains("worldOrigin"));
        assert!(usda.contains("receiptSha256"));

        let glb_bytes = std::fs::read(&summary.glb_path).unwrap();
        let loaded = parse_glb_bytes(&glb_bytes, "roundtrip").unwrap();
        assert_eq!(loaded.triangles.len(), 1);
        assert_eq!(
            loaded.elements[0].guid.as_deref(),
            Some("3AbCdEfGhIjKlMnOpQrStU")
        );

        let anchor = PointCloud::from_las_path(&summary.anchor_laz_path).unwrap();
        assert_eq!(anchor.points.len(), 3);
        assert!(anchor
            .points
            .iter()
            .all(|p| p.classification() != 7 && p.classification() != 18));
        assert!((anchor.bounds.min_world[0] - origin.x).abs() < 0.01);
        assert!((anchor.bounds.min_world[1] - origin.y).abs() < 0.01);
        assert!((anchor.bounds.min_world[2] - origin.z).abs() < 0.01);
        assert!((anchor.bounds.max_world[0] - (origin.x + 1.0)).abs() < 0.01);
        assert!(summary.manifest_path.is_file());
        assert!(summary.receipt_path.is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
