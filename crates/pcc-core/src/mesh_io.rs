//! Pure-Rust reference mesh ingestion for `.obj`, `.glb`/`.gltf` 2.0, and explicit-mesh `.ifc`.
//!
//! Zero C/C++ native dependencies. Implicit CSG/swept IFC solids are skipped cleanly with a
//! structured `unsupported_implicit_ifc_solids_skipped` warning (implemented in `mesh_io_ifc.rs`).

use crate::mesh::{MeshElementMeta, ReferenceMesh};
use crate::mesh_io_ifc::load_explicit_ifc_mesh;
use crate::{PccError, Result};
use glam::{DMat4, DQuat, DVec3};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// Load a 3D reference mesh from `.obj`, `.glb`, `.gltf`, or explicit-mesh `.ifc`.
pub fn load_reference_mesh(path: impl AsRef<Path>) -> Result<ReferenceMesh> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mesh = match ext.as_str() {
        "obj" => load_obj_mesh(p)?,
        "glb" => load_glb_mesh(p)?,
        "gltf" => load_gltf_mesh(p)?,
        "ifc" => load_explicit_ifc_mesh(p)?,
        other => {
            return Err(PccError::InvalidData(format!(
                "Unsupported reference mesh extension '.{}' (expected .obj, .glb, .gltf, or .ifc)",
                other
            )));
        }
    };
    mesh.validate()?;
    Ok(mesh)
}

/// Shift large world coordinates to centroid origin in `f64` so local vertices stay precise.
pub(crate) fn recenter_mesh_origin(mesh: &mut ReferenceMesh) {
    if mesh.vertices.is_empty() {
        return;
    }
    let mut lo = DVec3::from_array(mesh.vertices[0]);
    let mut hi = lo;
    for v in &mesh.vertices[1..] {
        let p = DVec3::from_array(*v);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let center = (lo + hi) * 0.5;
    if center.length() < 1_000.0 {
        return;
    }
    mesh.origin_world += center;
    for v in &mut mesh.vertices {
        v[0] -= center.x;
        v[1] -= center.y;
        v[2] -= center.z;
    }
}

/// Parse a Wavefront `.obj` file, mapping `o`/`g` groups into [`MeshElementMeta`].
pub fn load_obj_mesh(path: &Path) -> Result<ReferenceMesh> {
    let raw = std::fs::read_to_string(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh")
        .to_string();
    let mut mesh = parse_obj_str(&raw, &stem)?;
    recenter_mesh_origin(&mut mesh);
    Ok(mesh)
}

pub fn parse_obj_str(raw: &str, name: &str) -> Result<ReferenceMesh> {
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut element_idx: Vec<u32> = Vec::new();
    let mut elements: Vec<MeshElementMeta> = Vec::new();
    let mut elem_map: HashMap<String, u32> = HashMap::new();
    let mut current_elem: Option<u32> = None;

    let get_or_add =
        |label: &str, elems: &mut Vec<MeshElementMeta>, map: &mut HashMap<String, u32>| -> u32 {
            if let Some(&idx) = map.get(label) {
                return idx;
            }
            let idx = elems.len() as u32;
            elems.push(MeshElementMeta {
                guid: None,
                name: label.to_string(),
                ifc_type: None,
            });
            map.insert(label.to_string(), idx);
            idx
        };

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        match tag {
            "v" => {
                let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next())
                else {
                    continue;
                };
                let x: f64 = xs
                    .parse()
                    .map_err(|_| PccError::InvalidData(format!("Invalid OBJ vertex x: {}", xs)))?;
                let y: f64 = ys
                    .parse()
                    .map_err(|_| PccError::InvalidData(format!("Invalid OBJ vertex y: {}", ys)))?;
                let z: f64 = zs
                    .parse()
                    .map_err(|_| PccError::InvalidData(format!("Invalid OBJ vertex z: {}", zs)))?;
                vertices.push([x, y, z]);
            }
            "o" | "g" => {
                let label = trimmed[tag.len()..].trim();
                let clean = if label.is_empty() { "default" } else { label };
                current_elem = Some(get_or_add(clean, &mut elements, &mut elem_map));
            }
            "f" => {
                let mut face_idx: Vec<u32> = Vec::new();
                for tok in parts {
                    let vtok = tok.split('/').next().unwrap_or("");
                    if vtok.is_empty() {
                        continue;
                    }
                    let raw_i: i64 = vtok.parse().map_err(|_| {
                        PccError::InvalidData(format!("Invalid OBJ face index: {}", tok))
                    })?;
                    let resolved = if raw_i > 0 {
                        (raw_i - 1) as usize
                    } else if raw_i < 0 {
                        let back = (-raw_i) as usize;
                        vertices.len().checked_sub(back).ok_or_else(|| {
                            PccError::InvalidData(format!(
                                "OBJ negative face index out of range: {}",
                                raw_i
                            ))
                        })?
                    } else {
                        return Err(PccError::InvalidData("OBJ face index cannot be 0".into()));
                    };
                    if resolved >= vertices.len() {
                        return Err(PccError::InvalidData(format!(
                            "OBJ face index {} out of range ({})",
                            raw_i,
                            vertices.len()
                        )));
                    }
                    face_idx.push(resolved as u32);
                }
                if face_idx.len() < 3 {
                    continue;
                }
                let eidx = match current_elem {
                    Some(i) => i,
                    None => {
                        let i = get_or_add("default", &mut elements, &mut elem_map);
                        current_elem = Some(i);
                        i
                    }
                };
                for k in 1..face_idx.len() - 1 {
                    triangles.push([face_idx[0], face_idx[k], face_idx[k + 1]]);
                    element_idx.push(eidx);
                }
            }
            _ => {}
        }
    }

    if elements.is_empty() {
        elements.push(MeshElementMeta {
            guid: None,
            name: name.to_string(),
            ifc_type: None,
        });
    }

    Ok(ReferenceMesh {
        name: name.to_string(),
        source_format: "obj".into(),
        origin_world: DVec3::ZERO,
        vertices,
        triangles,
        element_idx,
        elements,
        warnings: Vec::new(),
    })
}

/// Parse a binary glTF 2.0 (`.glb`) file, preserving node transforms and `extras.ifc_guid`.
pub fn load_glb_mesh(path: &Path) -> Result<ReferenceMesh> {
    let bytes = std::fs::read(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh")
        .to_string();
    let mut mesh = parse_glb_bytes(&bytes, &stem)?;
    recenter_mesh_origin(&mut mesh);
    Ok(mesh)
}

pub fn parse_glb_bytes(bytes: &[u8], name: &str) -> Result<ReferenceMesh> {
    if bytes.len() < 20 {
        return Err(PccError::InvalidData("GLB file too short".into()));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if magic != 0x4654_6C67 || version != 2 {
        return Err(PccError::InvalidData(
            "Invalid GLB header (expected glTF 2.0 binary magic)".into(),
        ));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let end = total_len.min(bytes.len());
    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while offset + 8 <= end {
        let clen = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let ctype = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        offset += 8;
        if offset + clen > end {
            return Err(PccError::InvalidData("Truncated GLB chunk".into()));
        }
        let slice = &bytes[offset..offset + clen];
        match ctype {
            0x4E4F_534A => json_chunk = Some(slice), // JSON
            0x004E_4942 => bin_chunk = Some(slice),  // BIN
            _ => {}
        }
        offset += clen;
    }

    let jbytes =
        json_chunk.ok_or_else(|| PccError::InvalidData("GLB missing JSON chunk".into()))?;
    let doc: Value = serde_json::from_slice(jbytes)
        .map_err(|e| PccError::InvalidData(format!("Invalid GLB JSON chunk: {}", e)))?;
    let buffers: Vec<Vec<u8>> = match bin_chunk {
        Some(b) => vec![b.to_vec()],
        None => Vec::new(),
    };
    parse_gltf_doc(&doc, &buffers, name, "glb")
}

/// Parse a JSON glTF 2.0 (`.gltf`) file referencing external or data-URI buffers.
pub fn load_gltf_mesh(path: &Path) -> Result<ReferenceMesh> {
    let raw = std::fs::read_to_string(path)?;
    let doc: Value = serde_json::from_str(&raw)
        .map_err(|e| PccError::InvalidData(format!("Invalid glTF JSON: {}", e)))?;
    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut buffers = Vec::new();
    if let Some(arr) = doc.get("buffers").and_then(|v| v.as_array()) {
        for b in arr {
            let uri = b.get("uri").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(b64) = uri.strip_prefix("data:application/octet-stream;base64,") {
                buffers.push(decode_base64(b64)?);
            } else if let Some(b64) = uri.strip_prefix("data:application/gltf-buffer;base64,") {
                buffers.push(decode_base64(b64)?);
            } else if !uri.is_empty() {
                if uri.contains("..") {
                    return Err(PccError::InvalidData(
                        "glTF buffer URI must not traverse parent directories".into(),
                    ));
                }
                buffers.push(std::fs::read(base_dir.join(uri))?);
            } else {
                buffers.push(Vec::new());
            }
        }
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("mesh")
        .to_string();
    let mut mesh = parse_gltf_doc(&doc, &buffers, &stem, "gltf")?;
    recenter_mesh_origin(&mut mesh);
    Ok(mesh)
}

fn parse_gltf_doc(
    doc: &Value,
    buffers: &[Vec<u8>],
    name: &str,
    fmt: &str,
) -> Result<ReferenceMesh> {
    let nodes = doc
        .get("nodes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let meshes = doc
        .get("meshes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut out = ReferenceMesh {
        name: name.to_string(),
        source_format: fmt.into(),
        origin_world: DVec3::ZERO,
        vertices: Vec::new(),
        triangles: Vec::new(),
        element_idx: Vec::new(),
        elements: Vec::new(),
        warnings: Vec::new(),
    };

    let roots: Vec<usize> = doc
        .get("scenes")
        .and_then(|v| v.as_array())
        .and_then(|sc| {
            let active = doc.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            sc.get(active).or_else(|| sc.first())
        })
        .and_then(|s| s.get("nodes"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|n| n as usize))
                .collect()
        })
        .unwrap_or_else(|| (0..nodes.len()).collect());

    for root_idx in roots {
        visit_gltf_node(
            doc,
            buffers,
            &nodes,
            &meshes,
            root_idx,
            DMat4::IDENTITY,
            &mut out,
            0,
        )?;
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

#[allow(clippy::too_many_arguments)]
fn visit_gltf_node(
    doc: &Value,
    buffers: &[Vec<u8>],
    nodes: &[Value],
    meshes: &[Value],
    node_idx: usize,
    parent_xform: DMat4,
    out: &mut ReferenceMesh,
    depth: usize,
) -> Result<()> {
    if depth > 128 || node_idx >= nodes.len() {
        return Ok(());
    }
    let node = &nodes[node_idx];
    let world_xform = parent_xform * gltf_node_matrix(node);

    if let Some(mesh_idx) = node
        .get("mesh")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
    {
        if let Some(mesh_val) = meshes.get(mesh_idx) {
            let node_name = node
                .get("name")
                .and_then(|v| v.as_str())
                .or_else(|| mesh_val.get("name").and_then(|v| v.as_str()))
                .unwrap_or("element")
                .to_string();
            let guid = extract_gltf_guid(node).or_else(|| extract_gltf_guid(mesh_val));
            let ifc_type = node
                .get("extras")
                .and_then(|e| e.get("ifc_type"))
                .and_then(|v| v.as_str())
                .map(String::from);
            let eidx = out.elements.len() as u32;
            out.elements.push(MeshElementMeta {
                guid,
                name: node_name,
                ifc_type,
            });

            if let Some(prims) = mesh_val.get("primitives").and_then(|v| v.as_array()) {
                for prim in prims {
                    let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
                    if mode != 4 {
                        continue; // TRIANGLES only
                    }
                    let Some(pos_acc) = prim
                        .get("attributes")
                        .and_then(|a| a.get("POSITION"))
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize)
                    else {
                        continue;
                    };
                    let positions = read_accessor_vec3_f32(doc, buffers, pos_acc)?;
                    let base_v = out.vertices.len() as u32;
                    for p in positions {
                        let wp = world_xform.transform_point3(DVec3::new(
                            p[0] as f64,
                            p[1] as f64,
                            p[2] as f64,
                        ));
                        out.vertices.push(wp.to_array());
                    }
                    if let Some(idx_acc) = prim
                        .get("indices")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as usize)
                    {
                        let indices = read_accessor_indices(doc, buffers, idx_acc)?;
                        for tri in indices.as_chunks::<3>().0 {
                            out.triangles
                                .push([base_v + tri[0], base_v + tri[1], base_v + tri[2]]);
                            out.element_idx.push(eidx);
                        }
                    } else {
                        let nverts = (out.vertices.len() as u32).saturating_sub(base_v);
                        for k in (0..nverts / 3).map(|i| i * 3) {
                            out.triangles
                                .push([base_v + k, base_v + k + 1, base_v + k + 2]);
                            out.element_idx.push(eidx);
                        }
                    }
                }
            }
        }
    }

    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        for ch in children {
            if let Some(ci) = ch.as_u64().map(|n| n as usize) {
                visit_gltf_node(doc, buffers, nodes, meshes, ci, world_xform, out, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn extract_gltf_guid(val: &Value) -> Option<String> {
    let extras = val.get("extras")?;
    extras
        .get("ifc_guid")
        .or_else(|| extras.get("guid"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn gltf_node_matrix(node: &Value) -> DMat4 {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            let mut m = [0.0_f64; 16];
            for (i, v) in arr.iter().enumerate() {
                m[i] = v.as_f64().unwrap_or(0.0);
            }
            return DMat4::from_cols_array(&m);
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            )
        })
        .unwrap_or(DVec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            DQuat::from_xyzw(
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
                a[3].as_f64().unwrap_or(1.0),
            )
            .normalize()
        })
        .unwrap_or(DQuat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            DVec3::new(
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            )
        })
        .unwrap_or(DVec3::ONE);
    DMat4::from_scale_rotation_translation(s, r, t)
}

fn accessor_slice<'a>(
    doc: &Value,
    buffers: &'a [Vec<u8>],
    acc_idx: usize,
) -> Result<(&'a [u8], usize, u64, usize)> {
    let acc = doc
        .get("accessors")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| PccError::InvalidData(format!("Missing glTF accessor {}", acc_idx)))?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| PccError::InvalidData("glTF accessor missing bufferView".into()))?
        as usize;
    let bv = doc
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| PccError::InvalidData(format!("Missing glTF bufferView {}", bv_idx)))?;
    let buf_idx = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let buf = buffers
        .get(buf_idx)
        .ok_or_else(|| PccError::InvalidData(format!("Missing glTF buffer {}", buf_idx)))?;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let bv_len = bv
        .get("byteLength")
        .and_then(|v| v.as_u64())
        .unwrap_or(buf.len().saturating_sub(bv_off) as u64) as usize;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let start = bv_off + acc_off;
    let end = (bv_off + bv_len).min(buf.len());
    if start > end {
        return Err(PccError::InvalidData("glTF accessor out of bounds".into()));
    }
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let comp_type = acc
        .get("componentType")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    Ok((&buf[start..end], count, comp_type, stride))
}

fn read_accessor_vec3_f32(
    doc: &Value,
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<[f32; 3]>> {
    let (data, count, comp_type, stride_raw) = accessor_slice(doc, buffers, acc_idx)?;
    if comp_type != 5126 {
        return Err(PccError::InvalidData(
            "glTF POSITION accessor must use FLOAT (5126)".into(),
        ));
    }
    let stride = if stride_raw >= 12 { stride_raw } else { 12 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * stride;
        if o + 12 > data.len() {
            return Err(PccError::InvalidData(
                "glTF POSITION buffer truncated".into(),
            ));
        }
        out.push([
            f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]),
            f32::from_le_bytes([data[o + 4], data[o + 5], data[o + 6], data[o + 7]]),
            f32::from_le_bytes([data[o + 8], data[o + 9], data[o + 10], data[o + 11]]),
        ]);
    }
    Ok(out)
}

fn read_accessor_indices(doc: &Value, buffers: &[Vec<u8>], acc_idx: usize) -> Result<Vec<u32>> {
    let (data, count, comp_type, _stride) = accessor_slice(doc, buffers, acc_idx)?;
    let mut out = Vec::with_capacity(count);
    match comp_type {
        5121 => {
            if data.len() < count {
                return Err(PccError::InvalidData(
                    "glTF u8 index buffer truncated".into(),
                ));
            }
            out.extend(data[..count].iter().map(|&b| b as u32));
        }
        5123 => {
            if data.len() < count * 2 {
                return Err(PccError::InvalidData(
                    "glTF u16 index buffer truncated".into(),
                ));
            }
            for i in 0..count {
                let o = i * 2;
                out.push(u16::from_le_bytes([data[o], data[o + 1]]) as u32);
            }
        }
        5125 => {
            if data.len() < count * 4 {
                return Err(PccError::InvalidData(
                    "glTF u32 index buffer truncated".into(),
                ));
            }
            for i in 0..count {
                let o = i * 4;
                out.push(u32::from_le_bytes([
                    data[o],
                    data[o + 1],
                    data[o + 2],
                    data[o + 3],
                ]));
            }
        }
        other => {
            return Err(PccError::InvalidData(format!(
                "Unsupported glTF index componentType {}",
                other
            )));
        }
    }
    Ok(out)
}

fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let lut = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut i = 0usize;
    while i + 3 < clean.len() {
        let a = lut(clean[i]).ok_or_else(|| PccError::InvalidData("Invalid base64".into()))?;
        let b = lut(clean[i + 1]).ok_or_else(|| PccError::InvalidData("Invalid base64".into()))?;
        out.push((a << 2) | (b >> 4));
        if clean[i + 2] != b'=' {
            let c =
                lut(clean[i + 2]).ok_or_else(|| PccError::InvalidData("Invalid base64".into()))?;
            out.push(((b & 0x0f) << 4) | (c >> 2));
            if clean[i + 3] != b'=' {
                let d = lut(clean[i + 3])
                    .ok_or_else(|| PccError::InvalidData("Invalid base64".into()))?;
                out.push(((c & 0x03) << 6) | d);
            }
        }
        i += 4;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_minimal_glb(guid: &str) -> Vec<u8> {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0];
        let indices: [u16; 3] = [0, 1, 2];
        let mut bin = Vec::new();
        for f in positions {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        for idx in indices {
            bin.extend_from_slice(&idx.to_le_bytes());
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{
                "name": "Slab-101",
                "mesh": 0,
                "translation": [10.0, 20.0, 3.0],
                "extras": { "ifc_guid": guid, "ifc_type": "IfcSlab" }
            }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0 },
                    "indices": 1
                }]
            }],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
            ],
            "buffers": [{ "byteLength": bin.len() }]
        });
        let mut json_bytes = serde_json::to_vec(&doc).expect("json");
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        out.extend_from_slice(&2_u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        out.extend_from_slice(&json_bytes);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn obj_group_attribution() {
        let src = "\
o SlabA
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
f 1 2 3 4
g WallB
v 2 0 0
v 3 0 0
v 2 1 0
f 5//1 6//1 7//1
";
        let m = parse_obj_str(src, "sample").expect("obj");
        assert_eq!(m.triangles.len(), 3);
        assert_eq!(m.elements.len(), 2);
        assert_eq!(m.elements[0].name, "SlabA");
        assert_eq!(m.elements[1].name, "WallB");
        assert_eq!(m.element_idx, vec![0, 0, 1]);
    }

    #[test]
    fn glb_preserves_transform_and_ifc_guid() {
        let bytes = build_minimal_glb("2O2Fr$t4X7Zf8NOew3FNr2");
        let m = parse_glb_bytes(&bytes, "model").expect("glb");
        assert_eq!(m.triangles.len(), 1);
        assert_eq!(m.elements[0].name, "Slab-101");
        assert_eq!(
            m.elements[0].guid.as_deref(),
            Some("2O2Fr$t4X7Zf8NOew3FNr2")
        );
        assert_eq!(m.elements[0].ifc_type.as_deref(), Some("IfcSlab"));
        assert!((m.vertices[0][0] - 10.0).abs() < 1e-6);
        assert!((m.vertices[1][0] - 12.0).abs() < 1e-6);
        assert!((m.vertices[0][2] - 3.0).abs() < 1e-6);
    }
}
