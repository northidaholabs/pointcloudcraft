//! Pure-Rust buildingSMART **BCF 2.1 / 3.0 (`.bcfzip`)** archive exporter.
//!
//! Uses `flate2` (deflate ZIP entries + CRC32 + central directory) and a compact pure-Rust PNG
//! encoder for headless snapshots — zero C/C++ native dependencies.

use crate::mesh_diff::MeshDiffResult;
use crate::{sha256_file, write_file_atomic, QaQueue, QaStatus, Result};
use flate2::write::{DeflateEncoder, ZlibEncoder};
use flate2::Compression;
use glam::DVec3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Supported BCF archive specification version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BcfVersion {
    #[serde(rename = "2.1")]
    #[default]
    V2_1,
    #[serde(rename = "3.0")]
    V3_0,
}

impl BcfVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::V2_1 => "2.1",
            Self::V3_0 => "3.0",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        if raw.trim().starts_with('3') {
            Self::V3_0
        } else {
            Self::V2_1
        }
    }
}

/// World-coordinate perspective camera pose for `viewpoint.bcfv`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BcfCameraPose {
    pub position_world: [f64; 3],
    pub direction: [f64; 3],
    pub up: [f64; 3],
    pub fov_deg: f64,
}

/// Single BCF issue/topic written as `<guid>/{markup.bcf, viewpoint.bcfv, snapshot.png}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BcfTopicInput {
    pub guid: String,
    pub title: String,
    pub description: String,
    pub status: String,
    pub author: String,
    pub element_guids: Vec<String>,
    pub deviation_m: Option<f64>,
    pub camera: BcfCameraPose,
    pub snapshot_png: Option<Vec<u8>>,
}

/// Summary returned after writing a `.bcfzip` archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BcfExportSummary {
    pub path: PathBuf,
    pub sha256: String,
    pub version: String,
    pub topic_count: usize,
}

/// Build deterministic BCF topics from the worst out-of-tolerance elements of a [`MeshDiffResult`].
pub fn bcf_topics_from_mesh_diff(
    diff: &MeshDiffResult,
    receipt_sha256: Option<&str>,
    author: &str,
    max_topics: usize,
) -> Vec<BcfTopicInput> {
    let mut topics = Vec::new();
    for (idx, es) in diff
        .summary
        .element_stats
        .iter()
        .filter(|e| e.out_of_tolerance_count > 0)
        .take(max_topics)
        .enumerate()
    {
        let guid_seed = format!(
            "mdiff:{}:{}:{}:{:.4}",
            idx,
            es.guid.as_deref().unwrap_or(&es.name),
            es.name,
            es.worst_signed_m
        );
        let wp = es.worst_point_world;
        let receipt_line = receipt_sha256
            .map(|h| format!("\nReceipt SHA-256: {}", h))
            .unwrap_or_default();
        let desc = format!(
            "Element: {} ({})\nIFC GUID: {}\nWorst deviation: {:+.4} m | P95: {:.4} m | RMSE: {:.4} m\nOut of tolerance: {} / {} pts ({:.1}%){}",
            es.name,
            es.ifc_type.as_deref().unwrap_or("Unspecified"),
            es.guid.as_deref().unwrap_or("none"),
            es.worst_signed_m,
            es.p95_abs,
            es.rmse,
            es.out_of_tolerance_count,
            es.point_count,
            es.out_of_tolerance_pct,
            receipt_line
        );
        topics.push(BcfTopicInput {
            guid: deterministic_uuid(&guid_seed),
            title: format!("{} ({:+.3} m)", es.name, es.worst_signed_m),
            description: desc,
            status: "Open".into(),
            author: author.to_string(),
            element_guids: es.guid.iter().cloned().collect(),
            deviation_m: Some(es.worst_signed_m),
            camera: BcfCameraPose {
                position_world: [wp[0] + 6.0, wp[1] - 6.0, wp[2] + 4.0],
                direction: DVec3::new(-6.0, 6.0, -4.0).normalize().to_array(),
                up: [0.0, 0.0, 1.0],
                fov_deg: 55.0,
            },
            snapshot_png: None,
        });
    }
    topics
}

/// Build deterministic BCF topics from a PointCloudCraft [`QaQueue`].
pub fn bcf_topics_from_qa_queue(
    qa: &QaQueue,
    origin_world: DVec3,
    receipt_sha256: Option<&str>,
    author: &str,
) -> Vec<BcfTopicInput> {
    qa.flags
        .iter()
        .map(|f| {
            let wp = [
                origin_world.x + f.pos_local[0] as f64,
                origin_world.y + f.pos_local[1] as f64,
                origin_world.z + f.pos_local[2] as f64,
            ];
            let status = match f.status {
                QaStatus::Pending => "Open",
                QaStatus::Accepted => "Resolved",
                QaStatus::Rejected => "Closed",
            };
            let receipt_line = receipt_sha256
                .map(|h| format!("\nReceipt SHA-256: {}", h))
                .unwrap_or_default();
            BcfTopicInput {
                guid: deterministic_uuid(&format!("qa:{}:{}:{}", f.id, f.layer, f.reason)),
                title: format!("[{}] {}", f.id, f.layer),
                description: format!("{}{}", f.reason, receipt_line),
                status: status.into(),
                author: author.to_string(),
                element_guids: Vec::new(),
                deviation_m: None,
                camera: BcfCameraPose {
                    position_world: [wp[0] + 5.0, wp[1] - 5.0, wp[2] + 3.5],
                    direction: DVec3::new(-5.0, 5.0, -3.5).normalize().to_array(),
                    up: [0.0, 0.0, 1.0],
                    fov_deg: 55.0,
                },
                snapshot_png: None,
            }
        })
        .collect()
}

/// Write a valid `.bcfzip` archive atomically and return its SHA-256 summary.
pub fn export_bcfzip(
    out_path: &Path,
    topics: &[BcfTopicInput],
    version: BcfVersion,
) -> Result<BcfExportSummary> {
    let mut entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(topics.len() * 3 + 1);
    let version_xml = match version {
        BcfVersion::V3_0 => format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Version VersionId=\"{}\"/>\n",
            version.as_str()
        ),
        BcfVersion::V2_1 => format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Version VersionId=\"{}\">\n  <DetailedVersion>{}</DetailedVersion>\n</Version>\n",
            version.as_str(),
            version.as_str()
        ),
    };
    entries.push(("bcf.version".into(), version_xml.into_bytes()));

    for topic in topics {
        let uuid = if topic.guid.trim().is_empty() {
            deterministic_uuid(&topic.title)
        } else {
            topic.guid.trim().to_string()
        };
        let markup = render_markup_xml(topic, &uuid, version);
        let viewpoint = render_viewpoint_xml(topic, &uuid, version);
        let snap = match &topic.snapshot_png {
            Some(bytes) if bytes.starts_with(b"\x89PNG\r\n\x1a\n") => bytes.clone(),
            _ => render_placeholder_snapshot_png(topic.deviation_m),
        };
        entries.push((format!("{}/markup.bcf", uuid), markup.into_bytes()));
        entries.push((format!("{}/viewpoint.bcfv", uuid), viewpoint.into_bytes()));
        entries.push((format!("{}/snapshot.png", uuid), snap));
    }

    let zip_bytes = build_zip_archive(&entries)?;
    write_file_atomic(out_path, &zip_bytes)?;
    let sha256 = sha256_file(out_path)?;
    Ok(BcfExportSummary {
        path: out_path.to_path_buf(),
        sha256,
        version: version.as_str().to_string(),
        topic_count: topics.len(),
    })
}

fn render_markup_xml(topic: &BcfTopicInput, uuid: &str, version: BcfVersion) -> String {
    let vp_guid = deterministic_uuid(&format!("vp:{}", uuid));
    let topic_tag = format!(
        "  <Topic Guid=\"{}\" TopicType=\"Issue\" TopicStatus=\"{}\">\n",
        xml_escape(uuid),
        xml_escape(&topic.status)
    );
    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Markup>\n");
    xml.push_str(&topic_tag);
    xml.push_str(&format!(
        "    <Title>{}</Title>\n",
        xml_escape(&topic.title)
    ));
    xml.push_str("    <Priority>Normal</Priority>\n");
    xml.push_str("    <CreationDate>1970-01-01T00:00:00Z</CreationDate>\n");
    xml.push_str(&format!(
        "    <CreationAuthor>{}</CreationAuthor>\n",
        xml_escape(&topic.author)
    ));
    xml.push_str(&format!(
        "    <Description>{}</Description>\n",
        xml_escape(&topic.description)
    ));
    match version {
        BcfVersion::V3_0 => {
            xml.push_str("    <Viewpoints>\n");
            xml.push_str(&format!(
                "      <ViewPoint Guid=\"{}\">\n        <Viewpoint>viewpoint.bcfv</Viewpoint>\n        <Snapshot>snapshot.png</Snapshot>\n      </ViewPoint>\n",
                xml_escape(&vp_guid)
            ));
            xml.push_str("    </Viewpoints>\n");
            xml.push_str("  </Topic>\n");
        }
        BcfVersion::V2_1 => {
            xml.push_str("  </Topic>\n");
            xml.push_str(&format!(
                "  <Viewpoints Guid=\"{}\">\n    <Viewpoint>viewpoint.bcfv</Viewpoint>\n    <Snapshot>snapshot.png</Snapshot>\n  </Viewpoints>\n",
                xml_escape(&vp_guid)
            ));
        }
    }
    xml.push_str("</Markup>\n");
    xml
}

fn render_viewpoint_xml(topic: &BcfTopicInput, uuid: &str, version: BcfVersion) -> String {
    let cam = topic.camera;
    let vp_guid = deterministic_uuid(&format!("vp:{}", uuid));
    let mut xml = String::new();
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str(&format!(
        "<VisualizationInfo Guid=\"{}\">\n",
        xml_escape(&vp_guid)
    ));
    if !topic.element_guids.is_empty() {
        xml.push_str("  <Components>\n    <Selection>\n");
        for g in &topic.element_guids {
            xml.push_str(&format!(
                "      <Component IfcGuid=\"{}\"/>\n",
                xml_escape(g)
            ));
        }
        xml.push_str("    </Selection>\n");
        xml.push_str("    <Visibility DefaultVisibility=\"true\"/>\n");
        xml.push_str("  </Components>\n");
    }
    xml.push_str("  <PerspectiveCamera>\n");
    xml.push_str(&format!(
        "    <CameraViewPoint><X>{:.6}</X><Y>{:.6}</Y><Z>{:.6}</Z></CameraViewPoint>\n",
        cam.position_world[0], cam.position_world[1], cam.position_world[2]
    ));
    xml.push_str(&format!(
        "    <CameraDirection><X>{:.6}</X><Y>{:.6}</Y><Z>{:.6}</Z></CameraDirection>\n",
        cam.direction[0], cam.direction[1], cam.direction[2]
    ));
    xml.push_str(&format!(
        "    <CameraUpVector><X>{:.6}</X><Y>{:.6}</Y><Z>{:.6}</Z></CameraUpVector>\n",
        cam.up[0], cam.up[1], cam.up[2]
    ));
    xml.push_str(&format!(
        "    <FieldOfView>{:.2}</FieldOfView>\n",
        cam.fov_deg
    ));
    if version == BcfVersion::V3_0 {
        xml.push_str("    <AspectRatio>1.333333</AspectRatio>\n");
    }
    xml.push_str("  </PerspectiveCamera>\n</VisualizationInfo>\n");
    xml
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c if c.is_control() && c != '\n' && c != '\t' => {}
            c => out.push(c),
        }
    }
    out
}

/// Deterministic RFC-4122-formatted UUID derived from SHA-256 of `seed`.
pub fn deterministic_uuid(seed: &str) -> String {
    let h = Sha256::digest(seed.as_bytes());
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-5{:x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        h[0], h[1], h[2], h[3],
        h[4], h[5],
        h[6] & 0x0f, h[7],
        (h[8] & 0x3f) | 0x80, h[9],
        h[10], h[11], h[12], h[13], h[14], h[15]
    )
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Minimal pure-Rust ZIP writer using DEFLATE (`flate2`).
fn build_zip_archive(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let offset = out.len() as u32;
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data)?;
        let compressed = enc.finish()?;
        let uncomp_len = data.len() as u32;
        let comp_len = compressed.len() as u32;

        // Local file header
        out.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
        out.extend_from_slice(&0u16.to_le_bytes()); // mod time
        out.extend_from_slice(&0x21u16.to_le_bytes()); // mod date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp_len.to_le_bytes());
        out.extend_from_slice(&uncomp_len.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&compressed);

        // Central directory header
        central.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&8u16.to_le_bytes()); // DEFLATE
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0x21u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&comp_len.to_le_bytes());
        central.extend_from_slice(&uncomp_len.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);

    // End of central directory record
    out.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

/// Generate a crisp 64x48 headless PNG snapshot tinted by deviation sign.
fn render_placeholder_snapshot_png(deviation_m: Option<f64>) -> Vec<u8> {
    let (w, h) = (64u32, 48u32);
    let accent: [u8; 3] = match deviation_m {
        Some(d) if d > 0.0 => [235, 68, 72],
        Some(_) => [48, 130, 235],
        None => [70, 190, 140],
    };
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h {
        raw.push(0); // filter type 0
        for x in 0..w {
            let border = x < 3 || x >= w - 3 || y < 3 || y >= h - 3;
            let bar = (20..28).contains(&y) && (12..w - 12).contains(&x);
            let rgb = if border || bar { accent } else { [24, 30, 38] };
            raw.extend_from_slice(&rgb);
        }
    }
    let mut zenc = ZlibEncoder::new(Vec::new(), Compression::default());
    let _ = zenc.write_all(&raw);
    let idat = zenc.finish().unwrap_or_default();

    let mut png = Vec::with_capacity(idat.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &idat);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut buf = Vec::with_capacity(4 + data.len());
    buf.extend_from_slice(kind);
    buf.extend_from_slice(data);
    out.extend_from_slice(&crc32(&buf).to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::DeflateDecoder;
    use std::collections::BTreeMap;
    use std::io::Read;

    fn unzip_all(bytes: &[u8]) -> BTreeMap<String, Vec<u8>> {
        let mut out = BTreeMap::new();
        let mut off = 0usize;
        while off + 30 <= bytes.len() {
            let sig =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            if sig != 0x0403_4b50 {
                break;
            }
            let comp_len = u32::from_le_bytes([
                bytes[off + 18],
                bytes[off + 19],
                bytes[off + 20],
                bytes[off + 21],
            ]) as usize;
            let name_len = u16::from_le_bytes([bytes[off + 26], bytes[off + 27]]) as usize;
            let extra_len = u16::from_le_bytes([bytes[off + 28], bytes[off + 29]]) as usize;
            let name = String::from_utf8(bytes[off + 30..off + 30 + name_len].to_vec())
                .expect("utf8 entry name");
            let data_start = off + 30 + name_len + extra_len;
            let compressed = &bytes[data_start..data_start + comp_len];
            let mut dec = DeflateDecoder::new(compressed);
            let mut plain = Vec::new();
            dec.read_to_end(&mut plain).expect("deflate decode");
            out.insert(name, plain);
            off = data_start + comp_len;
        }
        out
    }

    #[test]
    fn bcfzip_roundtrip_contains_version_markup_viewpoint_and_png() {
        let tmp = std::env::temp_dir().join(format!("pcc_bcf_test_{}.bcfzip", std::process::id()));
        let topic = BcfTopicInput {
            guid: deterministic_uuid("test-topic-1"),
            title: "Slab <North> +0.12m".into(),
            description: "Check slab & beam clearance".into(),
            status: "Open".into(),
            author: "tester@northidaholabs.com".into(),
            element_guids: vec!["3AbCdEfGhIjKlMnOpQrStU".into()],
            deviation_m: Some(0.12),
            camera: BcfCameraPose {
                position_world: [1006.0, 1994.0, 54.0],
                direction: [-0.6, 0.6, -0.4],
                up: [0.0, 0.0, 1.0],
                fov_deg: 55.0,
            },
            snapshot_png: None,
        };
        let summary = export_bcfzip(&tmp, std::slice::from_ref(&topic), BcfVersion::V3_0)
            .expect("export bcf");
        assert_eq!(summary.version, "3.0");
        assert_eq!(summary.topic_count, 1);

        let raw = std::fs::read(&tmp).expect("read bcfzip");
        std::fs::remove_file(&tmp).ok();
        let files = unzip_all(&raw);
        let ver = String::from_utf8(files["bcf.version"].clone()).unwrap();
        assert!(ver.contains("<Version VersionId=\"3.0\"/>"));
        assert!(!ver.contains("<DetailedVersion>"));

        let markup =
            String::from_utf8(files[&format!("{}/markup.bcf", topic.guid)].clone()).unwrap();
        assert!(markup.contains("Slab &lt;North&gt; +0.12m"));
        assert!(markup.contains("Check slab &amp; beam clearance"));
        let vp_elem = markup.find("<Viewpoints>").unwrap();
        let topic_close = markup.find("</Topic>").unwrap();
        assert!(
            vp_elem < topic_close,
            "BCF 3.0 Viewpoints must sit inside Topic"
        );
        assert!(markup.contains("<ViewPoint Guid="));

        let vp =
            String::from_utf8(files[&format!("{}/viewpoint.bcfv", topic.guid)].clone()).unwrap();
        assert!(vp.contains("IfcGuid=\"3AbCdEfGhIjKlMnOpQrStU\""));
        assert!(vp.contains("<Visibility DefaultVisibility=\"true\"/>"));
        assert!(vp.contains("<AspectRatio>1.333333</AspectRatio>"));
        assert!(vp.contains("<X>1006.000000</X>"));

        let png = &files[&format!("{}/snapshot.png", topic.guid)];
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn bcfzip_v21_includes_visibility_and_top_level_viewpoints_without_aspect_ratio() {
        let tmp =
            std::env::temp_dir().join(format!("pcc_bcf21_test_{}.bcfzip", std::process::id()));
        let topic = BcfTopicInput {
            guid: deterministic_uuid("test-topic-v21"),
            title: "Curb check".into(),
            description: "Offset check".into(),
            status: "Open".into(),
            author: "tester@northidaholabs.com".into(),
            element_guids: vec!["3AbCdEfGhIjKlMnOpQrStU".into()],
            deviation_m: Some(-0.08),
            camera: BcfCameraPose {
                position_world: [10.0, 20.0, 5.0],
                direction: [0.0, 1.0, 0.0],
                up: [0.0, 0.0, 1.0],
                fov_deg: 55.0,
            },
            snapshot_png: None,
        };
        let summary = export_bcfzip(&tmp, std::slice::from_ref(&topic), BcfVersion::V2_1)
            .expect("export bcf 2.1");
        assert_eq!(summary.version, "2.1");

        let raw = std::fs::read(&tmp).expect("read bcfzip");
        std::fs::remove_file(&tmp).ok();
        let files = unzip_all(&raw);
        let ver = String::from_utf8(files["bcf.version"].clone()).unwrap();
        assert!(ver.contains("VersionId=\"2.1\""));
        assert!(ver.contains("<DetailedVersion>2.1</DetailedVersion>"));

        let markup =
            String::from_utf8(files[&format!("{}/markup.bcf", topic.guid)].clone()).unwrap();
        assert!(markup.find("</Topic>").unwrap() < markup.find("<Viewpoints Guid=").unwrap());

        let vp =
            String::from_utf8(files[&format!("{}/viewpoint.bcfv", topic.guid)].clone()).unwrap();
        assert!(vp.contains("<Visibility DefaultVisibility=\"true\"/>"));
        assert!(!vp.contains("<AspectRatio>"));
    }
}
