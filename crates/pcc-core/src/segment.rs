//! Non-destructive cloud segmentation and oriented box crop.
//!
//! Extracts a subset of points into a new [`PointCloud`] while preserving packed
//! GPU attributes (XYZ, RGB, intensity, ASPRS class, SOR flag). The source cloud
//! stays intact unless the caller asks to cut, which returns the remaining points
//! as a second cloud.

use crate::fence::{point_in_polygon_2d, MAX_FENCE_VERTICES};
use crate::{next_cloud_id, CloudBounds, CloudPointGpu, PccError, PointCloud, Result};
use glam::DVec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

pub const ERR_SEGMENT_EMPTY: &str = "Segment or crop produced 0 points";
pub const ERR_SEGMENT_MASK_LEN: &str = "Point mask length must match the cloud point count";
pub const ERR_SEGMENT_TOO_FEW_VERTICES: &str = "Polygon requires at least 3 vertices";
pub const ERR_SEGMENT_TOO_MANY_VERTICES: &str =
    "Polygon exceeds maximum vertex limit (10000 vertices)";
pub const ERR_SEGMENT_NON_FINITE: &str = "Polygon or box coordinates must be finite numbers";
pub const ERR_CROP_BOX_SIZE: &str = "Crop box size must be finite and greater than 0 on every axis";
pub const ERR_CROP_BOX_AABB: &str = "Crop box min bounds must be strictly less than max bounds";
pub const ERR_SEGMENT_KEEP: &str = "keep must be inside or outside";

/// Whether extracted points lie inside or outside the polygon or selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentKeep {
    Inside,
    Outside,
}

impl SegmentKeep {
    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "inside" | "in" | "keep_inside" => Some(Self::Inside),
            "outside" | "out" | "keep_outside" => Some(Self::Outside),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inside => "inside",
            Self::Outside => "outside",
        }
    }

    fn wants_inside(self) -> bool {
        matches!(self, Self::Inside)
    }
}

/// Oriented 3D crop box in world coordinates.
///
/// `size` is the full extent on each local axis. Rotation is yaw (Z), pitch (Y),
/// then roll (X), in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrientedCropBox {
    pub center_world: [f64; 3],
    pub size: [f64; 3],
    pub rotation_deg: [f64; 3],
}

impl OrientedCropBox {
    pub fn new(center_world: [f64; 3], size: [f64; 3], rotation_deg: [f64; 3]) -> Result<Self> {
        let boxed = Self {
            center_world,
            size,
            rotation_deg,
        };
        boxed.validate()?;
        Ok(boxed)
    }

    pub fn from_aabb_world(min_world: [f64; 3], max_world: [f64; 3]) -> Result<Self> {
        for i in 0..3 {
            if !min_world[i].is_finite() || !max_world[i].is_finite() {
                return Err(PccError::InvalidData(ERR_SEGMENT_NON_FINITE.into()));
            }
            if min_world[i] >= max_world[i] {
                return Err(PccError::InvalidData(ERR_CROP_BOX_AABB.into()));
            }
        }
        Self::new(
            [
                (min_world[0] + max_world[0]) * 0.5,
                (min_world[1] + max_world[1]) * 0.5,
                (min_world[2] + max_world[2]) * 0.5,
            ],
            [
                max_world[0] - min_world[0],
                max_world[1] - min_world[1],
                max_world[2] - min_world[2],
            ],
            [0.0, 0.0, 0.0],
        )
    }

    pub fn from_local_aabb(
        origin_world: DVec3,
        min_local: [f32; 3],
        max_local: [f32; 3],
    ) -> Result<Self> {
        Self::from_aabb_world(
            [
                origin_world.x + min_local[0] as f64,
                origin_world.y + min_local[1] as f64,
                origin_world.z + min_local[2] as f64,
            ],
            [
                origin_world.x + max_local[0] as f64,
                origin_world.y + max_local[1] as f64,
                origin_world.z + max_local[2] as f64,
            ],
        )
    }

    pub fn validate(&self) -> Result<()> {
        if !self.center_world.iter().all(|v| v.is_finite())
            || !self.size.iter().all(|v| v.is_finite())
            || !self.rotation_deg.iter().all(|v| v.is_finite())
        {
            return Err(PccError::InvalidData(ERR_SEGMENT_NON_FINITE.into()));
        }
        if self.size.iter().any(|&s| s <= 0.0) {
            return Err(PccError::InvalidData(ERR_CROP_BOX_SIZE.into()));
        }
        Ok(())
    }

    fn rotation_matrix(&self) -> [[f64; 3]; 3] {
        let (sy, cy) = self.rotation_deg[0].to_radians().sin_cos();
        let (sp, cp) = self.rotation_deg[1].to_radians().sin_cos();
        let (sr, cr) = self.rotation_deg[2].to_radians().sin_cos();
        // R = Rz(yaw) * Ry(pitch) * Rx(roll)
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    }

    /// True when a camera-relative local point lies inside the oriented box.
    pub fn contains_local(&self, origin_world: DVec3, local: [f32; 3]) -> bool {
        if !local.iter().all(|v| v.is_finite()) {
            return false;
        }
        let world = [
            origin_world.x + local[0] as f64,
            origin_world.y + local[1] as f64,
            origin_world.z + local[2] as f64,
        ];
        self.contains_world(world)
    }

    pub fn contains_world(&self, world: [f64; 3]) -> bool {
        let dx = world[0] - self.center_world[0];
        let dy = world[1] - self.center_world[1];
        let dz = world[2] - self.center_world[2];
        let r = self.rotation_matrix();
        // Inverse rotation is R^T.
        let lx = r[0][0] * dx + r[1][0] * dy + r[2][0] * dz;
        let ly = r[0][1] * dx + r[1][1] * dy + r[2][1] * dz;
        let lz = r[0][2] * dx + r[1][2] * dy + r[2][2] * dz;
        lx.abs() <= self.size[0] * 0.5
            && ly.abs() <= self.size[1] * 0.5
            && lz.abs() <= self.size[2] * 0.5
    }

    /// Eight local-space corners in wireframe order matching the section slice box.
    pub fn corners_local(&self, origin_world: DVec3) -> [[f32; 3]; 8] {
        let r = self.rotation_matrix();
        let hx = self.size[0] * 0.5;
        let hy = self.size[1] * 0.5;
        let hz = self.size[2] * 0.5;
        let local_offsets = [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ];
        let mut out = [[0.0f32; 3]; 8];
        for (i, off) in local_offsets.iter().enumerate() {
            let wx = self.center_world[0] + r[0][0] * off[0] + r[0][1] * off[1] + r[0][2] * off[2];
            let wy = self.center_world[1] + r[1][0] * off[0] + r[1][1] * off[1] + r[1][2] * off[2];
            let wz = self.center_world[2] + r[2][0] * off[0] + r[2][1] * off[1] + r[2][2] * off[2];
            out[i] = [
                (wx - origin_world.x) as f32,
                (wy - origin_world.y) as f32,
                (wz - origin_world.z) as f32,
            ];
        }
        out
    }

    /// Axis-aligned world bounds of the oriented box, used for COPC region loads.
    pub fn aabb_world(&self) -> ([f64; 3], [f64; 3]) {
        let corners = self.corners_local(DVec3::ZERO);
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for c in corners {
            for i in 0..3 {
                let w = c[i] as f64;
                min[i] = min[i].min(w);
                max[i] = max[i].max(w);
            }
        }
        (min, max)
    }

    pub fn aabb_local(&self, origin_world: DVec3) -> ([f32; 3], [f32; 3]) {
        let corners = self.corners_local(origin_world);
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for c in corners {
            for i in 0..3 {
                min[i] = min[i].min(c[i]);
                max[i] = max[i].max(c[i]);
            }
        }
        (min, max)
    }
}

fn validate_polygon(polygon: &[[f64; 2]]) -> Result<()> {
    if polygon.len() < 3 {
        return Err(PccError::InvalidData(ERR_SEGMENT_TOO_FEW_VERTICES.into()));
    }
    if polygon.len() > MAX_FENCE_VERTICES {
        return Err(PccError::InvalidData(ERR_SEGMENT_TOO_MANY_VERTICES.into()));
    }
    if polygon
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite())
    {
        return Err(PccError::InvalidData(ERR_SEGMENT_NON_FINITE.into()));
    }
    Ok(())
}

fn point_visible(
    pt: &CloudPointGpu,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> bool {
    let cls = pt.classification().min(31);
    if (class_mask & (1u32 << cls as u32)) == 0 {
        return false;
    }
    if let Some((bmin, bmax)) = slice_bounds {
        let p = pt.pos;
        if p[0] < bmin[0]
            || p[0] > bmax[0]
            || p[1] < bmin[1]
            || p[1] > bmax[1]
            || p[2] < bmin[2]
            || p[2] > bmax[2]
        {
            return false;
        }
    }
    true
}

/// Build a keep-mask from a world-XY polygon. Hidden classes and points outside
/// the active slice stay unselected, matching the existing fence tool.
pub fn mask_world_xy_polygon(
    cloud: &PointCloud,
    polygon_xy: &[[f64; 2]],
    keep: SegmentKeep,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Result<Vec<bool>> {
    validate_polygon(polygon_xy)?;
    let ox = cloud.origin_world.x;
    let oy = cloud.origin_world.y;
    let want_inside = keep.wants_inside();
    Ok(cloud
        .points
        .par_iter()
        .map(|pt| {
            if !point_visible(pt, class_mask, slice_bounds) {
                return false;
            }
            let wx = ox + pt.pos[0] as f64;
            let wy = oy + pt.pos[1] as f64;
            let inside = point_in_polygon_2d(wx, wy, polygon_xy);
            if want_inside {
                inside
            } else {
                !inside
            }
        })
        .collect())
}

/// Build a keep-mask from a screen-space polygon. `project` maps a local XYZ
/// point to viewport pixels, returning `None` when the point is behind the camera.
pub fn mask_screen_polygon<F>(
    cloud: &PointCloud,
    polygon_screen: &[[f64; 2]],
    keep: SegmentKeep,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    project: F,
) -> Result<Vec<bool>>
where
    F: Fn([f32; 3]) -> Option<[f32; 2]> + Sync,
{
    validate_polygon(polygon_screen)?;
    let want_inside = keep.wants_inside();
    Ok(cloud
        .points
        .par_iter()
        .map(|pt| {
            if !point_visible(pt, class_mask, slice_bounds) {
                return false;
            }
            let Some(screen) = project(pt.pos) else {
                return !want_inside;
            };
            let inside = point_in_polygon_2d(screen[0] as f64, screen[1] as f64, polygon_screen);
            if want_inside {
                inside
            } else {
                !inside
            }
        })
        .collect())
}

/// Build a keep-mask from an oriented crop box. Hidden classes stay unselected.
pub fn mask_oriented_box(
    cloud: &PointCloud,
    crop_box: &OrientedCropBox,
    keep: SegmentKeep,
    class_mask: u32,
) -> Result<Vec<bool>> {
    crop_box.validate()?;
    let origin = cloud.origin_world;
    let want_inside = keep.wants_inside();
    Ok(cloud
        .points
        .par_iter()
        .map(|pt| {
            if !point_visible(pt, class_mask, None) {
                return false;
            }
            let inside = crop_box.contains_local(origin, pt.pos);
            if want_inside {
                inside
            } else {
                !inside
            }
        })
        .collect())
}

/// Visible-point mask from the current class filter and optional slice box.
pub fn mask_visible_points(
    cloud: &PointCloud,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
) -> Vec<bool> {
    cloud
        .points
        .par_iter()
        .map(|pt| point_visible(pt, class_mask, slice_bounds))
        .collect()
}

fn collect_masked_points(
    points: &[CloudPointGpu],
    mask: &[bool],
    want: bool,
) -> Vec<CloudPointGpu> {
    points
        .iter()
        .zip(mask.iter())
        .filter_map(|(pt, &flag)| (flag == want).then_some(*pt))
        .collect()
}

/// Recompute local and world bounds from the cloud's current points.
pub fn recompute_cloud_bounds(cloud: &mut PointCloud) {
    if cloud.points.is_empty() {
        cloud.bounds = CloudBounds {
            min_world: cloud.origin_world.to_array(),
            max_world: cloud.origin_world.to_array(),
            min_local: [0.0; 3],
            max_local: [0.0; 3],
        };
        return;
    }
    let mut min_l = [f32::INFINITY; 3];
    let mut max_l = [f32::NEG_INFINITY; 3];
    for pt in cloud.points.iter() {
        for i in 0..3 {
            min_l[i] = min_l[i].min(pt.pos[i]);
            max_l[i] = max_l[i].max(pt.pos[i]);
        }
    }
    cloud.bounds = CloudBounds {
        min_world: [
            cloud.origin_world.x + min_l[0] as f64,
            cloud.origin_world.y + min_l[1] as f64,
            cloud.origin_world.z + min_l[2] as f64,
        ],
        max_world: [
            cloud.origin_world.x + max_l[0] as f64,
            cloud.origin_world.y + max_l[1] as f64,
            cloud.origin_world.z + max_l[2] as f64,
        ],
        min_local: min_l,
        max_local: max_l,
    };
}

fn cloud_from_points(source: &PointCloud, points: Vec<CloudPointGpu>, name: String) -> PointCloud {
    let has_rgb = source.has_rgb
        && points
            .iter()
            .any(|pt| pt.rgba[0] != 0 || pt.rgba[1] != 0 || pt.rgba[2] != 0);
    let has_classifications = points.iter().any(|pt| pt.classification() > 1);
    let mut cloud = PointCloud {
        id: next_cloud_id(),
        source_path: source.source_path.clone(),
        input_sha256: source.input_sha256.clone(),
        name,
        is_demo: source.is_demo,
        origin_world: source.origin_world,
        bounds: source.bounds.clone(),
        crs: source.crs.clone(),
        has_rgb,
        has_classifications,
        points: Arc::new(points),
        registration: source.registration.clone(),
        scalar_fields: Default::default(),
        active_scalar_field: None,
        opaque_extra_bytes: None,
        las_roundtrip: None,
    };
    recompute_cloud_bounds(&mut cloud);
    cloud
}

fn slice_cloud_from_mask(
    source: &PointCloud,
    mask: &[bool],
    keep: bool,
    points: Vec<CloudPointGpu>,
    name: String,
) -> Result<PointCloud> {
    crate::scalar_las_vlr::validate_cloud_sidecar_lengths(source)?;
    let mut cloud = cloud_from_points(source, points, name);
    for (k, sf) in &source.scalar_fields {
        cloud
            .scalar_fields
            .insert(k.clone(), sf.slice_by_mask(mask, keep)?);
    }
    cloud.active_scalar_field = source.active_scalar_field.clone();
    cloud.opaque_extra_bytes = source
        .opaque_extra_bytes
        .as_ref()
        .map(|op| op.slice_by_mask(mask, keep));
    cloud.las_roundtrip = source
        .las_roundtrip
        .as_ref()
        .map(|m| Arc::new(m.slice_by_mask(mask, keep)));
    Ok(cloud)
}

/// Copy points whose mask bit is true into a new cloud. Packed attributes are preserved.
pub fn subset_cloud(
    source: &PointCloud,
    mask: &[bool],
    name: impl Into<String>,
) -> Result<PointCloud> {
    if mask.len() != source.points.len() {
        return Err(PccError::InvalidData(ERR_SEGMENT_MASK_LEN.into()));
    }
    let kept = collect_masked_points(&source.points, mask, true);
    if kept.is_empty() {
        return Err(PccError::InvalidData(ERR_SEGMENT_EMPTY.into()));
    }
    slice_cloud_from_mask(source, mask, true, kept, name.into())
}

/// Split `source` into `(remaining, extracted)` using `extract_mask`.
/// Remaining may be empty. Extracted must contain at least one point.
pub fn split_cloud(
    source: &PointCloud,
    extract_mask: &[bool],
    extracted_name: impl Into<String>,
) -> Result<(PointCloud, PointCloud)> {
    if extract_mask.len() != source.points.len() {
        return Err(PccError::InvalidData(ERR_SEGMENT_MASK_LEN.into()));
    }
    let extracted_pts = collect_masked_points(&source.points, extract_mask, true);
    if extracted_pts.is_empty() {
        return Err(PccError::InvalidData(ERR_SEGMENT_EMPTY.into()));
    }
    let remaining_pts = collect_masked_points(&source.points, extract_mask, false);
    let extracted = slice_cloud_from_mask(
        source,
        extract_mask,
        true,
        extracted_pts,
        extracted_name.into(),
    )?;
    let remaining = slice_cloud_from_mask(
        source,
        extract_mask,
        false,
        remaining_pts,
        source.name.clone(),
    )?;
    Ok((remaining, extracted))
}

/// Segment by world-XY polygon and return a new cloud. Source is not mutated.
pub fn segment_cloud_by_polygon(
    source: &PointCloud,
    polygon_xy: &[[f64; 2]],
    keep: SegmentKeep,
    class_mask: u32,
    slice_bounds: Option<([f32; 3], [f32; 3])>,
    name: impl Into<String>,
) -> Result<PointCloud> {
    let mask = mask_world_xy_polygon(source, polygon_xy, keep, class_mask, slice_bounds)?;
    subset_cloud(source, &mask, name)
}

/// Crop by oriented box and return a new cloud of points inside the box.
pub fn crop_cloud_by_box(
    source: &PointCloud,
    crop_box: &OrientedCropBox,
    class_mask: u32,
    name: impl Into<String>,
) -> Result<PointCloud> {
    let mask = mask_oriented_box(source, crop_box, SegmentKeep::Inside, class_mask)?;
    subset_cloud(source, &mask, name)
}

/// Crop by axis-aligned world bounds and return a new cloud of points inside.
pub fn crop_cloud_by_aabb(
    source: &PointCloud,
    min_world: [f64; 3],
    max_world: [f64; 3],
    class_mask: u32,
    name: impl Into<String>,
) -> Result<PointCloud> {
    let crop_box = OrientedCropBox::from_aabb_world(min_world, max_world)?;
    crop_cloud_by_box(source, &crop_box, class_mask, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::export_cloud_las_laz;
    use crate::CloudPointGpu;

    fn sample_cloud() -> PointCloud {
        let origin = DVec3::new(1000.0, 2000.0, 50.0);
        let pts = vec![
            CloudPointGpu::from_raw_intensity([0.0, 0.0, 1.0], 1000, [10, 20, 30, 255], 2),
            CloudPointGpu::from_raw_intensity([4.0, 0.0, 1.0], 2000, [40, 50, 60, 255], 11),
            CloudPointGpu::from_raw_intensity([0.0, 4.0, 2.0], 3000, [70, 80, 90, 255], 5),
            CloudPointGpu::from_raw_intensity([8.0, 8.0, 3.0], 4000, [100, 110, 120, 255], 6),
        ];
        let mut cloud = PointCloud {
            id: next_cloud_id(),
            source_path: None,
            input_sha256: Some("abc".into()),
            name: "sample.laz".into(),
            is_demo: false,
            origin_world: origin,
            bounds: CloudBounds {
                min_world: [1000.0, 2000.0, 51.0],
                max_world: [1008.0, 2008.0, 53.0],
                min_local: [0.0, 0.0, 1.0],
                max_local: [8.0, 8.0, 3.0],
            },
            crs: crate::CrsInfo {
                label: "EPSG:1111".into(),
                units: "m".into(),
                wkt: None,
            },
            has_rgb: true,
            has_classifications: true,
            points: Arc::new(pts),
            registration: None,
            scalar_fields: Default::default(),
            active_scalar_field: None,
            opaque_extra_bytes: None,
            las_roundtrip: None,
        };
        recompute_cloud_bounds(&mut cloud);
        cloud
    }

    #[test]
    fn polygon_segment_inside_preserves_attributes_and_leaves_source() {
        let cloud = sample_cloud();
        let poly = vec![
            [999.0, 1999.0],
            [1005.0, 1999.0],
            [1005.0, 2005.0],
            [999.0, 2005.0],
        ];
        let extracted =
            segment_cloud_by_polygon(&cloud, &poly, SegmentKeep::Inside, u32::MAX, None, "inside")
                .unwrap();
        assert_eq!(cloud.points.len(), 4);
        assert_eq!(extracted.points.len(), 3);
        assert_eq!(extracted.origin_world, cloud.origin_world);
        assert_eq!(extracted.crs.label, "EPSG:1111");
        assert_eq!(extracted.points[0].rgba, [10, 20, 30, 255]);
        assert_eq!(extracted.points[0].raw_intensity(), 1000);
        assert_eq!(extracted.points[0].classification(), 2);
        assert_eq!(extracted.points[1].classification(), 11);
        assert_eq!(extracted.points[2].classification(), 5);
        assert!(extracted.points.iter().all(|p| p.classification() != 6));
    }

    #[test]
    fn polygon_segment_outside_and_class_mask() {
        let cloud = sample_cloud();
        let poly = vec![
            [999.0, 1999.0],
            [1005.0, 1999.0],
            [1005.0, 2005.0],
            [999.0, 2005.0],
        ];
        let extracted = segment_cloud_by_polygon(
            &cloud,
            &poly,
            SegmentKeep::Outside,
            u32::MAX,
            None,
            "outside",
        )
        .unwrap();
        assert_eq!(extracted.points.len(), 1);
        assert_eq!(extracted.points[0].classification(), 6);

        let mask_no_ground = !(1u32 << 2);
        let visible_inside = segment_cloud_by_polygon(
            &cloud,
            &poly,
            SegmentKeep::Inside,
            mask_no_ground,
            None,
            "visible",
        )
        .unwrap();
        assert_eq!(visible_inside.points.len(), 2);
        assert!(visible_inside
            .points
            .iter()
            .all(|p| p.classification() != 2));
    }

    #[test]
    fn split_cloud_cut_returns_remaining_and_extracted() {
        let cloud = sample_cloud();
        let mask = vec![true, false, true, false];
        let (remaining, extracted) = split_cloud(&cloud, &mask, "cut").unwrap();
        assert_eq!(extracted.points.len(), 2);
        assert_eq!(remaining.points.len(), 2);
        assert_eq!(extracted.points[0].classification(), 2);
        assert_eq!(remaining.points[0].classification(), 11);
        assert_eq!(cloud.points.len(), 4);
    }

    #[test]
    fn axis_aligned_and_rotated_box_crop() {
        let cloud = sample_cloud();
        let cropped = crop_cloud_by_aabb(
            &cloud,
            [999.5, 1999.5, 50.5],
            [1004.5, 2003.5, 51.5],
            u32::MAX,
            "aabb",
        )
        .unwrap();
        assert_eq!(cropped.points.len(), 2);

        let rotated =
            OrientedCropBox::new([1002.0, 2002.0, 51.5], [3.0, 12.0, 4.0], [45.0, 0.0, 0.0])
                .unwrap();
        assert!(rotated.contains_world([1002.0, 2002.0, 51.5]));
        assert!(!rotated.contains_world([1008.0, 2008.0, 53.0]));
        let cropped_rot = crop_cloud_by_box(&cloud, &rotated, u32::MAX, "rot").unwrap();
        assert!(!cropped_rot.points.is_empty());
        assert!(cropped_rot.points.len() < cloud.points.len());
    }

    #[test]
    fn screen_polygon_uses_projected_pixels() {
        let cloud = sample_cloud();
        let poly = vec![[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]];
        let mask = mask_screen_polygon(
            &cloud,
            &poly,
            SegmentKeep::Inside,
            u32::MAX,
            None,
            |local| Some([local[0] * 10.0, local[1] * 10.0]),
        )
        .unwrap();
        let extracted = subset_cloud(&cloud, &mask, "screen").unwrap();
        assert_eq!(extracted.points.len(), 3);
    }

    #[test]
    fn extracted_cloud_roundtrips_through_las_export() {
        let cloud = sample_cloud();
        let extracted = crop_cloud_by_aabb(
            &cloud,
            [999.5, 1999.5, 50.5],
            [1004.5, 2003.5, 51.5],
            u32::MAX,
            "aabb",
        )
        .unwrap();
        let path =
            std::env::temp_dir().join(format!("pcc_segment_export_{}.las", std::process::id()));
        let n = export_cloud_las_laz(&extracted, &path, u32::MAX, None).unwrap();
        assert_eq!(n, extracted.points.len());
        let loaded = PointCloud::from_las_path(&path).unwrap();
        assert_eq!(loaded.points.len(), extracted.points.len());
        let mut classes: Vec<u8> = loaded.points.iter().map(|p| p.classification()).collect();
        classes.sort_unstable();
        assert_eq!(classes, vec![2, 11]);
        assert!(loaded.has_rgb);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_empty_extract_and_invalid_box() {
        let cloud = sample_cloud();
        let err = subset_cloud(&cloud, &[false, false, false, false], "none").unwrap_err();
        assert!(err.to_string().contains(ERR_SEGMENT_EMPTY));
        assert!(OrientedCropBox::new([0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0; 3]).is_err());
        assert!(OrientedCropBox::from_aabb_world([1.0, 0.0, 0.0], [0.0, 1.0, 1.0]).is_err());
        assert!(SegmentKeep::from_str_loose("inside") == Some(SegmentKeep::Inside));
        assert!(SegmentKeep::from_str_loose("nope").is_none());
    }

    #[test]
    fn visible_mask_respects_slice_and_class() {
        let cloud = sample_cloud();
        let slice = Some(([0.0, 0.0, 0.0], [5.0, 5.0, 1.5]));
        let mask = mask_visible_points(&cloud, u32::MAX, slice);
        assert_eq!(mask, vec![true, true, false, false]);
    }
}
