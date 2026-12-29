use crate::{PccError, Result};
use serde::{Deserialize, Serialize};

/// Normalize a survey bearing / azimuth angle in degrees into `[0.0, 360.0)`.
pub fn normalize_azimuth_deg(deg: f32) -> f32 {
    let mut norm = deg.rem_euclid(360.0);
    if norm >= 360.0 || norm == -0.0 {
        norm = 0.0;
    }
    norm
}

/// Arbitrary-bearing 2D cross-section alignment defined in camera-relative local XY coordinates.
///
/// Uses standard survey bearing convention:
/// - `azimuth_deg = 0.0`: North (`+Y`), right-of-line = East (`+X`)
/// - `azimuth_deg = 90.0`: East (`+X`), right-of-line = South (`-Y`)
/// - `azimuth_deg` is always normalized to `[0.0, 360.0)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SectionAlignment {
    /// Local XY baseline origin `[x, y]`.
    pub origin_xy: [f32; 2],
    /// Survey bearing in degrees clockwise from `+Y` (North), normalized to `[0.0, 360.0)`.
    pub azimuth_deg: f32,
    /// Station distance along `forward_unit()` from `origin_xy`.
    pub station: f32,
    /// Full slice thickness along the alignment axis (`|along - station| <= depth * 0.5`).
    pub depth: f32,
    /// Optional cross-track half-width cutoff (`|cross| <= half_width`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_width: Option<f32>,
}

impl SectionAlignment {
    /// Construct and validate a `SectionAlignment`, rejecting non-finite or non-positive values.
    pub fn new(
        origin_xy: [f32; 2],
        azimuth_deg: f32,
        station: f32,
        depth: f32,
        half_width: Option<f32>,
    ) -> Result<Self> {
        if !origin_xy[0].is_finite() || !origin_xy[1].is_finite() {
            return Err(PccError::InvalidData(
                "Section origin_xy coordinates must be finite".into(),
            ));
        }
        if !azimuth_deg.is_finite() {
            return Err(PccError::InvalidData(
                "Section azimuth_deg must be finite".into(),
            ));
        }
        if !station.is_finite() {
            return Err(PccError::InvalidData(
                "Section station must be finite".into(),
            ));
        }
        if !depth.is_finite() || depth <= 0.0 {
            return Err(PccError::InvalidData(
                "Section depth must be finite and > 0".into(),
            ));
        }
        if let Some(hw) = half_width {
            if !hw.is_finite() || hw <= 0.0 {
                return Err(PccError::InvalidData(
                    "Section half_width must be finite and > 0".into(),
                ));
            }
        }
        Ok(Self {
            origin_xy,
            azimuth_deg: normalize_azimuth_deg(azimuth_deg),
            station,
            depth,
            half_width,
        })
    }

    /// Build a `SectionAlignment` from a 2-point baseline (`p1 -> p2`) with `station = 0.0`.
    /// Rejects non-finite inputs, non-positive `depth`, and coincident points.
    pub fn from_two_points(p1: [f32; 2], p2: [f32; 2], depth: f32) -> Result<Self> {
        if !p1[0].is_finite() || !p1[1].is_finite() || !p2[0].is_finite() || !p2[1].is_finite() {
            return Err(PccError::InvalidData(
                "Baseline points must have finite coordinates".into(),
            ));
        }
        if !depth.is_finite() || depth <= 0.0 {
            return Err(PccError::InvalidData(
                "Section depth must be finite and > 0".into(),
            ));
        }
        let dx = p2[0] - p1[0];
        let dy = p2[1] - p1[1];
        let len = dx.hypot(dy);
        if !len.is_finite() || len < 1e-4 {
            return Err(PccError::InvalidData(
                "Baseline points must be distinct (non-coincident)".into(),
            ));
        }
        let azimuth_deg = normalize_azimuth_deg(dx.atan2(dy).to_degrees());
        Ok(Self {
            origin_xy: p1,
            azimuth_deg,
            station: 0.0,
            depth,
            half_width: None,
        })
    }

    /// Unit vector pointing up-station along the survey bearing (`0°` = `[0, 1]`, `90°` = `[1, 0]`).
    pub fn forward_unit(&self) -> [f32; 2] {
        let rad = self.azimuth_deg.to_radians();
        [rad.sin(), rad.cos()]
    }

    /// Unit vector pointing right-of-line (perpendicular to `forward_unit()`, clockwise 90°).
    /// Forms an orthonormal basis in XY with `forward_unit()`.
    pub fn right_unit(&self) -> [f32; 2] {
        let rad = self.azimuth_deg.to_radians();
        [rad.cos(), -rad.sin()]
    }

    /// World-local XY center of the active section plane at `self.station`.
    pub fn center_xy(&self) -> [f32; 2] {
        let fwd = self.forward_unit();
        [
            self.origin_xy[0] + fwd[0] * self.station,
            self.origin_xy[1] + fwd[1] * self.station,
        ]
    }

    /// Rotate the alignment to `new_azimuth_deg` while keeping the active section center fixed.
    pub fn with_azimuth_pivoted(&self, new_azimuth_deg: f32) -> Result<Self> {
        if !new_azimuth_deg.is_finite() {
            return Err(PccError::InvalidData(
                "Section azimuth_deg must be finite".into(),
            ));
        }
        let center = self.center_xy();
        Self::new(center, new_azimuth_deg, 0.0, self.depth, self.half_width)
    }

    /// Project a local 3D point onto the active perpendicular cross-section plane.
    /// Returns `Some((cross_track, z))` when `|along - station| <= depth * 0.5`
    /// and (if set) `|cross_track| <= half_width`.
    pub fn project_point(&self, local_xyz: [f32; 3]) -> Option<(f32, f32)> {
        if !local_xyz[0].is_finite() || !local_xyz[1].is_finite() || !local_xyz[2].is_finite() {
            return None;
        }
        let dx = local_xyz[0] - self.origin_xy[0];
        let dy = local_xyz[1] - self.origin_xy[1];
        let fwd = self.forward_unit();
        let right = self.right_unit();
        let along = dx * fwd[0] + dy * fwd[1];
        let half_depth = (self.depth * 0.5).max(0.05);
        if (along - self.station).abs() > half_depth {
            return None;
        }
        let cross = dx * right[0] + dy * right[1];
        if let Some(hw) = self.half_width {
            if cross.abs() > hw {
                return None;
            }
        }
        Some((cross, local_xyz[2]))
    }

    /// Compute `(min_station, max_station)` spanning the 4 XY corners of a local AABB.
    pub fn station_bounds_for_aabb(&self, min_local: [f32; 3], max_local: [f32; 3]) -> (f32, f32) {
        let fwd = self.forward_unit();
        let xs = [min_local[0], max_local[0]];
        let ys = [min_local[1], max_local[1]];
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &x in &xs {
            for &y in &ys {
                let s = (x - self.origin_xy[0]) * fwd[0] + (y - self.origin_xy[1]) * fwd[1];
                if s < lo {
                    lo = s;
                }
                if s > hi {
                    hi = s;
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            (-10.0, 10.0)
        } else {
            (lo, hi)
        }
    }

    /// Compute `(min_cross, max_cross)` spanning the 4 XY corners of a local AABB,
    /// or `(-hw, hw)` when `self.half_width` is explicitly set.
    pub fn cross_bounds_for_aabb(&self, min_local: [f32; 3], max_local: [f32; 3]) -> (f32, f32) {
        if let Some(hw) = self.half_width {
            return (-hw, hw);
        }
        let right = self.right_unit();
        let xs = [min_local[0], max_local[0]];
        let ys = [min_local[1], max_local[1]];
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &x in &xs {
            for &y in &ys {
                let c = (x - self.origin_xy[0]) * right[0] + (y - self.origin_xy[1]) * right[1];
                if c < lo {
                    lo = c;
                }
                if c > hi {
                    hi = c;
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            (-20.0, 20.0)
        } else {
            (lo, hi)
        }
    }

    /// Compute the 8 corners of the oriented 3D cyan section slice box in wireframe order:
    /// - `0..=3`: bottom ring (`-d/-w`, `+d/-w`, `+d/+w`, `-d/+w`) at `z_min`
    /// - `4..=7`: top ring (`-d/-w`, `+d/-w`, `+d/+w`, `-d/+w`) at `z_max`
    pub fn oriented_slice_corners(
        &self,
        z_min: f32,
        z_max: f32,
        fallback_half_width: f32,
    ) -> [[f32; 3]; 8] {
        let fwd = self.forward_unit();
        let right = self.right_unit();
        let half_d = (self.depth * 0.5).max(0.05);
        let half_w = self.half_width.unwrap_or(fallback_half_width).max(1e-3);
        let center = self.center_xy();
        let make = |along_off: f32, right_off: f32, z: f32| -> [f32; 3] {
            [
                center[0] + fwd[0] * along_off + right[0] * right_off,
                center[1] + fwd[1] * along_off + right[1] * right_off,
                z,
            ]
        };
        [
            make(-half_d, -half_w, z_min),
            make(half_d, -half_w, z_min),
            make(half_d, half_w, z_min),
            make(-half_d, half_w, z_min),
            make(-half_d, -half_w, z_max),
            make(half_d, -half_w, z_max),
            make(half_d, half_w, z_max),
            make(-half_d, half_w, z_max),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    #[test]
    fn orthonormal_basis_and_projection_exact_at_survey_bearings() {
        let origin = [10.0, -5.0];
        for az in [0.0_f32, 45.0, 90.0, 135.0, 270.0] {
            let align =
                SectionAlignment::new(origin, az, 12.0, 4.0, Some(8.0)).expect("valid alignment");
            let fwd = align.forward_unit();
            let right = align.right_unit();
            let f_len = fwd[0].hypot(fwd[1]);
            let r_len = right[0].hypot(right[1]);
            let dot = fwd[0] * right[0] + fwd[1] * right[1];
            assert!((f_len - 1.0).abs() < 1e-6, "az={az} |fwd|={f_len}");
            assert!((r_len - 1.0).abs() < 1e-6, "az={az} |right|={r_len}");
            assert!(dot.abs() < 1e-6, "az={az} dot={dot}");

            // Exact point at station=12, cross=+3.5, z=7.25 must project to (3.5, 7.25).
            let pt_in = [
                origin[0] + fwd[0] * 12.0 + right[0] * 3.5,
                origin[1] + fwd[1] * 12.0 + right[1] * 3.5,
                7.25,
            ];
            let proj = align.project_point(pt_in).expect("point inside slice");
            assert!(
                (proj.0 - 3.5).abs() < 1e-4 && (proj.1 - 7.25).abs() < 1e-4,
                "az={az} got {proj:?}"
            );

            // Point at boundary along=12+2.0 is included; 12+2.05 is excluded.
            let pt_edge = [
                origin[0] + fwd[0] * 14.0 + right[0] * -2.0,
                origin[1] + fwd[1] * 14.0 + right[1] * -2.0,
                1.0,
            ];
            let edge_proj = align.project_point(pt_edge).expect("boundary included");
            assert!((edge_proj.0 - (-2.0)).abs() < 1e-4);

            let pt_out_along = [origin[0] + fwd[0] * 14.05, origin[1] + fwd[1] * 14.05, 1.0];
            assert!(align.project_point(pt_out_along).is_none());

            // Point beyond half_width=8.0 is excluded.
            let pt_out_cross = [
                origin[0] + fwd[0] * 12.0 + right[0] * 8.1,
                origin[1] + fwd[1] * 12.0 + right[1] * 8.1,
                1.0,
            ];
            assert!(align.project_point(pt_out_cross).is_none());

            // Stepping station by +2.05 moves the slice center directly onto pt_out_along.
            let mut stepped = align;
            stepped.station += 2.05;
            let sproj = stepped
                .project_point(pt_out_along)
                .expect("stepped slice captures point");
            assert!(sproj.0.abs() < 1e-4);
        }
    }

    #[test]
    fn from_two_points_computes_expected_bearings_and_rejects_bad_inputs() {
        let n = SectionAlignment::from_two_points([0.0, 0.0], [0.0, 10.0], 2.0).unwrap();
        assert!((n.azimuth_deg - 0.0).abs() < 1e-5);
        assert_eq!(n.forward_unit(), [0.0, 1.0]);

        let ne = SectionAlignment::from_two_points([1.0, 2.0], [11.0, 12.0], 3.0).unwrap();
        assert!((ne.azimuth_deg - 45.0).abs() < 1e-4);
        assert_eq!(ne.origin_xy, [1.0, 2.0]);
        assert_eq!(ne.station, 0.0);

        let e = SectionAlignment::from_two_points([0.0, 0.0], [5.0, 0.0], 2.0).unwrap();
        assert!((e.azimuth_deg - 90.0).abs() < 1e-4);

        let se = SectionAlignment::from_two_points([0.0, 0.0], [5.0, -5.0], 2.0).unwrap();
        assert!((se.azimuth_deg - 135.0).abs() < 1e-4);

        let w = SectionAlignment::from_two_points([0.0, 0.0], [-5.0, 0.0], 2.0).unwrap();
        assert!((w.azimuth_deg - 270.0).abs() < 1e-4);

        // Coincident and near-coincident points rejected.
        assert!(SectionAlignment::from_two_points([3.0, 4.0], [3.0, 4.0], 2.0).is_err());
        assert!(SectionAlignment::from_two_points([3.0, 4.0], [3.0 + 1e-5, 4.0], 2.0).is_err());
        // Non-finite inputs and non-positive depth rejected.
        assert!(SectionAlignment::from_two_points([f32::NAN, 0.0], [1.0, 1.0], 2.0).is_err());
        assert!(SectionAlignment::from_two_points([0.0, 0.0], [f32::INFINITY, 1.0], 2.0).is_err());
        assert!(SectionAlignment::from_two_points([0.0, 0.0], [1.0, 1.0], 0.0).is_err());
        assert!(SectionAlignment::from_two_points([0.0, 0.0], [1.0, 1.0], -1.0).is_err());
        assert!(SectionAlignment::from_two_points([0.0, 0.0], [1.0, 1.0], f32::NAN).is_err());
    }

    #[test]
    fn oriented_slice_corners_have_exact_orthogonal_edge_lengths() {
        let align = SectionAlignment::new([5.0, -3.0], 135.0, 7.0, 4.0, Some(10.0)).unwrap();
        let c = align.oriented_slice_corners(-2.0, 6.0, 99.0);
        // Edge along forward (depth = 4.0).
        let ef = sub3(c[1], c[0]);
        // Edge along right (2 * half_width = 20.0).
        let er = sub3(c[3], c[0]);
        // Edge along vertical (z_max - z_min = 8.0).
        let ez = sub3(c[4], c[0]);

        assert!((dist3(c[1], c[0]) - 4.0).abs() < 1e-4);
        assert!((dist3(c[2], c[3]) - 4.0).abs() < 1e-4);
        assert!((dist3(c[5], c[4]) - 4.0).abs() < 1e-4);
        assert!((dist3(c[3], c[0]) - 20.0).abs() < 1e-4);
        assert!((dist3(c[2], c[1]) - 20.0).abs() < 1e-4);
        assert!((dist3(c[4], c[0]) - 8.0).abs() < 1e-4);
        assert!((dist3(c[6], c[2]) - 8.0).abs() < 1e-4);

        assert!(dot3(ef, er).abs() < 1e-4);
        assert!(dot3(ef, ez).abs() < 1e-4);
        assert!(dot3(er, ez).abs() < 1e-4);

        // Fallback half-width used when align.half_width is None.
        let unclipped = SectionAlignment::new([0.0, 0.0], 45.0, 0.0, 2.0, None).unwrap();
        let uc = unclipped.oriented_slice_corners(0.0, 5.0, 12.5);
        assert!((dist3(uc[3], uc[0]) - 25.0).abs() < 1e-4);

        // Narrow explicit half_width=0.2 must match wireframe width 2.0 * 0.2 = 0.4 (no 0.5 clamp).
        let narrow = SectionAlignment::new([2.0, 3.0], 30.0, 1.0, 2.0, Some(0.2)).unwrap();
        let nc = narrow.oriented_slice_corners(-1.0, 4.0, 50.0);
        assert!((dist3(nc[3], nc[0]) - 0.4).abs() < 1e-4);
        assert!((dist3(nc[2], nc[1]) - 0.4).abs() < 1e-4);
    }

    #[test]
    fn azimuth_normalization_and_pivot_preserve_center() {
        assert_eq!(normalize_azimuth_deg(-90.0), 270.0);
        assert_eq!(normalize_azimuth_deg(360.0), 0.0);
        assert_eq!(normalize_azimuth_deg(405.0), 45.0);
        assert_eq!(normalize_azimuth_deg(-0.0), 0.0);

        let a = SectionAlignment::new([10.0, 20.0], 30.0, 15.0, 3.0, Some(12.0)).unwrap();
        let center_before = a.center_xy();
        let b = a.with_azimuth_pivoted(120.0).unwrap();
        let center_after = b.center_xy();
        assert!((center_before[0] - center_after[0]).abs() < 1e-4);
        assert!((center_before[1] - center_after[1]).abs() < 1e-4);
        assert!((b.azimuth_deg - 120.0).abs() < 1e-4);
        assert_eq!(b.depth, 3.0);
        assert_eq!(b.half_width, Some(12.0));
    }
}
