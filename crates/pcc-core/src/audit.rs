use crate::PointCloud;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Deterministic pre-drafting quality audit of a point cloud.
/// Gives surveyors & AI agents quantitative density, CRS, elevation, and spec-readiness
/// facts without ever guessing or hallucinating.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanAudit {
    pub cloud_name: String,
    pub point_count: usize,
    pub crs_label: String,
    pub crs_units: String,
    pub crs_warning: Option<String>,
    pub world_z_min: f64,
    pub world_z_max: f64,
    pub occupied_cells_1u: usize,
    pub mean_density_per_sq_unit: f64,
    pub mean_density_per_sq_m: f64,
    pub p10_density_per_sq_unit: f64,
    pub p10_density_per_sq_m: f64,
    pub low_density_cells: usize,
    pub meets_uav_15_spec: bool,
    pub meets_mobile_80_spec: bool,
    pub class_counts: Vec<(u8, usize)>,
}

fn linear_unit_to_meters(units: &str) -> Option<f64> {
    match units.trim().to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => Some(1.0),
        "us-ft" | "us survey foot" | "us_survey_foot" | "survey foot" | "foot_us" => {
            Some(1200.0 / 3937.0)
        }
        "ft" | "foot" | "feet" | "international foot" | "foot_international" => Some(0.3048),
        _ => None,
    }
}

/// Run a deterministic 1-unit grid density & CRS audit over `cloud`.
/// Normalizes imperial (`ft` / `us-ft`) densities into `pts/m²` before checking
/// UAV (15 pts/m²) and mobile-LiDAR (80 pts/m²) specs.
pub fn audit_scan(cloud: &PointCloud) -> ScanAudit {
    let mut cell_counts: HashMap<(i32, i32), usize> = HashMap::new();
    let mut class_hist = [0usize; 256];

    for p in cloud.points.iter() {
        let gx = p.pos[0].floor() as i32;
        let gy = p.pos[1].floor() as i32;
        *cell_counts.entry((gx, gy)).or_insert(0) += 1;
        class_hist[(p.classification as usize) & 0xFF] += 1;
    }

    let occupied_cells_1u = cell_counts.len();
    let mut densities: Vec<usize> = cell_counts.into_values().collect();
    densities.sort_unstable();

    let mean_density_per_sq_unit = if occupied_cells_1u == 0 {
        0.0
    } else {
        cloud.points.len() as f64 / occupied_cells_1u as f64
    };
    let recognized_u2m = linear_unit_to_meters(&cloud.crs.units);
    let u2m = recognized_u2m.unwrap_or(1.0);
    let sq_m_per_sq_unit = u2m * u2m;
    let mean_density_per_sq_m = mean_density_per_sq_unit / sq_m_per_sq_unit;
    let p10_density_per_sq_unit = if densities.is_empty() {
        0.0
    } else {
        densities[densities.len() / 10] as f64
    };
    let p10_density_per_sq_m = p10_density_per_sq_unit / sq_m_per_sq_unit;
    let low_threshold_per_sq_unit = (15.0 * sq_m_per_sq_unit).max(1.0);
    let low_density_cells = densities
        .iter()
        .filter(|&&c| (c as f64) < low_threshold_per_sq_unit)
        .count();

    let crs_warning = if recognized_u2m.is_none() {
        Some(format!(
            "CRS linear units '{}' are unrecognized (assumed meters) — verify EPSG / meters vs US Survey Feet before exporting CAD",
            cloud.crs.units
        ))
    } else {
        None
    };

    let class_counts = class_hist
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(k, &c)| (k as u8, c))
        .collect();

    ScanAudit {
        cloud_name: cloud.name.clone(),
        point_count: cloud.points.len(),
        crs_label: cloud.crs.label.clone(),
        crs_units: cloud.crs.units.clone(),
        crs_warning,
        world_z_min: cloud.bounds.min_world[2],
        world_z_max: cloud.bounds.max_world[2],
        occupied_cells_1u,
        mean_density_per_sq_unit,
        mean_density_per_sq_m,
        p10_density_per_sq_unit,
        p10_density_per_sq_m,
        low_density_cells,
        meets_uav_15_spec: recognized_u2m.is_some() && mean_density_per_sq_m >= 15.0,
        meets_mobile_80_spec: recognized_u2m.is_some() && mean_density_per_sq_m >= 80.0,
        class_counts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_corridor_audit_computes_real_density_and_passes_uav_spec() {
        let cloud = PointCloud::demo_corridor();
        let audit = audit_scan(&cloud);
        assert_eq!(audit.point_count, cloud.points.len());
        assert!(audit.occupied_cells_1u > 500);
        assert!(audit.mean_density_per_sq_m > 50.0);
        assert!(audit.meets_uav_15_spec);
        assert!(audit.crs_warning.is_none());
    }

    #[test]
    fn us_ft_cloud_converts_density_to_pts_per_sq_meter() {
        let mut cloud = PointCloud::demo_corridor();
        cloud.crs.units = "us-ft".into();
        let audit = audit_scan(&cloud);
        // 1 sq ft ~= 0.0929 sq m, so pts/m² is ~10.76x larger than pts/ft².
        assert!(audit.mean_density_per_sq_m > audit.mean_density_per_sq_unit * 10.0);
        assert!(audit.p10_density_per_sq_m > audit.p10_density_per_sq_unit * 10.0);
        assert!(audit.meets_mobile_80_spec);
    }

    #[test]
    fn audit_recognizes_wkt_unit_aliases_and_fails_closed_on_unknown() {
        for us_unit in ["US survey foot", "Foot_US"] {
            let mut us_ft = PointCloud::demo_corridor();
            us_ft.crs.units = us_unit.into();
            let us_audit = audit_scan(&us_ft);
            assert!(us_audit.crs_warning.is_none());
            assert!(us_audit.mean_density_per_sq_m > us_audit.mean_density_per_sq_unit * 10.0);
            assert!(us_audit.meets_uav_15_spec);
        }

        for unit in ["unknown", "Unknown", "furlongs"] {
            let mut cloud = PointCloud::demo_corridor();
            cloud.crs.units = unit.into();
            let audit = audit_scan(&cloud);
            assert!(
                audit.crs_warning.is_some(),
                "expected crs_warning for unrecognized unit '{}'",
                unit
            );
            // Matches the warning's stated "assumed meters" fallback, and fails closed on spec gates.
            assert!(
                (audit.mean_density_per_sq_m - audit.mean_density_per_sq_unit).abs() < 1e-9,
                "unrecognized unit '{}' should assume 1.0 m",
                unit
            );
            assert!(!audit.meets_uav_15_spec);
            assert!(!audit.meets_mobile_80_spec);
        }
    }
}
