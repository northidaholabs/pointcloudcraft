//! PyO3 Python extension module exposing the canonical Rust [`pcc_features_core`] BEV extractor
//! so Python training/evaluation pipelines share the exact same compiled feature implementation
//! and [`FEATURE_SPEC_HASH`] as `pcc-core`.

use pcc_features_core::{
    build_bev_scene, build_channels_with_intensity_mask, build_tiles,
    detect_continuous_intensity_scene, feature_spec_descriptor as rust_feature_spec_descriptor,
    inspect_intensity_continuity as rust_inspect_intensity_continuity, BevPoint, FEATURE_SPEC_HASH,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Return the canonical lowercase hex SHA-256 `FEATURE_SPEC_HASH`.
#[pyfunction]
fn feature_spec_hash() -> &'static str {
    FEATURE_SPEC_HASH
}

/// Return the canonical human-readable BEV feature specification descriptor.
#[pyfunction]
fn feature_spec_descriptor() -> String {
    rust_feature_spec_descriptor()
}

/// Check whether intensity values are continuous multi-level vs discrete/binary/missing.
#[pyfunction]
fn inspect_intensity_continuity(values: Vec<f64>) -> (bool, usize) {
    rust_inspect_intensity_continuity(&values)
}

/// Build a 10 cm BEV scene, extract per-column feature channels, and partition into 256x256 tiles.
///
/// Releases the Python GIL during voxelization, ground estimation, channel building, and tiling.
#[pyfunction]
#[pyo3(signature = (xs, ys, zs, intensities, rgb=None, include_rgb=true, include_phys=true, include_intensity_mask=false))]
#[allow(clippy::too_many_arguments)]
fn extract_bev_features<'py>(
    py: Python<'py>,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    intensities: Vec<f64>,
    rgb: Option<Vec<[f32; 3]>>,
    include_rgb: bool,
    include_phys: bool,
    include_intensity_mask: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let n = xs.len();
    if ys.len() != n || zs.len() != n || intensities.len() != n {
        return Err(PyValueError::new_err(format!(
            "Input arrays must have equal length (got xs={}, ys={}, zs={}, intensities={})",
            xs.len(),
            ys.len(),
            zs.len(),
            intensities.len()
        )));
    }
    if let Some(ref colors) = rgb {
        if colors.len() != n {
            return Err(PyValueError::new_err(format!(
                "rgb length ({}) must match point count ({n})",
                colors.len()
            )));
        }
    }

    let computed = py
        .allow_threads(|| {
            let mut points = Vec::with_capacity(n);
            for i in 0..n {
                points.push(BevPoint {
                    x: xs[i],
                    y: ys[i],
                    z: zs[i],
                    intensity: intensities[i],
                    rgb: rgb.as_ref().map(|c| c[i]),
                });
            }
            let scene = build_bev_scene(&points, include_rgb)?;
            let (channels, n_channels) = build_channels_with_intensity_mask(
                &scene,
                include_rgb,
                include_phys,
                include_intensity_mask,
            );
            let has_continuous_intensity = detect_continuous_intensity_scene(&scene);
            let tiles = build_tiles(&scene);
            Ok::<_, pcc_features_core::FeaturesError>((
                scene,
                channels,
                n_channels,
                has_continuous_intensity,
                tiles,
            ))
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let (scene, channels, n_channels, has_continuous_intensity, tiles) = computed;

    let out = PyDict::new(py);
    out.set_item("feature_spec_hash", FEATURE_SPEC_HASH)?;
    out.set_item("origin", scene.origin.to_vec())?;
    out.set_item("n_cols", scene.columns.ix.len())?;
    out.set_item("n_channels", n_channels)?;
    out.set_item("channels", channels)?;
    out.set_item("col_ix", &scene.columns.ix)?;
    out.set_item("col_iy", &scene.columns.iy)?;
    out.set_item("col_xyz", &scene.columns.xyz)?;
    out.set_item("col_level", &scene.columns.level)?;
    out.set_item("col_ground", &scene.columns.ground)?;
    out.set_item("has_continuous_intensity", has_continuous_intensity)?;

    let py_tiles = PyList::empty(py);
    for t in &tiles {
        let td = PyDict::new(py);
        td.set_item("tx", t.tx)?;
        td.set_item("ty", t.ty)?;
        let entries: Vec<(u16, u16, u32, bool)> = t
            .entries
            .iter()
            .map(|e| (e.lx, e.ly, e.col_idx, e.is_home))
            .collect();
        td.set_item("entries", entries)?;
        py_tiles.append(td)?;
    }
    out.set_item("tiles", py_tiles)?;
    Ok(out)
}

#[pymodule]
fn pcc_features(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FEATURE_SPEC_HASH", FEATURE_SPEC_HASH)?;
    m.add_function(wrap_pyfunction!(feature_spec_hash, m)?)?;
    m.add_function(wrap_pyfunction!(feature_spec_descriptor, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_intensity_continuity, m)?)?;
    m.add_function(wrap_pyfunction!(extract_bev_features, m)?)?;
    Ok(())
}
