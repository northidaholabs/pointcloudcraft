//! Pure-Rust saved camera viewpoints, smooth flythrough spline sampling, and schedule parsing.

use glam::{DVec3, Vec3};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_VIEWPOINT_DURATION_S: f64 = 3.0;
pub const MAX_VIEWPOINTS: usize = 512;

fn default_viewpoint_duration_s() -> f64 {
    DEFAULT_VIEWPOINT_DURATION_S
}

/// A saved camera station stored inside the workspace (`.pcc.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraViewpoint {
    pub id: String,
    pub name: String,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub up: Option<[f32; 3]>,
    pub fov_y_deg: f32,
    #[serde(default)]
    pub orthographic: bool,
    #[serde(default = "default_viewpoint_duration_s")]
    pub duration_s: f64,
}

/// A timestamped camera path keyframe used for real-time playback and offline MP4 export.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraPathKeyframe {
    pub t: f64,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: Option<[f32; 3]>,
    pub fov_y_deg: Option<f32>,
    pub orthographic: Option<bool>,
    pub label: Option<String>,
}

/// Interpolation mode between camera stations during flythrough playback and export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraInterpolation {
    Step,
    Linear,
    #[default]
    Smooth,
}

impl CameraInterpolation {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Linear => "linear",
            Self::Smooth => "smooth",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Step => "Step (hold)",
            Self::Linear => "Linear",
            Self::Smooth => "Smooth (spline)",
        }
    }

    pub fn from_str_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "step" | "hold" | "none" | "discrete" => Some(Self::Step),
            "linear" | "lerp" => Some(Self::Linear),
            "smooth" | "spline" | "catmull_rom" | "catmull-rom" | "cubic" => Some(Self::Smooth),
            _ => None,
        }
    }
}

pub fn validate_camera_pose(
    eye: [f32; 3],
    target: [f32; 3],
    up: Option<[f32; 3]>,
    fov_y_deg: Option<f32>,
) -> std::result::Result<(), String> {
    let e = Vec3::from_array(eye);
    let t = Vec3::from_array(target);
    if !e.is_finite() {
        return Err("camera eye must contain finite coordinates".into());
    }
    if !t.is_finite() {
        return Err("camera target must contain finite coordinates".into());
    }
    let delta = e - t;
    let dist = delta.length();
    if !dist.is_finite() || dist <= 1e-4 {
        return Err("camera eye and target must be separated by more than 1e-4".into());
    }
    let forward = (t - e) / dist;
    if let Some(u_raw) = up {
        let u = Vec3::from_array(u_raw);
        if !u.is_finite() || u.length() <= 1e-5 {
            return Err("camera up vector must be finite and non-zero".into());
        }
        let u_norm = u.normalize();
        if forward.cross(u_norm).length() <= 1e-4 {
            return Err("camera up vector must not be collinear with view direction".into());
        }
    }
    if let Some(deg) = fov_y_deg {
        if !deg.is_finite() || !(1.0..=170.0).contains(&deg) {
            return Err("fov_y_deg must be a finite number in 1.0..=170.0".into());
        }
    }
    Ok(())
}

pub fn validate_viewpoint(vp: &CameraViewpoint) -> std::result::Result<(), String> {
    if vp.id.trim().is_empty() || vp.id.chars().any(char::is_control) {
        return Err("viewpoint id must be non-empty without control characters".into());
    }
    if vp.name.trim().is_empty() || vp.name.chars().any(char::is_control) {
        return Err("viewpoint name must be non-empty without control characters".into());
    }
    if !vp.duration_s.is_finite() || vp.duration_s <= 0.0 || vp.duration_s > 3600.0 {
        return Err("viewpoint duration_s must be in (0.0, 3600.0]".into());
    }
    validate_camera_pose(vp.eye, vp.target, vp.up, Some(vp.fov_y_deg))
}

/// Convert ordered saved viewpoints into a cumulative-time keyframe sequence.
pub fn keyframes_from_viewpoints(
    viewpoints: &[CameraViewpoint],
    loop_path: bool,
) -> std::result::Result<Vec<CameraPathKeyframe>, String> {
    if viewpoints.is_empty() {
        return Err("no saved viewpoints to play".into());
    }
    let mut out = Vec::with_capacity(viewpoints.len() + usize::from(loop_path));
    let mut t = 0.0f64;
    for (i, vp) in viewpoints.iter().enumerate() {
        validate_viewpoint(vp).map_err(|e| format!("viewpoint {}: {e}", vp.id))?;
        out.push(CameraPathKeyframe {
            t,
            eye: vp.eye,
            target: vp.target,
            up: vp.up,
            fov_y_deg: Some(vp.fov_y_deg),
            orthographic: Some(vp.orthographic),
            label: Some(vp.name.clone()),
        });
        if i + 1 < viewpoints.len() {
            t += vp.duration_s;
        }
    }
    if loop_path && viewpoints.len() >= 2 {
        let first = &viewpoints[0];
        let last_dur = viewpoints
            .last()
            .map(|v| v.duration_s)
            .unwrap_or(DEFAULT_VIEWPOINT_DURATION_S);
        t += last_dur;
        out.push(CameraPathKeyframe {
            t,
            eye: first.eye,
            target: first.target,
            up: first.up,
            fov_y_deg: Some(first.fov_y_deg),
            orthographic: Some(first.orthographic),
            label: Some(first.name.clone()),
        });
    }
    Ok(out)
}

/// Assign timestamps to `stations` from an array of positive per-leg durations.
pub fn apply_leg_durations(
    stations: &mut [CameraPathKeyframe],
    durations: &[f64],
) -> std::result::Result<(), String> {
    if stations.is_empty() {
        return Err("camera path must contain at least one station".into());
    }
    if stations.len() == 1 {
        if durations.len() > 1 {
            return Err("too many durations for a single station".into());
        }
        if let Some(&d) = durations.first() {
            if !d.is_finite() || d < 0.0 || d > 3600.0 {
                return Err("durations must be finite numbers in [0.0, 3600.0]".into());
            }
            stations[0].t = 0.0;
        }
        return Ok(());
    }
    let expected_legs = stations.len() - 1;
    if durations.len() != expected_legs && durations.len() != stations.len() {
        return Err(format!(
            "expected {} leg durations (or {} station durations), got {}",
            expected_legs,
            stations.len(),
            durations.len()
        ));
    }
    let mut t = 0.0f64;
    stations[0].t = 0.0;
    for i in 0..expected_legs {
        let d = durations[i];
        if !d.is_finite() || d <= 0.0 || d > 3600.0 {
            return Err(format!(
                "duration {i} must be a finite number in (0.0, 3600.0]"
            ));
        }
        t += d;
        stations[i + 1].t = t;
    }
    Ok(())
}

fn lerp3(a: [f32; 3], b: [f32; 3], alpha: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * alpha,
        a[1] + (b[1] - a[1]) * alpha,
        a[2] + (b[2] - a[2]) * alpha,
    ]
}

fn smoothstep(u: f64) -> f64 {
    let x = u.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn catmull_rom_centripetal_vec3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, u: f32) -> Vec3 {
    let tj = |ti: f32, a: Vec3, b: Vec3| -> f32 {
        let d = a.distance(b);
        if d <= 1e-5 {
            ti + 1e-3
        } else {
            ti + d.sqrt()
        }
    };
    let t0 = 0.0f32;
    let t1 = tj(t0, p0, p1);
    let t2 = tj(t1, p1, p2);
    let t3 = tj(t2, p2, p3);
    let t = t1 + (t2 - t1) * u.clamp(0.0, 1.0);
    let interp = |a: Vec3, b: Vec3, ta: f32, tb: f32| -> Vec3 {
        let denom = tb - ta;
        if denom.abs() <= 1e-6 {
            a
        } else {
            a * ((tb - t) / denom) + b * ((t - ta) / denom)
        }
    };
    let a1 = interp(p0, p1, t0, t1);
    let a2 = interp(p1, p2, t1, t2);
    let a3 = interp(p2, p3, t2, t3);
    let b1 = interp(a1, a2, t0, t2);
    let b2 = interp(a2, a3, t1, t3);
    let c = interp(b1, b2, t1, t2);
    if c.is_finite() {
        c
    } else {
        p1.lerp(p2, u.clamp(0.0, 1.0))
    }
}

fn neighbor_indices(count: usize, idx: usize, loop_playback: bool) -> (usize, usize) {
    let prev = if idx > 0 {
        idx - 1
    } else if loop_playback && count >= 3 {
        count - 2
    } else {
        0
    };
    let next = if idx + 2 < count {
        idx + 2
    } else if loop_playback && count >= 3 {
        1
    } else {
        count - 1
    };
    (prev, next)
}

/// Sample a camera path at `elapsed_s`.
/// Returns `(segment_index, sampled_keyframe, finished)`.
pub fn sample_camera_path(
    keyframes: &[CameraPathKeyframe],
    elapsed_s: f64,
    interpolation: CameraInterpolation,
    loop_playback: bool,
) -> Option<(usize, CameraPathKeyframe, bool)> {
    if keyframes.is_empty() {
        return None;
    }
    let duration = keyframes.last().map(|k| k.t).unwrap_or(0.0);
    let (t_eff, finished) = if keyframes.len() == 1 {
        (0.0, !loop_playback && elapsed_s >= duration)
    } else if loop_playback && duration > 0.0 {
        (elapsed_s.rem_euclid(duration), false)
    } else if elapsed_s >= duration {
        (duration, true)
    } else {
        (elapsed_s.max(0.0), false)
    };
    let mut idx = 0usize;
    for (i, kf) in keyframes.iter().enumerate() {
        if kf.t <= t_eff + 1e-9 {
            idx = i;
        } else {
            break;
        }
    }
    if interpolation == CameraInterpolation::Step || idx + 1 >= keyframes.len() {
        return Some((idx, keyframes[idx].clone(), finished));
    }
    let k0 = &keyframes[idx];
    let k1 = &keyframes[idx + 1];
    let span = k1.t - k0.t;
    if span <= 1e-9 {
        return Some((idx, k0.clone(), finished));
    }
    let u = ((t_eff - k0.t) / span).clamp(0.0, 1.0);
    let (eye, target, attr_alpha) = match interpolation {
        CameraInterpolation::Step => (k0.eye, k0.target, 0.0f32),
        CameraInterpolation::Linear => {
            let a = u as f32;
            (lerp3(k0.eye, k1.eye, a), lerp3(k0.target, k1.target, a), a)
        }
        CameraInterpolation::Smooth => {
            let a = smoothstep(u) as f32;
            if keyframes.len() < 3 {
                (lerp3(k0.eye, k1.eye, a), lerp3(k0.target, k1.target, a), a)
            } else {
                let (prev_i, next_i) = neighbor_indices(keyframes.len(), idx, loop_playback);
                let p1_e = Vec3::from_array(k0.eye);
                let p2_e = Vec3::from_array(k1.eye);
                let p0_e = if idx == 0 && !loop_playback {
                    p1_e * 2.0 - p2_e
                } else {
                    Vec3::from_array(keyframes[prev_i].eye)
                };
                let p3_e = if idx + 2 >= keyframes.len() && !loop_playback {
                    p2_e * 2.0 - p1_e
                } else {
                    Vec3::from_array(keyframes[next_i].eye)
                };
                let p1_t = Vec3::from_array(k0.target);
                let p2_t = Vec3::from_array(k1.target);
                let p0_t = if idx == 0 && !loop_playback {
                    p1_t * 2.0 - p2_t
                } else {
                    Vec3::from_array(keyframes[prev_i].target)
                };
                let p3_t = if idx + 2 >= keyframes.len() && !loop_playback {
                    p2_t * 2.0 - p1_t
                } else {
                    Vec3::from_array(keyframes[next_i].target)
                };
                let mut e = catmull_rom_centripetal_vec3(p0_e, p1_e, p2_e, p3_e, u as f32);
                let mut t = catmull_rom_centripetal_vec3(p0_t, p1_t, p2_t, p3_t, u as f32);
                if (e - t).length() <= 1e-4 {
                    e = p1_e.lerp(p2_e, a);
                    t = p1_t.lerp(p2_t, a);
                }
                (e.to_array(), t.to_array(), a)
            }
        }
    };
    let up = match (k0.up, k1.up) {
        (Some(u0), Some(u1)) => {
            let u_vec = Vec3::from_array(lerp3(u0, u1, attr_alpha));
            let forward = (Vec3::from_array(target) - Vec3::from_array(eye)).normalize_or_zero();
            if u_vec.length() > 1e-5 && forward.cross(u_vec.normalize()).length() > 1e-4 {
                Some(u_vec.normalize().to_array())
            } else {
                k0.up
            }
        }
        (Some(u0), None) => Some(u0),
        (None, Some(u1)) => Some(u1),
        (None, None) => None,
    };
    let fov_y_deg = match (k0.fov_y_deg, k1.fov_y_deg) {
        (Some(f0), Some(f1)) => Some(f0 + (f1 - f0) * attr_alpha),
        (Some(f0), None) => Some(f0),
        (None, Some(f1)) => Some(f1),
        (None, None) => None,
    };
    let kf = CameraPathKeyframe {
        t: t_eff,
        eye,
        target,
        up,
        fov_y_deg,
        orthographic: k0.orthographic.or(k1.orthographic),
        label: k0.label.clone(),
    };
    Some((idx, kf, finished))
}

/// Deterministic frame timestamps spanning `[0.0, duration_s]` at `fps`.
pub fn sample_flythrough_frame_times(duration_s: f64, fps: u32, keyframe_count: usize) -> Vec<f64> {
    if keyframe_count == 0 {
        return Vec::new();
    }
    if keyframe_count == 1 || duration_s <= 0.0 || fps == 0 {
        return vec![0.0];
    }
    let total = ((duration_s * fps as f64).round() as usize).max(2);
    let denom = (total - 1) as f64;
    (0..total)
        .map(|i| (i as f64 / denom) * duration_s)
        .collect()
}

pub fn parse_vec3_f64(
    val: &Value,
    key: &str,
    origin_shift: Option<DVec3>,
) -> std::result::Result<[f32; 3], String> {
    let arr = val
        .as_array()
        .filter(|a| a.len() == 3)
        .ok_or_else(|| format!("Invalid '{key}': expected [x, y, z] array"))?;
    let mut out = [0.0f32; 3];
    for (i, item) in arr.iter().enumerate() {
        let raw = item
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("Invalid '{key}': coordinates must be finite numbers"))?;
        let shifted = match origin_shift {
            Some(o) => raw - o[i],
            None => raw,
        };
        let f = shifted as f32;
        if !f.is_finite() {
            return Err(format!("Invalid '{key}': coordinate overflowed f32"));
        }
        out[i] = f;
    }
    Ok(out)
}

/// Parse a camera schedule from either a JSON array of keyframes/stations or whitespace-delimited
/// rows: `<t_sec> <ex> <ey> <ez> <tx> <ty> <tz> <ux> <uy> <uz> <fov_deg> [label...]`.
pub fn parse_camera_schedule_text(
    text: &str,
    origin_shift: Option<DVec3>,
) -> std::result::Result<Vec<CameraPathKeyframe>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("schedule is empty".into());
    }
    if trimmed.starts_with('[') {
        let arr: Value =
            serde_json::from_str(trimmed).map_err(|e| format!("Invalid schedule JSON: {e}"))?;
        let items = arr
            .as_array()
            .ok_or_else(|| "Schedule JSON must be an array of keyframes".to_string())?;
        let mut out = Vec::with_capacity(items.len());
        for (i, item) in items.iter().enumerate() {
            let obj = item
                .as_object()
                .ok_or_else(|| format!("Invalid keyframe {i}: expected JSON object"))?;
            let t = obj
                .get("t")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
                .ok_or_else(|| format!("Invalid keyframe {i}: expected non-negative finite 't'"))?;
            let eye = parse_vec3_f64(
                obj.get("eye")
                    .ok_or_else(|| format!("Invalid keyframe {i}: missing 'eye'"))?,
                "eye",
                origin_shift,
            )?;
            let target = parse_vec3_f64(
                obj.get("target")
                    .ok_or_else(|| format!("Invalid keyframe {i}: missing 'target'"))?,
                "target",
                origin_shift,
            )?;
            let up = match obj.get("up") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_vec3_f64(v, "up", None)?),
            };
            let fov_y_deg = match obj.get("fov_y_deg").or_else(|| obj.get("fov_deg")) {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let deg = v
                        .as_f64()
                        .filter(|d| d.is_finite() && (1.0..=170.0).contains(d))
                        .ok_or_else(|| {
                            format!("Invalid keyframe {i}: 'fov_y_deg' must be in 1.0..=170.0")
                        })?;
                    Some(deg as f32)
                }
            };
            let orthographic = obj.get("orthographic").and_then(Value::as_bool);
            let label = obj
                .get("label")
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            out.push(CameraPathKeyframe {
                t,
                eye,
                target,
                up,
                fov_y_deg,
                orthographic,
                label,
            });
        }
        return Ok(out);
    }

    let mut out = Vec::new();
    for (line_no, raw) in trimmed.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 11 {
            return Err(format!(
                "schedule line {}: expected at least 11 columns",
                line_no + 1
            ));
        }
        let parse_num = |col: usize| -> std::result::Result<f64, String> {
            cols[col]
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    format!(
                        "schedule line {}: invalid number in col {}",
                        line_no + 1,
                        col + 1
                    )
                })
        };
        let t = parse_num(0)?;
        let shift = origin_shift.unwrap_or(DVec3::ZERO);
        let eye = [
            (parse_num(1)? - shift.x) as f32,
            (parse_num(2)? - shift.y) as f32,
            (parse_num(3)? - shift.z) as f32,
        ];
        let target = [
            (parse_num(4)? - shift.x) as f32,
            (parse_num(5)? - shift.y) as f32,
            (parse_num(6)? - shift.z) as f32,
        ];
        let up = [
            parse_num(7)? as f32,
            parse_num(8)? as f32,
            parse_num(9)? as f32,
        ];
        let fov = parse_num(10)?;
        if !(1.0..=170.0).contains(&fov) {
            return Err(format!(
                "schedule line {}: fov_deg must be in 1.0..=170.0",
                line_no + 1
            ));
        }
        let label = (cols.len() >= 12).then(|| cols[11..].join(" "));
        out.push(CameraPathKeyframe {
            t,
            eye,
            target,
            up: Some(up),
            fov_y_deg: Some(fov as f32),
            orthographic: None,
            label,
        });
    }
    if out.is_empty() {
        return Err("schedule contains no keyframe rows".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vp(id: &str, x: f32, dur: f64) -> CameraViewpoint {
        CameraViewpoint {
            id: id.into(),
            name: format!("Station {id}"),
            eye: [x, -20.0, 10.0],
            target: [x, 0.0, 0.0],
            up: Some([0.0, 0.0, 1.0]),
            fov_y_deg: 50.0,
            orthographic: false,
            duration_s: dur,
        }
    }

    #[test]
    fn viewpoint_timeline_and_smooth_interpolation() {
        let vps = vec![vp("1", 0.0, 2.0), vp("2", 10.0, 3.0), vp("3", 25.0, 4.0)];
        let kfs = keyframes_from_viewpoints(&vps, false).expect("keyframes");
        assert_eq!(kfs.len(), 3);
        assert_eq!(kfs[2].t, 5.0);

        let (_, k0, fin0) =
            sample_camera_path(&kfs, 0.0, CameraInterpolation::Smooth, false).expect("t=0");
        assert!(!fin0);
        assert!((k0.eye[0] - 0.0).abs() < 1e-3);

        let (_, k_mid, _) =
            sample_camera_path(&kfs, 2.0, CameraInterpolation::Smooth, false).expect("t=2");
        assert!((k_mid.eye[0] - 10.0).abs() < 1e-3);

        let (_, k_end, fin_end) =
            sample_camera_path(&kfs, 5.5, CameraInterpolation::Smooth, false).expect("t=5.5");
        assert!(fin_end);
        assert!((k_end.eye[0] - 25.0).abs() < 1e-3);

        let eps = 0.01;
        let (_, before, _) =
            sample_camera_path(&kfs, 2.0 - eps, CameraInterpolation::Smooth, false).expect("b");
        let (_, after, _) =
            sample_camera_path(&kfs, 2.0 + eps, CameraInterpolation::Smooth, false).expect("a");
        let v_left = (k_mid.eye[0] - before.eye[0]) / eps as f32;
        let v_right = (after.eye[0] - k_mid.eye[0]) / eps as f32;
        assert!((v_left - v_right).abs() < 1.5);

        let loop_kfs = keyframes_from_viewpoints(&vps, true).expect("loop kfs");
        assert_eq!(loop_kfs.len(), 4);
        assert_eq!(loop_kfs[3].t, 9.0);
        assert_eq!(loop_kfs[3].eye, vps[0].eye);
    }

    #[test]
    fn durations_and_frame_times() {
        let mut stations = vec![
            CameraPathKeyframe {
                t: 0.0,
                eye: [0.0, -10.0, 5.0],
                target: [0.0, 0.0, 0.0],
                up: None,
                fov_y_deg: Some(50.0),
                orthographic: None,
                label: None,
            },
            CameraPathKeyframe {
                t: 0.0,
                eye: [10.0, -10.0, 5.0],
                target: [10.0, 0.0, 0.0],
                up: None,
                fov_y_deg: Some(60.0),
                orthographic: None,
                label: None,
            },
        ];
        apply_leg_durations(&mut stations, &[2.5]).expect("apply");
        assert_eq!(stations[1].t, 2.5);
        assert!(apply_leg_durations(&mut stations, &[0.0]).is_err());

        let times = sample_flythrough_frame_times(2.0, 30, 2);
        assert_eq!(times.len(), 60);
        assert_eq!(times[0], 0.0);
        assert!((times[59] - 2.0).abs() < 1e-9);
    }
}
