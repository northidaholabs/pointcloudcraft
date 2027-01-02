use glam::{Mat4, Vec3};

/// Z-up survey-convention orbit/pan/zoom camera.
#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
    pub orthographic: bool,
    pub up_override: Option<Vec3>,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 55.0,
            yaw: -0.75,
            pitch: 0.55,
            fov_y_rad: 50.0f32.to_radians(),
            orthographic: false,
            up_override: None,
        }
    }
}

impl OrbitCamera {
    pub fn fit_bounds(&mut self, min: [f32; 3], max: [f32; 3]) {
        let min_v = Vec3::from_array(min);
        let max_v = Vec3::from_array(max);
        self.target = (min_v + max_v) * 0.5;
        let extent = (max_v - min_v).length().max(5.0);
        self.distance = extent * 0.75;
        self.yaw = -0.75;
        self.pitch = 0.52;
        self.up_override = None;
    }

    pub fn focus_on(&mut self, point: [f32; 3], distance: f32) {
        self.target = Vec3::from_array(point);
        self.distance = distance.clamp(2.0, 500.0);
    }

    pub fn set_top_view(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = 1.50;
        self.up_override = None;
    }

    pub fn set_top_ortho_view(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = std::f32::consts::FRAC_PI_2;
        self.orthographic = true;
        self.up_override = None;
    }

    pub fn toggle_orthographic(&mut self) -> bool {
        self.orthographic = !self.orthographic;
        self.orthographic
    }

    pub fn set_front_view(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = 0.08;
        self.up_override = None;
    }

    pub fn set_iso_view(&mut self) {
        self.yaw = -0.75;
        self.pitch = 0.52;
        self.up_override = None;
    }

    /// Active camera up vector (honors `up_override` when non-collinear with view direction).
    pub fn up(&self) -> Vec3 {
        self.view_up()
    }

    /// Vertical field of view in degrees.
    pub fn fov_y_deg(&self) -> f32 {
        self.fov_y_rad.to_degrees()
    }

    /// Atomically position the camera from arbitrary `(eye, target, up, fov_y_deg, orthographic)`
    /// without resetting session or undo state.
    pub fn set_look_at(
        &mut self,
        eye: [f32; 3],
        target: [f32; 3],
        up: Option<[f32; 3]>,
        fov_y_deg: Option<f32>,
        orthographic: Option<bool>,
    ) -> Result<(), String> {
        if eye.iter().chain(target.iter()).any(|v| !v.is_finite()) {
            return Err("eye and target coordinates must be finite".into());
        }
        let eye_v = Vec3::from_array(eye);
        let target_v = Vec3::from_array(target);
        let offset = eye_v - target_v;
        let dist = offset.length();
        if !dist.is_finite() || dist <= 1e-4 {
            return Err("eye and target must be separated by more than 1e-4".into());
        }
        let forward = (-offset) / dist;
        let validated_up = match up {
            Some(u) => {
                if u.iter().any(|v| !v.is_finite()) {
                    return Err("up vector components must be finite".into());
                }
                let uv = Vec3::from_array(u);
                let ulen = uv.length();
                if !ulen.is_finite() || ulen <= 1e-5 {
                    return Err("up vector must be non-zero".into());
                }
                let u_norm = uv / ulen;
                if forward.cross(u_norm).length() <= 1e-4 {
                    return Err("up vector must not be collinear with view direction".into());
                }
                Some(u_norm)
            }
            None => None,
        };
        let validated_fov_rad = match fov_y_deg {
            Some(deg) => {
                if !deg.is_finite() || !(1.0..=170.0).contains(&deg) {
                    return Err("fov_y_deg must be finite and in 1.0..=170.0".into());
                }
                Some(deg.to_radians())
            }
            None => None,
        };

        self.target = target_v;
        self.distance = dist;
        self.yaw = offset.y.atan2(offset.x);
        self.pitch = (offset.z / dist).clamp(-1.0, 1.0).asin();
        self.up_override = validated_up;
        if let Some(rad) = validated_fov_rad {
            self.fov_y_rad = rad;
        }
        if let Some(ortho) = orthographic {
            self.orthographic = ortho;
        }
        Ok(())
    }

    /// Half-height of the orthographic frustum derived from camera distance and vertical FOV
    /// so toggling perspective <-> orthographic preserves visual framing scale.
    pub fn ortho_half_height(&self) -> f32 {
        (self.distance * (self.fov_y_rad * 0.5).tan()).max(0.5)
    }

    /// Project a 3D local-space point into 2D screen coordinates inside `viewport_size`.
    /// Returns `None` if the point is behind the camera.
    pub fn project_to_viewport(
        &self,
        point: [f32; 3],
        width: f32,
        height: f32,
    ) -> Option<[f32; 2]> {
        let aspect = (width / height.max(1.0)).max(0.1);
        let clip = self.view_proj(aspect) * glam::Vec4::new(point[0], point[1], point[2], 1.0);
        if clip.w <= 0.001 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < 0.0 || ndc.z > 1.0 {
            return None;
        }
        let sx = (ndc.x * 0.5 + 0.5) * width;
        let sy = (0.5 - ndc.y * 0.5) * height;
        Some([sx, sy])
    }

    /// Unproject a 2D viewport pixel `(sx, sy)` into a 3D local-space ray `(origin, unit_dir)`.
    /// In orthographic mode the ray origin is `p_near` (varying per pixel) with parallel direction.
    pub fn screen_ray(&self, sx: f32, sy: f32, width: f32, height: f32) -> ([f32; 3], [f32; 3]) {
        let aspect = (width / height.max(1.0)).max(0.1);
        let ndc_x = (sx / width.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (sy / height.max(1.0)) * 2.0;
        let inv_vp = self.view_proj(aspect).inverse();
        let near_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let p_near = near_h.truncate() / near_h.w.max(1e-6);
        let p_far = far_h.truncate() / far_h.w.max(1e-6);
        let dir = (p_far - p_near).normalize_or_zero();
        let origin = if self.orthographic {
            p_near
        } else {
            self.eye()
        };
        (origin.to_array(), dir.to_array())
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw -= delta_x * 0.006;
        self.pitch = (self.pitch + delta_y * 0.006)
            .clamp(-std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        self.up_override = None;
    }

    fn view_up(&self) -> Vec3 {
        if let Some(u) = self.up_override {
            let forward = (self.target - self.eye()).normalize_or_zero();
            if forward.cross(u).length() > 1e-4 {
                return u;
            }
        }
        if self.pitch.cos().abs() < 1e-4 {
            // At straight-down (+PI/2) or straight-up (-PI/2), derive horizon-aligned screen up
            // from yaw so look_at_rh and pan() stay singularity-free (yaw = -PI/2 -> +Y north).
            let sign = if self.pitch >= 0.0 { -1.0 } else { 1.0 };
            Vec3::new(sign * self.yaw.cos(), sign * self.yaw.sin(), 0.0).normalize_or(Vec3::Y)
        } else {
            Vec3::Z
        }
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        let world_up = self.view_up();
        let right = forward.cross(world_up).normalize_or_zero();
        let up = right.cross(forward).normalize_or_zero();
        let scale = self.distance * 0.0015;
        self.target += (-right * delta_x + up * delta_y) * scale;
    }

    pub fn zoom(&mut self, scroll_delta: f32) {
        let factor = (1.0 - scroll_delta * 0.0015).clamp(0.75, 1.35);
        self.distance = (self.distance * factor).clamp(1.0, 20_000.0);
    }

    pub fn eye(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.cos(),
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
        );
        self.target + offset
    }

    pub fn ortho_depth_range(&self) -> f32 {
        2.0 * (self.distance * 20.0).max(2_500.0)
    }

    pub fn ortho_edl_scale(&self) -> f32 {
        if self.orthographic {
            // Scale linear ortho depth diffs to match world-space contrast regardless of depth span.
            (self.ortho_depth_range() / self.ortho_half_height().max(1.0)).clamp(1.0, 2000.0)
        } else {
            0.0
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(0.1);
        let view = Mat4::look_at_rh(self.eye(), self.target, self.view_up());
        let proj = if self.orthographic {
            let half_h = self.ortho_half_height();
            let half_w = half_h * aspect;
            // Generous symmetric depth range around target keeps tall poles/hills unclipped.
            let half_depth = self.ortho_depth_range() * 0.5;
            Mat4::orthographic_rh(
                -half_w,
                half_w,
                -half_h,
                half_h,
                self.distance - half_depth,
                self.distance + half_depth,
            )
        } else {
            // Adaptive near/far keeps Depth32Float precision crisp across close-up and overview zooms.
            let near = (self.distance * 0.005).clamp(0.05, 5.0);
            let far = (self.distance * 40.0).max(5_000.0);
            Mat4::perspective_rh(self.fov_y_rad, aspect, near, far)
        };
        proj * view
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_fit_and_focus_produce_finite_matrix() {
        let mut cam = OrbitCamera::default();
        cam.fit_bounds([-40.0, -13.5, 0.0], [40.0, 13.5, 7.5]);
        assert!(cam.distance > 10.0);
        cam.focus_on([10.0, 6.8, 1.5], 14.0);
        assert_eq!(cam.target, Vec3::new(10.0, 6.8, 1.5));
        let vp = cam.view_proj(16.0 / 9.0);
        assert!(vp.is_finite());

        // Camera target should project right to the center of the viewport.
        let center = cam
            .project_to_viewport([10.0, 6.8, 1.5], 1000.0, 500.0)
            .unwrap();
        assert!((center[0] - 500.0).abs() < 1.0);
        assert!((center[1] - 250.0).abs() < 1.0);

        // Unprojecting the center pixel must produce a ray pointing directly at `cam.target`.
        let (orig, dir) = cam.screen_ray(500.0, 250.0, 1000.0, 500.0);
        let expected_dir = (cam.target - Vec3::from_array(orig)).normalize();
        assert!(Vec3::from_array(dir).dot(expected_dir) > 0.9999);
    }

    #[test]
    fn top_ortho_projects_vertical_pole_without_tilt() {
        let mut cam = OrbitCamera {
            target: Vec3::ZERO,
            distance: 40.0,
            ..Default::default()
        };
        cam.set_top_ortho_view();
        assert!(cam.orthographic);

        let base = cam
            .project_to_viewport([10.0, 6.8, 0.0], 1200.0, 800.0)
            .unwrap();
        let top = cam
            .project_to_viewport([10.0, 6.8, 7.5], 1200.0, 800.0)
            .unwrap();
        assert!(
            (base[0] - top[0]).abs() < 0.01 && (base[1] - top[1]).abs() < 0.01,
            "ortho pole base {:?} and top {:?} must align vertically",
            base,
            top
        );

        let world_lean = 7.5 * (std::f32::consts::FRAC_PI_2 - cam.pitch).tan().abs();
        assert!(world_lean < 1e-4);

        // Panning in straight-down Top Ortho must shift target cleanly in XY without NaN.
        let t0 = cam.target;
        cam.pan(100.0, -50.0);
        assert!(cam.target.is_finite());
        assert!((cam.target - t0).length() > 1.0);
        assert!((cam.target.z - t0.z).abs() < 1e-4);
    }

    #[test]
    fn ortho_screen_ray_is_parallel_and_hits_off_center_world_point() {
        let mut cam = OrbitCamera {
            target: Vec3::ZERO,
            distance: 30.0,
            ..Default::default()
        };
        cam.set_top_ortho_view();

        let p_world = [12.0, -4.5, 1.2];
        let sp = cam.project_to_viewport(p_world, 1000.0, 800.0).unwrap();
        let (o_center, d_center) = cam.screen_ray(500.0, 400.0, 1000.0, 800.0);
        let (o_off, d_off) = cam.screen_ray(sp[0], sp[1], 1000.0, 800.0);

        // Parallel directions and distinct pixel-shifted ray origins.
        assert!(Vec3::from_array(d_center).dot(Vec3::from_array(d_off)) > 0.99999);
        assert!(
            (Vec3::from_array(o_off) - Vec3::from_array(o_center)).length() > 5.0,
            "ortho ray origin must shift per pixel"
        );

        // Distance from the off-center ray to `p_world` must be near zero.
        let to_p = Vec3::from_array(p_world) - Vec3::from_array(o_off);
        let d_v = Vec3::from_array(d_off);
        let closest = Vec3::from_array(o_off) + d_v * to_p.dot(d_v);
        assert!((closest - Vec3::from_array(p_world)).length() < 0.02);
    }

    #[test]
    fn ortho_toggle_pan_and_zoom_stay_finite() {
        let mut cam = OrbitCamera::default();
        assert!(!cam.orthographic);
        assert!(cam.toggle_orthographic());
        let h0 = cam.ortho_half_height();
        let expected_h0 = (cam.distance * (cam.fov_y_rad * 0.5).tan()).max(0.5);
        assert!((h0 - expected_h0).abs() < 1e-5);
        cam.zoom(100.0);
        let h1 = cam.ortho_half_height();
        assert!(h1 < h0 && h1.is_finite());
        assert!((cam.distance - 55.0 * (1.0 - 100.0 * 0.0015)).abs() < 1e-4);

        let t0 = cam.target;
        cam.pan(80.0, -40.0);
        assert!((cam.target - t0).length() > 0.5 && cam.target.is_finite());
        assert!(!cam.toggle_orthographic());
    }

    #[test]
    fn top_ortho_orientation_pan_direction_orbit_and_bottom_view() {
        let mut cam = OrbitCamera {
            target: Vec3::ZERO,
            distance: 40.0,
            ..Default::default()
        };
        cam.set_top_ortho_view();
        // North (+Y) must project above South (-Y), East (+X) right of West (-X).
        let north = cam
            .project_to_viewport([0.0, 10.0, 0.0], 800.0, 600.0)
            .unwrap();
        let south = cam
            .project_to_viewport([0.0, -10.0, 0.0], 800.0, 600.0)
            .unwrap();
        let east = cam
            .project_to_viewport([10.0, 0.0, 0.0], 800.0, 600.0)
            .unwrap();
        let west = cam
            .project_to_viewport([-10.0, 0.0, 0.0], 800.0, 600.0)
            .unwrap();
        assert!(
            north[1] < south[1],
            "north {:?} must be above south {:?}",
            north,
            south
        );
        assert!(
            east[0] > west[0],
            "east {:?} must be right of west {:?}",
            east,
            west
        );

        // Dragging right (delta_x > 0) pans scene right -> camera target shifts left (-X).
        cam.pan(100.0, 0.0);
        assert!(cam.target.x < -1.0 && cam.target.y.abs() < 1e-4);
        // Dragging down (delta_y > 0) pans scene down -> camera target shifts north (+Y).
        cam.pan(0.0, 100.0);
        assert!(cam.target.y > 1.0);

        // Bottom-looking singularity (-PI/2) must also stay finite and pan cleanly.
        cam.target = Vec3::ZERO;
        cam.orbit(0.0, -10_000.0);
        assert!((cam.pitch + std::f32::consts::FRAC_PI_2).abs() < 1e-5);
        assert!(cam.view_proj(1.5).is_finite());
        let t_before = cam.target;
        cam.pan(50.0, 50.0);
        assert!(cam.target.is_finite() && (cam.target - t_before).length() > 0.5);

        // Points behind near plane in perspective are clipped.
        cam.orthographic = false;
        cam.set_front_view();
        cam.target = Vec3::ZERO;
        cam.distance = 20.0;
        assert!(cam
            .project_to_viewport([0.0, -40.0, 0.0], 800.0, 600.0)
            .is_none());
    }

    #[test]
    fn set_look_at_round_trips_eye_target_up_fov_and_rejects_invalid() {
        let mut cam = OrbitCamera::default();
        let eye = [12.5, -24.0, 18.0];
        let target = [2.0, 3.0, 4.0];
        let up = [0.2, 0.1, 1.0];
        cam.set_look_at(eye, target, Some(up), Some(62.5), Some(false))
            .unwrap();
        assert!((cam.eye() - Vec3::from_array(eye)).length() < 1e-3);
        assert!((cam.target - Vec3::from_array(target)).length() < 1e-5);
        assert!((cam.up() - Vec3::from_array(up).normalize()).length() < 1e-5);
        assert!((cam.fov_y_deg() - 62.5).abs() < 1e-3);
        assert!(!cam.orthographic);
        assert!(cam.view_proj(16.0 / 9.0).is_finite());

        // Invalid inputs must not mutate existing camera state.
        let prev_eye = cam.eye();
        let prev_target = cam.target;
        let prev_up = cam.up();
        let prev_fov = cam.fov_y_deg();
        assert!(cam.set_look_at(target, target, None, None, None).is_err());
        assert!(cam
            .set_look_at([f32::NAN, 0.0, 0.0], target, None, None, None)
            .is_err());
        assert!(cam
            .set_look_at(eye, target, Some([0.0, 0.0, 0.0]), None, None)
            .is_err());
        assert!(cam
            .set_look_at(
                eye,
                target,
                Some([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]),
                None,
                None
            )
            .is_err());
        assert!(cam.set_look_at(eye, target, None, Some(0.5), None).is_err());
        assert!(cam
            .set_look_at(eye, target, None, Some(175.0), None)
            .is_err());
        assert!((cam.eye() - prev_eye).length() < 1e-5);
        assert!((cam.target - prev_target).length() < 1e-5);
        assert!((cam.up() - prev_up).length() < 1e-5);
        assert!((cam.fov_y_deg() - prev_fov).abs() < 1e-4);

        // Orbiting clears up_override back to Z-up convention.
        cam.orbit(10.0, 0.0);
        assert!(cam.up_override.is_none());
    }
}
