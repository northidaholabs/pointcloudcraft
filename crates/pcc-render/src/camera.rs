use glam::{Mat4, Vec3};

/// Z-up survey-convention orbit/pan/zoom camera.
#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y_rad: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            distance: 55.0,
            yaw: -0.75,
            pitch: 0.55,
            fov_y_rad: 50.0f32.to_radians(),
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
    }

    pub fn focus_on(&mut self, point: [f32; 3], distance: f32) {
        self.target = Vec3::from_array(point);
        self.distance = distance.clamp(2.0, 500.0);
    }

    pub fn set_top_view(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = 1.50;
    }

    pub fn set_front_view(&mut self) {
        self.yaw = -std::f32::consts::FRAC_PI_2;
        self.pitch = 0.08;
    }

    pub fn set_iso_view(&mut self) {
        self.yaw = -0.75;
        self.pitch = 0.52;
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
        (self.eye().to_array(), dir.to_array())
    }

    pub fn orbit(&mut self, delta_x: f32, delta_y: f32) {
        self.yaw -= delta_x * 0.006;
        self.pitch = (self.pitch + delta_y * 0.006).clamp(-1.52, 1.52);
    }

    pub fn pan(&mut self, delta_x: f32, delta_y: f32) {
        let eye = self.eye();
        let forward = (self.target - eye).normalize_or_zero();
        let right = forward.cross(Vec3::Z).normalize_or_zero();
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

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Z);
        // Adaptive near/far keeps Depth32Float precision crisp across close-up and overview zooms.
        let near = (self.distance * 0.005).clamp(0.05, 5.0);
        let far = (self.distance * 40.0).max(5_000.0);
        let proj = Mat4::perspective_rh(self.fov_y_rad, aspect.max(0.1), near, far);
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
}
