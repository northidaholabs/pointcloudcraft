use crate::profile::two_point_section_alignment;
use crate::PccApp;
use pcc_core::SectionAlignment;
use serde_json::{json, Value};
use std::time::Instant;

impl PccApp {
    pub(crate) fn handle_rpc_profile_section(
        &mut self,
        id: Value,
        params: &Value,
    ) -> Option<Value> {
        let ok = |result: Value| Some(json!({ "jsonrpc": "2.0", "id": id, "result": result }));
        let err = |code: i32, msg: &str| {
            Some(json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": msg } }))
        };
        let is_world = match params.get("coord_space") {
            None | Some(Value::Null) => true,
            Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                "world" => true,
                "local" => false,
                _ => return err(-32602, "Invalid 'coord_space': expected 'world' or 'local'"),
            },
            Some(_) => return err(-32602, "Invalid 'coord_space': expected string"),
        };
        let (ox, oy) = (self.cloud.origin_world.x, self.cloud.origin_world.y);
        let parse_xy = |k: &str| -> std::result::Result<Option<[f32; 2]>, String> {
            match params.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Array(a)) if a.len() == 2 => match (a[0].as_f64(), a[1].as_f64()) {
                    (Some(x), Some(y)) if x.is_finite() && y.is_finite() => {
                        let (lx, ly) = if is_world { (x - ox, y - oy) } else { (x, y) };
                        let (lx32, ly32) = (lx as f32, ly as f32);
                        if !lx32.is_finite() || !ly32.is_finite() {
                            return Err(format!("Invalid '{k}': coordinate overflow"));
                        }
                        Ok(Some([lx32, ly32]))
                    }
                    _ => Err(format!("Invalid '{k}': expected finite [x, y]")),
                },
                Some(_) => Err(format!("Invalid '{k}': expected [x, y] array")),
            }
        };
        let parse_f32 = |k: &str| -> std::result::Result<Option<f32>, String> {
            match params.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_f64()
                    .filter(|n| n.is_finite())
                    .map(|n| Some(n as f32))
                    .ok_or_else(|| format!("Invalid '{k}': expected finite number")),
            }
        };
        let format_active_response = |align: SectionAlignment| -> Value {
            let origin_xy_world = [
                ox + align.origin_xy[0] as f64,
                oy + align.origin_xy[1] as f64,
            ];
            let reported_origin = if is_world {
                json!(origin_xy_world)
            } else {
                json!(align.origin_xy)
            };
            json!({
                "active": true,
                "coord_space": if is_world { "world" } else { "local" },
                "origin_xy_world": origin_xy_world,
                "origin_xy_local": align.origin_xy,
                "alignment": {
                    "origin_xy": reported_origin,
                    "origin_xy_local": align.origin_xy,
                    "origin_xy_world": origin_xy_world,
                    "azimuth_deg": align.azimuth_deg,
                    "station": align.station,
                    "depth": align.depth,
                    "half_width": align.half_width,
                },
                "forward_unit": align.forward_unit(),
                "right_unit": align.right_unit(),
            })
        };
        let reset = match params.get("reset") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return err(-32602, "Invalid 'reset': expected boolean"),
        };
        let (p1, p2, origin_xy) = match (parse_xy("p1"), parse_xy("p2"), parse_xy("origin_xy")) {
            (Ok(p1), Ok(p2), Ok(o)) => (p1, p2, o),
            (Err(m), _, _) | (_, Err(m), _) | (_, _, Err(m)) => return err(-32602, &m),
        };
        let (az, sta, dep, hw) = match (
            parse_f32("azimuth_deg"),
            parse_f32("station"),
            parse_f32("depth"),
            parse_f32("half_width"),
        ) {
            (Ok(a), Ok(s), Ok(d), Ok(h)) => (a, s, d, h),
            (Err(m), _, _, _) | (_, Err(m), _, _) | (_, _, Err(m), _) | (_, _, _, Err(m)) => {
                return err(-32602, &m);
            }
        };
        if reset {
            if p1.is_some()
                || p2.is_some()
                || origin_xy.is_some()
                || az.is_some()
                || sta.is_some()
                || dep.is_some()
                || hw.is_some()
            {
                return err(
                    -32602,
                    "Conflicting params: 'reset: true' with alignment fields",
                );
            }
            self.reset_profile_alignment();
            return ok(json!({ "active": false, "alignment": null, "reset": true }));
        }
        let half_width_null = matches!(params.get("half_width"), Some(Value::Null));
        let has_alignment_fields = p1.is_some()
            || p2.is_some()
            || origin_xy.is_some()
            || az.is_some()
            || sta.is_some()
            || dep.is_some()
            || hw.is_some()
            || (half_width_null && self.section.alignment.is_some());
        if !has_alignment_fields {
            return match self.section.alignment {
                Some(align) => ok(format_active_response(align)),
                None => ok(json!({
                    "active": false,
                    "coord_space": if is_world { "world" } else { "local" },
                    "alignment": Value::Null,
                    "profile_station_x": self.profile_center_x,
                    "profile_depth": self.profile_depth,
                })),
            };
        }
        if p1.is_some() != p2.is_some() {
            return err(-32602, "Invalid params: provide both 'p1' and 'p2'");
        }
        if (p1.is_some() || p2.is_some()) && (az.is_some() || origin_xy.is_some()) {
            return err(
                -32602,
                "Conflicting params: cannot combine 'p1'/'p2' with 'azimuth_deg' or 'origin_xy'",
            );
        }
        let align_res = if let (Some(a), Some(b)) = (p1, p2) {
            let depth = dep.unwrap_or(self.profile_depth);
            two_point_section_alignment(a, b, depth, sta, hw)
        } else {
            let mid_y = (self.cloud.bounds.min_local[1] + self.cloud.bounds.max_local[1]) * 0.5;
            let base = self.section.alignment.unwrap_or(SectionAlignment {
                origin_xy: [self.profile_center_x, mid_y],
                azimuth_deg: 90.0,
                station: 0.0,
                depth: self.profile_depth,
                half_width: None,
            });
            let next_hw = if half_width_null {
                None
            } else {
                hw.or(base.half_width)
            };
            SectionAlignment::new(
                origin_xy.unwrap_or(base.origin_xy),
                az.unwrap_or(base.azimuth_deg),
                sta.unwrap_or(base.station),
                dep.unwrap_or(base.depth),
                next_hw,
            )
        };
        let align = match align_res {
            Ok(a) => a,
            Err(e) => return err(-32602, &e.to_string()),
        };
        self.section.alignment = Some(align);
        self.section.pick_active = false;
        self.section.pick_first_xyz = None;
        self.profile_depth = align.depth;
        self.profile_visited = true;
        self.show_profile = true;
        self.slice.enabled = self.show_slicer;
        self.refresh_lines();
        self.status_msg = format!(
            "Section alignment Az {:.1}° · Sta {:.1}",
            align.azimuth_deg, align.station
        );
        self.agent_toast = Some((self.status_msg.clone(), Instant::now()));
        ok(format_active_response(align))
    }
}
