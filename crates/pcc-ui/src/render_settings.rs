//! Persistent render settings for benchmarking and fidelity verification:
//! static frame reuse, adaptive SSE LOD, and swapchain present mode.

use crate::PccApp;
use eframe::egui;
use pcc_core::write_file_atomic;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub(crate) const ENV_PRESENT_MODE: &str = "PCC_PRESENT_MODE";
pub(crate) const ENV_FRAME_REUSE: &str = "PCC_FRAME_REUSE";
pub(crate) const ENV_ADAPTIVE_LOD: &str = "PCC_ADAPTIVE_LOD";
pub(crate) const ENV_RENDER_PREFS_PATH: &str = "PCC_RENDER_PREFS_PATH";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PresentModeSetting {
    #[default]
    AutoVsync,
    AutoNoVsync,
    Fifo,
    Mailbox,
    Immediate,
}

impl PresentModeSetting {
    pub(crate) const ALL: [Self; 5] = [
        Self::AutoVsync,
        Self::AutoNoVsync,
        Self::Fifo,
        Self::Mailbox,
        Self::Immediate,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::AutoVsync => "auto_vsync",
            Self::AutoNoVsync => "auto_no_vsync",
            Self::Fifo => "fifo",
            Self::Mailbox => "mailbox",
            Self::Immediate => "immediate",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::AutoVsync => "Auto VSync",
            Self::AutoNoVsync => "Auto No-VSync",
            Self::Fifo => "FIFO (VSync)",
            Self::Mailbox => "Mailbox",
            Self::Immediate => "Immediate (No VSync)",
        }
    }

    pub(crate) fn from_str_loose(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "auto_vsync" | "autovsync" | "vsync" => Some(Self::AutoVsync),
            "auto_no_vsync" | "autonovsync" | "no_vsync" | "novsync" => Some(Self::AutoNoVsync),
            "fifo" => Some(Self::Fifo),
            "mailbox" => Some(Self::Mailbox),
            "immediate" => Some(Self::Immediate),
            _ => None,
        }
    }

    pub(crate) fn to_wgpu(self) -> wgpu::PresentMode {
        match self {
            Self::AutoVsync => wgpu::PresentMode::AutoVsync,
            Self::AutoNoVsync => wgpu::PresentMode::AutoNoVsync,
            Self::Fifo => wgpu::PresentMode::Fifo,
            Self::Mailbox => wgpu::PresentMode::Mailbox,
            Self::Immediate => wgpu::PresentMode::Immediate,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct RenderPrefs {
    pub(crate) present_mode: PresentModeSetting,
}

pub(crate) fn default_render_prefs_path() -> Option<PathBuf> {
    if let Ok(raw) = std::env::var(ENV_RENDER_PREFS_PATH) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("APPDATA").map(|d| {
            PathBuf::from(d)
                .join("PointCloudCraft")
                .join("render_prefs.json")
        })
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
            Some(
                PathBuf::from(xdg)
                    .join("pointcloudcraft")
                    .join("render_prefs.json"),
            )
        } else {
            std::env::var_os("HOME").map(|h| {
                PathBuf::from(h)
                    .join(".config")
                    .join("pointcloudcraft")
                    .join("render_prefs.json")
            })
        }
    }
}

pub(crate) fn load_render_prefs(path: &Path) -> RenderPrefs {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

pub(crate) fn save_render_prefs(path: &Path, prefs: &RenderPrefs) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(prefs).map_err(|e| e.to_string())?;
    write_file_atomic(path, &bytes).map_err(|e| e.to_string())
}

pub(crate) fn resolve_startup_present_mode(
    cli_flag: Option<PresentModeSetting>,
    env_val: Option<&str>,
    prefs: &RenderPrefs,
) -> PresentModeSetting {
    if let Some(mode) = cli_flag {
        return mode;
    }
    if let Some(raw) = env_val {
        if let Some(mode) = PresentModeSetting::from_str_loose(raw) {
            return mode;
        }
    }
    prefs.present_mode
}

pub(crate) fn parse_bool_env(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub(crate) fn resolve_startup_bool(cli_disable: bool, env_key: &str, default_val: bool) -> bool {
    if cli_disable {
        return false;
    }
    if let Ok(raw) = std::env::var(env_key) {
        if let Some(b) = parse_bool_env(&raw) {
            return b;
        }
    }
    default_val
}

pub(crate) struct RenderSettingsState {
    pub(crate) frame_reuse: bool,
    pub(crate) active_present_mode: PresentModeSetting,
    pub(crate) configured_present_mode: PresentModeSetting,
    pub(crate) prefs_path: Option<PathBuf>,
}

impl Default for RenderSettingsState {
    fn default() -> Self {
        Self {
            frame_reuse: true,
            active_present_mode: PresentModeSetting::AutoVsync,
            configured_present_mode: PresentModeSetting::AutoVsync,
            prefs_path: None,
        }
    }
}

pub(crate) struct StartupLaunchConfig {
    pub(crate) initial_path: Option<PathBuf>,
    pub(crate) screenshot_out: Option<PathBuf>,
    pub(crate) offline: bool,
    pub(crate) render_prefs: RenderSettingsState,
    pub(crate) adaptive_lod: bool,
    pub(crate) native_options: eframe::NativeOptions,
}

pub(crate) enum StartupOutcome {
    Launch(Box<StartupLaunchConfig>),
    PrintAndExit(String),
    UsageError(String),
}

pub(crate) fn resolve_startup_launch(
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> StartupOutcome {
    let (initial_path, screenshot_out, offline, present_mode_flag, no_frame_reuse, no_adaptive_lod) =
        match crate::cli_args::parse_args(args) {
            crate::cli_args::CliAction::Launch {
                initial_path,
                screenshot_out,
                offline,
                present_mode,
                no_frame_reuse,
                no_adaptive_lod,
            } => (
                initial_path,
                screenshot_out,
                offline,
                present_mode,
                no_frame_reuse,
                no_adaptive_lod,
            ),
            crate::cli_args::CliAction::PrintAndExit(text) => {
                return StartupOutcome::PrintAndExit(text);
            }
            crate::cli_args::CliAction::UsageError(msg) => {
                return StartupOutcome::UsageError(msg);
            }
        };

    let prefs_path = default_render_prefs_path();
    let saved_prefs = prefs_path
        .as_deref()
        .map(load_render_prefs)
        .unwrap_or_default();
    let env_pm = std::env::var(ENV_PRESENT_MODE).ok();
    let active_pm =
        resolve_startup_present_mode(present_mode_flag, env_pm.as_deref(), &saved_prefs);
    let frame_reuse = resolve_startup_bool(no_frame_reuse, ENV_FRAME_REUSE, true);
    let adaptive_lod = resolve_startup_bool(no_adaptive_lod, ENV_ADAPTIVE_LOD, true);
    let render_prefs = RenderSettingsState::from_startup(active_pm, frame_reuse, prefs_path);
    let native_options = crate::spatial_bridge::build_native_options(active_pm.to_wgpu());
    StartupOutcome::Launch(Box::new(StartupLaunchConfig {
        initial_path,
        screenshot_out,
        offline,
        render_prefs,
        adaptive_lod,
        native_options,
    }))
}

impl RenderSettingsState {
    pub(crate) fn from_startup(
        active_present_mode: PresentModeSetting,
        frame_reuse: bool,
        prefs_path: Option<PathBuf>,
    ) -> Self {
        let configured_present_mode = prefs_path
            .as_deref()
            .map(load_render_prefs)
            .map(|p| p.present_mode)
            .unwrap_or(active_present_mode);
        Self {
            frame_reuse,
            active_present_mode,
            configured_present_mode,
            prefs_path,
        }
    }

    pub(crate) fn set_configured_present_mode(&mut self, mode: PresentModeSetting) {
        self.configured_present_mode = mode;
        if let Some(path) = self.prefs_path.as_deref() {
            drop(save_render_prefs(path, &RenderPrefs { present_mode: mode }));
        }
    }

    pub(crate) fn restart_required(&self) -> bool {
        self.active_present_mode != self.configured_present_mode
    }
}

impl PccApp {
    pub(crate) fn extend_state_with_render_settings(&self, m: &mut serde_json::Map<String, Value>) {
        m.insert("frame_reuse".into(), json!(self.render_prefs.frame_reuse));
        m.insert("adaptive_lod".into(), json!(self.spatial.sse_lod_enabled));
        m.insert("fast_orbit_lod".into(), json!(self.fast_orbit_lod));
        m.insert("compute_raster".into(), json!(self.compute_raster));
        m.insert("drag_res_scale".into(), json!(self.drag_res_scale));
        m.insert(
            "present_mode".into(),
            json!(self.render_prefs.active_present_mode.as_str()),
        );
        m.insert(
            "configured_present_mode".into(),
            json!(self.render_prefs.configured_present_mode.as_str()),
        );
        m.insert(
            "present_mode_restart_required".into(),
            json!(self.render_prefs.restart_required()),
        );
    }

    pub(crate) fn draw_render_settings_section(&mut self, ui: &mut egui::Ui) {
        ui.checkbox(
            &mut self.render_prefs.frame_reuse,
            "Frame reuse (cache static frames)",
        )
        .on_hover_text(
            "Reuse the cached point render when the camera and view settings have not changed",
        );
        if ui
            .checkbox(&mut self.spatial.sse_lod_enabled, "Adaptive SSE LOD")
            .on_hover_text("Use per-chunk screen-space error LOD on spatial chunks")
            .changed()
            && self.spatial.sse_lod_enabled
        {
            self.schedule_spatial_index_build();
        }
        ui.menu_button(
            format!(
                "Present mode: {}",
                self.render_prefs.configured_present_mode.label()
            ),
            |ui| {
                for mode in PresentModeSetting::ALL {
                    let selected = self.render_prefs.configured_present_mode == mode;
                    if ui.selectable_label(selected, mode.label()).clicked() {
                        self.render_prefs.set_configured_present_mode(mode);
                        ui.close_menu();
                    }
                }
            },
        );
        if self.render_prefs.restart_required() {
            ui.label(
                egui::RichText::new("Applies on next launch")
                    .small()
                    .color(crate::theme::TEXT_MUTED),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_mode_parse_and_round_trip() {
        for mode in PresentModeSetting::ALL {
            assert_eq!(
                PresentModeSetting::from_str_loose(mode.as_str()),
                Some(mode)
            );
        }
        assert_eq!(
            PresentModeSetting::from_str_loose("vsync"),
            Some(PresentModeSetting::AutoVsync)
        );
        assert_eq!(
            PresentModeSetting::from_str_loose("no-vsync"),
            Some(PresentModeSetting::AutoNoVsync)
        );
        assert_eq!(PresentModeSetting::from_str_loose("bogus"), None);
        assert_eq!(
            PresentModeSetting::Immediate.to_wgpu(),
            wgpu::PresentMode::Immediate
        );
    }

    #[test]
    fn render_prefs_persist_and_startup_precedence() {
        let dir = std::env::temp_dir().join(format!("pcc_rprefs_{}", std::process::id()));
        drop(std::fs::remove_dir_all(&dir));
        let path = dir.join("render_prefs.json");
        let saved = RenderPrefs {
            present_mode: PresentModeSetting::Mailbox,
        };
        save_render_prefs(&path, &saved).expect("save prefs");
        let loaded = load_render_prefs(&path);
        assert_eq!(loaded, saved);
        drop(std::fs::remove_dir_all(&dir));

        // Precedence: CLI > env > saved prefs > default
        assert_eq!(
            resolve_startup_present_mode(Some(PresentModeSetting::Immediate), Some("fifo"), &saved,),
            PresentModeSetting::Immediate
        );
        assert_eq!(
            resolve_startup_present_mode(None, Some("fifo"), &saved),
            PresentModeSetting::Fifo
        );
        assert_eq!(
            resolve_startup_present_mode(None, Some("invalid"), &saved),
            PresentModeSetting::Mailbox
        );
        assert_eq!(
            resolve_startup_present_mode(None, None, &RenderPrefs::default()),
            PresentModeSetting::AutoVsync
        );
    }
}
