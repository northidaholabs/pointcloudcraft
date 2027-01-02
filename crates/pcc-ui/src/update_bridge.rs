use crate::theme;
use crate::PccApp;
use eframe::egui;
use pcc_core::{
    check_for_update_live, current_unix_secs, default_update_prefs_path, detect_winget_install,
    disabled_reason, env_or_mode_disable_reason, load_update_prefs, save_update_prefs,
    visible_update_for_prefs, AvailableUpdate, UpdateCheckContext, UpdateCheckPrefs,
    UpdateDisableReason, WINGET_UPGRADE_CMD,
};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;

const SETTINGS_CHECK_TOOLTIP: &str =
    "Once a day at startup, PointCloudCraft asks GitHub if there's a newer release. No telemetry, and nothing downloads.";
pub(crate) const DEMOS_URL: &str = "https://cad.northidaholabs.com/pointcloudcraft/#demos";
pub(crate) const DEMOS_SECOND_LINE: &str =
    "Try 3 free AI CAD runs on your own file. See the road and forestry demos.";
pub(crate) const DEMOS_BUTTON_LABEL: &str = "Open PointCloudCraft demos";
const SETTINGS_DEMOS_NOTE_LABEL: &str = "Show demos in update notice";
const SETTINGS_DEMOS_NOTE_TOOLTIP: &str =
    "Show a second line and demos button inside the update notice. Off until you turn it on.";

pub(crate) struct UpdateCheckState {
    pub(crate) prefs_path: Option<PathBuf>,
    pub(crate) prefs: UpdateCheckPrefs,
    pub(crate) ctx: UpdateCheckContext,
    pub(crate) is_winget_install: bool,
    pub(crate) started_this_launch: bool,
    pub(crate) dismissed_for_session: bool,
    pub(crate) available_update: Option<AvailableUpdate>,
    pub(crate) check_rx: Option<Receiver<(UpdateCheckPrefs, Option<AvailableUpdate>)>>,
}

impl UpdateCheckState {
    pub(crate) fn from_runtime(offline_flag: bool, screenshot_mode: bool) -> Self {
        let ctx = UpdateCheckContext::from_env(
            env!("CARGO_PKG_VERSION"),
            offline_flag,
            screenshot_mode,
            false,
        );
        let prefs_path = default_update_prefs_path().ok();
        let prefs = prefs_path
            .as_deref()
            .map(load_update_prefs)
            .unwrap_or_default();
        let available_update = if disabled_reason(&ctx, &prefs).is_none() {
            visible_update_for_prefs(&ctx.current_version, &prefs, prefs.cached_latest.as_ref())
        } else {
            None
        };
        Self {
            prefs_path,
            prefs,
            ctx,
            is_winget_install: detect_winget_install(),
            started_this_launch: false,
            dismissed_for_session: false,
            available_update,
            check_rx: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn disabled_for_tests() -> Self {
        Self {
            prefs_path: None,
            prefs: UpdateCheckPrefs::default(),
            ctx: UpdateCheckContext {
                current_version: env!("CARGO_PKG_VERSION").to_string(),
                env_no_update_check: false,
                offline_mode: true,
                headless_mode: true,
            },
            is_winget_install: false,
            started_this_launch: false,
            dismissed_for_session: false,
            available_update: None,
            check_rx: None,
        }
    }

    pub(crate) fn has_bg_work(&self) -> bool {
        self.check_rx.is_some()
    }

    pub(crate) fn visible_update(&self) -> Option<&AvailableUpdate> {
        if self.dismissed_for_session || disabled_reason(&self.ctx, &self.prefs).is_some() {
            return None;
        }
        self.available_update.as_ref()
    }

    fn persist_prefs(&self) {
        if let Some(path) = self.prefs_path.as_deref() {
            drop(save_update_prefs(path, &self.prefs));
        }
    }

    pub(crate) fn dismiss_for_session(&mut self) {
        self.dismissed_for_session = true;
    }

    pub(crate) fn skip_version(&mut self, version: &str) {
        self.prefs.skipped_version = Some(version.to_string());
        self.available_update = visible_update_for_prefs(
            &self.ctx.current_version,
            &self.prefs,
            self.prefs.cached_latest.as_ref(),
        );
        self.persist_prefs();
    }

    pub(crate) fn clear_skipped_version(&mut self) {
        self.prefs.skipped_version = None;
        self.dismissed_for_session = false;
        self.available_update = if disabled_reason(&self.ctx, &self.prefs).is_none() {
            visible_update_for_prefs(
                &self.ctx.current_version,
                &self.prefs,
                self.prefs.cached_latest.as_ref(),
            )
        } else {
            None
        };
        self.persist_prefs();
    }

    pub(crate) fn set_check_for_updates(&mut self, enabled: bool) {
        self.prefs.check_for_updates = enabled;
        if enabled && disabled_reason(&self.ctx, &self.prefs).is_none() {
            self.available_update = visible_update_for_prefs(
                &self.ctx.current_version,
                &self.prefs,
                self.prefs.cached_latest.as_ref(),
            );
        } else {
            self.available_update = None;
        }
        self.persist_prefs();
    }

    pub(crate) fn show_demos_note(&self) -> bool {
        self.prefs.show_demos_note && self.visible_update().is_some()
    }

    pub(crate) fn set_show_demos_note(&mut self, enabled: bool) {
        self.prefs.show_demos_note = enabled;
        self.persist_prefs();
    }
}

impl PccApp {
    /// Start the non-blocking startup update check at most once per launch.
    pub(crate) fn maybe_start_update_check(&mut self, egui_ctx: egui::Context) {
        if self.update_check.started_this_launch {
            return;
        }
        self.update_check.started_this_launch = true;
        if disabled_reason(&self.update_check.ctx, &self.update_check.prefs).is_some() {
            return;
        }
        let ctx_clone = self.update_check.ctx.clone();
        let mut prefs_clone = self.update_check.prefs.clone();
        let prefs_path = self.update_check.prefs_path.clone();
        let (tx, rx) = mpsc::channel();
        self.update_check.check_rx = Some(rx);
        thread::spawn(move || {
            let outcome = check_for_update_live(&ctx_clone, &mut prefs_clone, current_unix_secs());
            if outcome.checked_network {
                if let Some(path) = prefs_path.as_deref() {
                    drop(save_update_prefs(path, &prefs_clone));
                }
            }
            drop(tx.send((prefs_clone, outcome.latest_update)));
            egui_ctx.request_repaint();
        });
    }

    pub(crate) fn poll_update_check(&mut self) {
        let recv = self.update_check.check_rx.as_ref().map(|rx| rx.try_recv());
        match recv {
            Some(Ok((fetched_prefs, _))) => {
                self.update_check.check_rx = None;
                // Preserve user toggles/skips made while the background GET was in flight.
                let user_enabled = self.update_check.prefs.check_for_updates;
                let user_show_demos = self.update_check.prefs.show_demos_note;
                let user_skipped = self.update_check.prefs.skipped_version.clone();
                let user_changed = user_enabled != fetched_prefs.check_for_updates
                    || user_show_demos != fetched_prefs.show_demos_note
                    || user_skipped != fetched_prefs.skipped_version;
                self.update_check.prefs.last_checked_unix_secs =
                    fetched_prefs.last_checked_unix_secs;
                self.update_check.prefs.cached_latest = fetched_prefs.cached_latest;
                if user_changed {
                    self.update_check.persist_prefs();
                }
                self.update_check.available_update = if disabled_reason(
                    &self.update_check.ctx,
                    &self.update_check.prefs,
                )
                .is_none()
                {
                    visible_update_for_prefs(
                        &self.update_check.ctx.current_version,
                        &self.update_check.prefs,
                        self.update_check.prefs.cached_latest.as_ref(),
                    )
                } else {
                    None
                };
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.update_check.check_rx = None;
            }
            Some(Err(TryRecvError::Empty)) | None => {}
        }
    }

    /// Single notice area: expired entitlement, then app update, then model update.
    pub(crate) fn draw_update_banner(&mut self, ctx: &egui::Context) {
        let queue = self.notice_queue();
        let Some(notice) = self.selected_notice(&queue) else {
            // Keep the hourly read of the local model status file going.
            ctx.request_repaint_after(std::time::Duration::from_secs(
                pcc_core::model_update_status::REREAD_INTERVAL_SECS,
            ));
            return;
        };
        let remaining = queue.len().saturating_sub(1);
        if notice != crate::model_update_banner::Notice::App {
            self.draw_model_notice(ctx, notice, remaining);
            return;
        }
        let Some(update) = self.update_check.visible_update().cloned() else {
            return;
        };
        let is_winget = self.update_check.is_winget_install;
        let show_demos = self.update_check.show_demos_note();
        let frame = egui::Frame::NONE
            .fill(theme::CARD_SURFACE)
            .stroke(egui::Stroke::new(1.0_f32, theme::BORDER_CYAN_SOFT))
            .inner_margin(egui::Margin::symmetric(12, 5));

        let mut open_demos = false;
        let mut open_url = false;
        let mut copy_winget = false;
        let mut skip = false;
        let mut dismiss = false;
        let mut next = false;

        egui::TopBottomPanel::top("pcc_update_banner")
            .frame(frame)
            .show(ctx, |ui| {
                if show_demos {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 4.0;
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            ui.label(
                                egui::RichText::new(format!(
                                    "PointCloudCraft v{} is available",
                                    update.version
                                ))
                                .small()
                                .strong()
                                .color(theme::ACCENT_CYAN_HOVER),
                            );
                            if is_winget {
                                ui.label(
                                    egui::RichText::new(format!("WinGet: {WINGET_UPGRADE_CMD}"))
                                        .small()
                                        .monospace()
                                        .color(theme::TEXT_SECONDARY),
                                );
                                if ui.add(theme::pill_button("Copy command", false)).clicked() {
                                    copy_winget = true;
                                }
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing.x = 8.0;
                            ui.label(
                                egui::RichText::new(DEMOS_SECOND_LINE)
                                    .small()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui
                                .add(theme::pill_button(DEMOS_BUTTON_LABEL, false))
                                .clicked()
                            {
                                open_demos = true;
                            }
                            if ui
                                .add(theme::pill_button("Open release page", true))
                                .clicked()
                            {
                                open_url = true;
                            }
                            if ui
                                .add(theme::pill_button("Skip this version", false))
                                .clicked()
                            {
                                skip = true;
                            }
                            if remaining > 0
                                && ui
                                    .add(theme::pill_button(format!("+{remaining} more"), false))
                                    .on_hover_text("Show the next notice")
                                    .clicked()
                            {
                                next = true;
                            }
                            if ui
                                .add(theme::pill_button("Dismiss", false))
                                .on_hover_text("Dismiss for this session")
                                .clicked()
                            {
                                dismiss = true;
                            }
                        });
                    });
                } else {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(
                            egui::RichText::new(format!(
                                "PointCloudCraft v{} is available",
                                update.version
                            ))
                            .small()
                            .strong()
                            .color(theme::ACCENT_CYAN_HOVER),
                        );
                        if is_winget {
                            ui.label(
                                egui::RichText::new(format!("WinGet: {WINGET_UPGRADE_CMD}"))
                                    .small()
                                    .monospace()
                                    .color(theme::TEXT_SECONDARY),
                            );
                            if ui.add(theme::pill_button("Copy command", false)).clicked() {
                                copy_winget = true;
                            }
                        }
                        if ui
                            .add(theme::pill_button("Open release page", true))
                            .clicked()
                        {
                            open_url = true;
                        }
                        if ui
                            .add(theme::pill_button("Skip this version", false))
                            .clicked()
                        {
                            skip = true;
                        }
                        if remaining > 0
                            && ui
                                .add(theme::pill_button(format!("+{remaining} more"), false))
                                .on_hover_text("Show the next notice")
                                .clicked()
                        {
                            next = true;
                        }
                        if ui
                            .add(theme::pill_button("Dismiss", false))
                            .on_hover_text("Dismiss for this session")
                            .clicked()
                        {
                            dismiss = true;
                        }
                    });
                }
            });

        if copy_winget {
            ctx.copy_text(WINGET_UPGRADE_CMD.to_string());
            self.status_msg = "Copied WinGet upgrade command".into();
        }
        if open_demos {
            ctx.open_url(egui::OpenUrl::new_tab(DEMOS_URL));
        }
        if open_url {
            ctx.open_url(egui::OpenUrl::new_tab(&update.release_url));
        }
        if skip {
            self.update_check.skip_version(&update.version);
        } else if dismiss {
            self.update_check.dismiss_for_session();
        }
        if skip || dismiss {
            self.model_update.selected_notice = None;
        } else if next {
            self.rotate_notice(&queue, notice);
        }
        ctx.request_repaint_after(std::time::Duration::from_secs(
            pcc_core::model_update_status::REREAD_INTERVAL_SECS,
        ));
    }

    pub(crate) fn draw_settings_menu(&mut self, ui: &mut egui::Ui) {
        ui.menu_button("Settings", |ui| {
            let forced_off = env_or_mode_disable_reason(&self.update_check.ctx);
            let mut enabled = self.update_check.prefs.check_for_updates;
            let resp = ui
                .add_enabled(
                    forced_off.is_none(),
                    egui::Checkbox::new(&mut enabled, "Check for updates"),
                )
                .on_hover_text(SETTINGS_CHECK_TOOLTIP);
            if forced_off.is_none() && resp.changed() {
                self.update_check.set_check_for_updates(enabled);
                if enabled {
                    self.update_check.started_this_launch = false;
                    self.maybe_start_update_check(ui.ctx().clone());
                }
            }
            let mut show_demos = self.update_check.prefs.show_demos_note;
            let demos_enabled = forced_off.is_none() && enabled;
            let demos_resp = ui
                .add_enabled(
                    demos_enabled,
                    egui::Checkbox::new(&mut show_demos, SETTINGS_DEMOS_NOTE_LABEL),
                )
                .on_hover_text(SETTINGS_DEMOS_NOTE_TOOLTIP);
            if demos_enabled && demos_resp.changed() {
                self.update_check.set_show_demos_note(show_demos);
            }
            if let Some(reason) = forced_off {
                let notice = match reason {
                    UpdateDisableReason::EnvNoUpdateCheck => "Disabled by PCC_NO_UPDATE_CHECK",
                    UpdateDisableReason::OfflineMode | UpdateDisableReason::HeadlessMode => {
                        "Disabled in offline mode"
                    }
                    UpdateDisableReason::SettingsDisabled => "",
                };
                if !notice.is_empty() {
                    ui.label(egui::RichText::new(notice).small().color(theme::TEXT_MUTED));
                }
            }
            if let Some(skipped) = self.update_check.prefs.skipped_version.clone() {
                if ui
                    .button(format!("Clear skipped version (v{skipped})"))
                    .clicked()
                {
                    self.update_check.clear_skipped_version();
                    ui.close_menu();
                }
            }
            ui.separator();
            ui.label(
                egui::RichText::new(format!("PointCloudCraft v{}", env!("CARGO_PKG_VERSION")))
                    .small()
                    .color(theme::TEXT_MUTED),
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_app;

    fn sample_update(version: &str) -> AvailableUpdate {
        AvailableUpdate {
            version: version.to_string(),
            release_url: format!(
                "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v{version}"
            ),
        }
    }

    fn temp_prefs_path(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pcc_update_bridge_{}_{}_{}",
            label,
            std::process::id(),
            current_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("update_check.json")
    }

    #[test]
    fn dismiss_hides_for_session_only_and_skip_persists() {
        let path = temp_prefs_path("dismiss_skip");
        let update = sample_update("9.9.9");
        let mut state = UpdateCheckState {
            prefs_path: Some(path.clone()),
            prefs: UpdateCheckPrefs {
                check_for_updates: true,
                cached_latest: Some(update.clone()),
                ..Default::default()
            },
            ctx: UpdateCheckContext {
                current_version: "1.4.0".to_string(),
                env_no_update_check: false,
                offline_mode: false,
                headless_mode: false,
            },
            is_winget_install: false,
            started_this_launch: true,
            dismissed_for_session: false,
            available_update: Some(update),
            check_rx: None,
        };

        assert_eq!(state.visible_update().unwrap().version, "9.9.9");
        state.dismiss_for_session();
        assert!(state.visible_update().is_none());
        assert_eq!(load_update_prefs(&path).skipped_version, None);

        state.dismissed_for_session = false;
        state.skip_version("9.9.9");
        assert!(state.visible_update().is_none());
        assert_eq!(
            load_update_prefs(&path).skipped_version.as_deref(),
            Some("9.9.9")
        );

        state.clear_skipped_version();
        assert_eq!(state.visible_update().unwrap().version, "9.9.9");
        assert_eq!(load_update_prefs(&path).skipped_version, None);

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn disabling_toggle_hides_and_persists_setting() {
        let path = temp_prefs_path("toggle_off");
        let update = sample_update("9.9.9");
        let mut state = UpdateCheckState {
            prefs_path: Some(path.clone()),
            prefs: UpdateCheckPrefs {
                check_for_updates: true,
                cached_latest: Some(update.clone()),
                ..Default::default()
            },
            ctx: UpdateCheckContext {
                current_version: "1.4.0".to_string(),
                env_no_update_check: false,
                offline_mode: false,
                headless_mode: false,
            },
            is_winget_install: false,
            started_this_launch: true,
            dismissed_for_session: false,
            available_update: Some(update),
            check_rx: None,
        };

        state.set_check_for_updates(false);
        assert!(state.visible_update().is_none());
        assert!(!load_update_prefs(&path).check_for_updates);

        state.set_check_for_updates(true);
        assert_eq!(state.visible_update().unwrap().version, "9.9.9");
        assert!(load_update_prefs(&path).check_for_updates);

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn offline_mode_and_once_per_launch_prevent_spawning_thread() {
        let mut app = test_app(false);
        let egui_ctx = egui::Context::default();
        assert!(app.update_check.ctx.offline_mode);
        app.maybe_start_update_check(egui_ctx.clone());
        assert!(app.update_check.started_this_launch);
        assert!(app.update_check.check_rx.is_none());

        app.update_check.ctx.offline_mode = false;
        app.update_check.ctx.headless_mode = false;
        app.maybe_start_update_check(egui_ctx);
        assert!(app.update_check.check_rx.is_none());
    }

    #[test]
    fn poll_preserves_in_flight_user_toggle_and_skip() {
        let path = temp_prefs_path("poll_race");
        let mut app = test_app(false);
        app.update_check.prefs_path = Some(path.clone());
        app.update_check.ctx = UpdateCheckContext {
            current_version: "1.4.0".to_string(),
            env_no_update_check: false,
            offline_mode: false,
            headless_mode: false,
        };
        app.update_check.prefs.check_for_updates = false;
        app.update_check.prefs.skipped_version = Some("9.9.9".to_string());

        let (tx, rx) = mpsc::channel();
        app.update_check.check_rx = Some(rx);
        let fetched_prefs = UpdateCheckPrefs {
            check_for_updates: true,
            show_demos_note: false,
            last_checked_unix_secs: Some(123_456),
            skipped_version: None,
            cached_latest: Some(sample_update("9.9.9")),
        };
        tx.send((fetched_prefs, Some(sample_update("9.9.9"))))
            .unwrap();

        app.poll_update_check();
        assert!(app.update_check.check_rx.is_none());
        assert!(!app.update_check.prefs.check_for_updates);
        assert_eq!(
            app.update_check.prefs.skipped_version.as_deref(),
            Some("9.9.9")
        );
        assert_eq!(app.update_check.prefs.last_checked_unix_secs, Some(123_456));
        assert!(app.update_check.visible_update().is_none());

        let saved = load_update_prefs(&path);
        assert!(!saved.check_for_updates);
        assert_eq!(saved.skipped_version.as_deref(), Some("9.9.9"));

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn settings_tooltip_uses_plain_writing_critic_copy() {
        assert_eq!(
            SETTINGS_CHECK_TOOLTIP,
            "Once a day at startup, PointCloudCraft asks GitHub if there's a newer release. No telemetry, and nothing downloads."
        );
    }

    #[test]
    fn demos_note_is_opt_in_and_persists() {
        let path = temp_prefs_path("demos_opt_in");
        let update = sample_update("9.9.9");
        let mut state = UpdateCheckState {
            prefs_path: Some(path.clone()),
            prefs: UpdateCheckPrefs {
                check_for_updates: true,
                cached_latest: Some(update.clone()),
                ..Default::default()
            },
            ctx: UpdateCheckContext {
                current_version: "1.4.0".to_string(),
                env_no_update_check: false,
                offline_mode: false,
                headless_mode: false,
            },
            is_winget_install: false,
            started_this_launch: true,
            dismissed_for_session: false,
            available_update: Some(update),
            check_rx: None,
        };

        assert!(!state.prefs.show_demos_note);
        assert!(!state.show_demos_note());

        state.set_show_demos_note(true);
        assert!(state.show_demos_note());
        assert!(load_update_prefs(&path).show_demos_note);

        state.dismiss_for_session();
        assert!(!state.show_demos_note());
        state.dismissed_for_session = false;
        assert!(state.show_demos_note());

        state.set_check_for_updates(false);
        assert!(!state.show_demos_note());
        state.set_check_for_updates(true);
        assert!(state.show_demos_note());

        state.skip_version("9.9.9");
        assert!(!state.show_demos_note());
        state.clear_skipped_version();
        assert!(state.show_demos_note());

        state.set_show_demos_note(false);
        assert!(!state.show_demos_note());
        assert!(!load_update_prefs(&path).show_demos_note);

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn poll_preserves_in_flight_show_demos_toggle() {
        let path = temp_prefs_path("poll_demos");
        let mut app = test_app(false);
        app.update_check.prefs_path = Some(path.clone());
        app.update_check.ctx = UpdateCheckContext {
            current_version: "1.4.0".to_string(),
            env_no_update_check: false,
            offline_mode: false,
            headless_mode: false,
        };
        app.update_check.prefs.check_for_updates = true;
        app.update_check.prefs.show_demos_note = true;

        let (tx, rx) = mpsc::channel();
        app.update_check.check_rx = Some(rx);
        let fetched_prefs = UpdateCheckPrefs {
            check_for_updates: true,
            show_demos_note: false,
            last_checked_unix_secs: Some(654_321),
            skipped_version: None,
            cached_latest: Some(sample_update("9.9.9")),
        };
        tx.send((fetched_prefs, Some(sample_update("9.9.9"))))
            .unwrap();

        app.poll_update_check();
        assert!(app.update_check.prefs.show_demos_note);
        assert!(app.update_check.show_demos_note());
        assert!(load_update_prefs(&path).show_demos_note);

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn update_banner_renders_optional_second_line_and_demos_button_in_order() {
        fn collect(shape: &egui::epaint::Shape, out: &mut Vec<String>) {
            match shape {
                egui::epaint::Shape::Text(t) => out.push(t.galley.job.text.clone()),
                egui::epaint::Shape::Vec(items) => {
                    for item in items {
                        collect(item, out);
                    }
                }
                _ => {}
            }
        }

        fn render_banner_texts(app: &mut PccApp) -> Vec<String> {
            let ctx = egui::Context::default();
            theme::apply_spatial_studio_theme(&ctx);
            let mut texts = Vec::new();
            for _ in 0..2 {
                let input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::pos2(0.0, 0.0),
                        egui::vec2(1440.0, 900.0),
                    )),
                    ..Default::default()
                };
                let out = ctx.run(input, |ctx| app.draw_update_banner(ctx));
                texts.clear();
                for clipped in &out.shapes {
                    collect(&clipped.shape, &mut texts);
                }
            }
            texts
        }

        assert_eq!(
            DEMOS_URL,
            "https://cad.northidaholabs.com/pointcloudcraft/#demos"
        );
        let mut app = test_app(false);
        app.update_check.ctx.offline_mode = false;
        app.update_check.ctx.headless_mode = false;
        app.update_check.prefs.check_for_updates = true;
        app.update_check.available_update = Some(sample_update("9.9.9"));

        let default_texts = render_banner_texts(&mut app);
        assert!(default_texts
            .iter()
            .any(|t| t == "PointCloudCraft v9.9.9 is available"));
        assert!(!default_texts.iter().any(|t| t == DEMOS_SECOND_LINE));
        assert!(!default_texts.iter().any(|t| t == DEMOS_BUTTON_LABEL));
        for btn in ["Open release page", "Skip this version", "Dismiss"] {
            assert!(default_texts.iter().any(|t| t == btn), "missing {btn}");
        }

        app.update_check.prefs.show_demos_note = true;
        let opted_in_texts = render_banner_texts(&mut app);
        assert!(opted_in_texts
            .iter()
            .any(|t| t == "PointCloudCraft v9.9.9 is available"));
        assert!(opted_in_texts.iter().any(|t| t == DEMOS_SECOND_LINE));
        let expected_buttons = [
            DEMOS_BUTTON_LABEL,
            "Open release page",
            "Skip this version",
            "Dismiss",
        ];
        let positions: Vec<usize> = expected_buttons
            .iter()
            .map(|label| {
                opted_in_texts
                    .iter()
                    .position(|t| t == label)
                    .unwrap_or_else(|| panic!("missing button {label:?} in {opted_in_texts:?}"))
            })
            .collect();
        for pair in positions.windows(2) {
            assert!(
                pair[0] < pair[1],
                "buttons out of order: {positions:?} in {opted_in_texts:?}"
            );
        }
    }
}
