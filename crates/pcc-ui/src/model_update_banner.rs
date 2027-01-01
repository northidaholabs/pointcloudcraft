//! Non-modal banner for nilabs model updates and renewal reminders.
//!
//! Reads `update-status.json` on launch and every hour. No network call.
//! The Update button runs `nilabs update` as a child process.

use crate::PccApp;
use eframe::egui;
use pcc_core::model_update_status::{
    banner_for, now_unix, read_status_file, status_path, BannerModel, ModelUpdateStatus,
    REREAD_INTERVAL_SECS,
};
use std::process::{Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

pub(crate) struct ModelUpdateBannerState {
    pub(crate) status: Option<ModelUpdateStatus>,
    pub(crate) last_read: Option<Instant>,
    pub(crate) dismissed_version: Option<String>,
    pub(crate) update_rx: Option<Receiver<UpdateOutcome>>,
    pub(crate) update_started: Option<Instant>,
    pub(crate) result_text: Option<String>,
    enabled: bool,
    pub(crate) dismissed_renewal: Option<String>,
}

impl Default for ModelUpdateBannerState {
    fn default() -> Self {
        Self {
            status: None,
            last_read: None,
            dismissed_version: None,
            update_rx: None,
            update_started: None,
            result_text: None,
            enabled: true,
            dismissed_renewal: None,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct UpdateOutcome {
    pub(crate) ok: bool,
    pub(crate) text: String,
}

/// Find the nilabs executable: `NILABS_BIN`, then `nilabs` on PATH.
fn nilabs_program() -> std::ffi::OsString {
    std::env::var_os("NILABS_BIN")
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| "nilabs".into())
}

fn run_nilabs_update() -> UpdateOutcome {
    let mut cmd = Command::new(nilabs_program());
    cmd.arg("update")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    match cmd.output() {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let text = summarize_output(&stdout, &stderr, out.status.success());
            UpdateOutcome {
                ok: out.status.success(),
                text,
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => UpdateOutcome {
            ok: false,
            text: "nilabs was not found. Install nilabs or set NILABS_BIN.".into(),
        },
        Err(e) => UpdateOutcome {
            ok: false,
            text: format!("Could not start nilabs update: {e}"),
        },
    }
}

pub(crate) fn summarize_output(stdout: &str, stderr: &str, ok: bool) -> String {
    let lines: Vec<&str> = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .filter(|l| {
            !l.is_empty() && !l.starts_with('{') && !l.starts_with('}') && !l.starts_with('"')
        })
        .collect();
    if let Some(last) = lines.last() {
        return (*last).to_string();
    }
    if ok {
        "Update finished.".into()
    } else {
        "Update failed. The installed model was not changed.".into()
    }
}

impl PccApp {
    pub(crate) fn poll_model_update_status(&mut self) {
        let state = &mut self.model_update;
        if !state.enabled {
            return;
        }
        let due = state
            .last_read
            .map(|t| t.elapsed() >= Duration::from_secs(REREAD_INTERVAL_SECS))
            .unwrap_or(true);
        if due {
            state.status = status_path().and_then(|p| read_status_file(&p));
            state.last_read = Some(Instant::now());
        }
        if let Some(rx) = &state.update_rx {
            if let Ok(outcome) = rx.try_recv() {
                state.update_rx = None;
                state.update_started = None;
                state.result_text = Some(outcome.text);
                if outcome.ok {
                    state.status = status_path().and_then(|p| read_status_file(&p));
                    state.last_read = Some(Instant::now());
                    self.model_update_reload_models();
                }
            }
        }
    }

    fn model_update_reload_models(&mut self) {
        // Re-run model discovery so the newly installed model is picked up.
        self.native_ai.refresh(None);
    }

    fn start_nilabs_update(&mut self) {
        if self.model_update.update_rx.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(run_nilabs_update());
        });
        self.model_update.update_rx = Some(rx);
        self.model_update.update_started = Some(Instant::now());
        self.model_update.result_text = None;
    }

    pub(crate) fn draw_model_update_banner(&mut self, ctx: &egui::Context) {
        if !self.model_update.enabled {
            return;
        }
        let banner: BannerModel = banner_for(
            self.model_update.status.as_ref(),
            self.model_update.dismissed_version.as_deref(),
            now_unix(),
        );
        let running = self.model_update.update_rx.is_some();
        let result = self.model_update.result_text.clone();
        if banner.is_empty() && !running && result.is_none() {
            // Keep the hourly re-read going while the banner is hidden.
            ctx.request_repaint_after(Duration::from_secs(REREAD_INTERVAL_SECS));
            return;
        }
        let mut start_update = false;
        let mut dismiss = false;
        let mut close_result = false;
        let mut open_link: Option<String> = None;
        egui::TopBottomPanel::top("model_update_banner")
            .frame(
                egui::Frame::NONE
                    .fill(egui::Color32::from_rgb(30, 41, 59))
                    .inner_margin(egui::Margin::symmetric(10, 4)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if let Some(label) = banner.update_label() {
                        ui.label(egui::RichText::new(label).strong());
                        if running {
                            ui.spinner();
                            let secs = self
                                .model_update
                                .update_started
                                .map(|t| t.elapsed().as_secs())
                                .unwrap_or(0);
                            ui.label(format!("Updating... {secs}s"));
                        } else if ui.button("Update").clicked() {
                            start_update = true;
                        }
                    } else if running {
                        ui.spinner();
                        ui.label("Updating...");
                    }
                    if let Some(date) = &banner.renewal_date {
                        let text = if banner.renewal_ended {
                            format!("Model updates ended on {date}.")
                        } else {
                            format!("Model updates end on {date}.")
                        };
                        ui.label(text);
                        if let Some(link) = &banner.renew_link {
                            if ui.link("Renew").clicked() {
                                open_link = Some(link.clone());
                            }
                        }
                    }
                    if let Some(text) = &result {
                        ui.label(text);
                        if ui.small_button("OK").clicked() {
                            close_result = true;
                        }
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("Dismiss")
                            .on_hover_text("Hide for this model version")
                            .clicked()
                        {
                            dismiss = true;
                        }
                    });
                });
            });
        if start_update {
            self.start_nilabs_update();
        }
        if let Some(link) = open_link {
            ctx.open_url(egui::OpenUrl::new_tab(link));
        }
        if close_result {
            self.model_update.result_text = None;
        }
        if dismiss {
            self.model_update.dismissed_version = self
                .model_update
                .status
                .as_ref()
                .and_then(|s| s.available_version.clone());
            self.model_update.result_text = None;
            self.model_update.dismissed_renewal = banner.renewal_date.clone();
        }
        if running {
            ctx.request_repaint_after(Duration::from_millis(500));
        } else {
            ctx.request_repaint_after(Duration::from_secs(REREAD_INTERVAL_SECS));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_prefers_last_plain_line() {
        let out =
            "{\n  \"ok\": true\n}\nModel updated to v6.4. The previous version stays on disk.\n";
        assert_eq!(
            summarize_output(out, "", true),
            "Model updated to v6.4. The previous version stays on disk."
        );
        assert_eq!(
            summarize_output("", "", false),
            "Update failed. The installed model was not changed."
        );
    }
}
