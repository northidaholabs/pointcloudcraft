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
    pub(crate) selected_notice: Option<Notice>,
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
            selected_notice: None,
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

    fn current_banner(&self) -> BannerModel {
        let mut banner = banner_for(
            self.model_update.status.as_ref(),
            self.model_update.dismissed_version.as_deref(),
            now_unix(),
        );
        if banner.renewal_date.is_some()
            && banner.renewal_date == self.model_update.dismissed_renewal
        {
            banner.renewal_date = None;
            banner.renew_link = None;
        }
        if self
            .model_update
            .status
            .as_ref()
            .and_then(|s| s.local_entitled)
            == Some(false)
        {
            // An expired entitlement gets the renewal notice, not an Update button.
            banner.new_version = None;
        }
        banner
    }

    pub(crate) fn notice_queue(&self) -> Vec<Notice> {
        let banner = self.current_banner();
        let expired_entitlement = self
            .model_update
            .status
            .as_ref()
            .and_then(|s| s.local_entitled)
            == Some(false);
        notice_queue(
            self.update_check.visible_update().is_some(),
            &banner,
            expired_entitlement,
            self.model_update.update_rx.is_some() || self.model_update.result_text.is_some(),
        )
    }

    pub(crate) fn selected_notice(&self, queue: &[Notice]) -> Option<Notice> {
        self.model_update
            .selected_notice
            .filter(|n| queue.contains(n))
            .or_else(|| queue.first().copied())
    }

    pub(crate) fn rotate_notice(&mut self, queue: &[Notice], current: Notice) {
        self.model_update.selected_notice = next_notice(queue, current);
    }

    fn dismiss_notice(&mut self, notice: Notice) {
        let banner = self.current_banner();
        match notice {
            Notice::Expired | Notice::Renewal => {
                self.model_update.dismissed_renewal = banner.renewal_date.clone();
            }
            Notice::Model => {
                if banner.new_version.is_some() {
                    self.model_update.dismissed_version = banner.new_version.clone();
                }
                self.model_update.result_text = None;
            }
            Notice::App => {}
        }
        self.model_update.selected_notice = None;
    }

    pub(crate) fn draw_model_notice(
        &mut self,
        ctx: &egui::Context,
        notice: Notice,
        remaining: usize,
    ) {
        let banner = self.current_banner();
        let running = self.model_update.update_rx.is_some();
        let result = self.model_update.result_text.clone();
        let mut start_update = false;
        let mut dismiss = false;
        let mut close_result = false;
        let mut next = false;
        let mut open_link: Option<String> = None;
        egui::TopBottomPanel::top("pcc_update_banner")
            .frame(
                egui::Frame::NONE
                    .fill(crate::theme::CARD_SURFACE)
                    .stroke(egui::Stroke::new(1.0_f32, crate::theme::BORDER_CYAN_SOFT))
                    .inner_margin(egui::Margin::symmetric(12, 5)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if notice == Notice::Model {
                        if let Some(label) = banner.update_label() {
                            ui.label(
                                egui::RichText::new(label)
                                    .small()
                                    .strong()
                                    .color(crate::theme::ACCENT_CYAN_HOVER),
                            );
                            if !running
                                && ui.add(crate::theme::pill_button("Update", true)).clicked()
                            {
                                start_update = true;
                            }
                        }
                        if running {
                            ui.spinner();
                            let secs = self
                                .model_update
                                .update_started
                                .map(|t| t.elapsed().as_secs())
                                .unwrap_or(0);
                            ui.label(egui::RichText::new(format!("Updating... {secs}s")).small());
                        }
                        if let Some(text) = &result {
                            ui.label(egui::RichText::new(text).small());
                            if ui.add(crate::theme::pill_button("OK", false)).clicked() {
                                close_result = true;
                            }
                        }
                    } else if let Some(date) = &banner.renewal_date {
                        let text = if banner.renewal_ended {
                            format!("Model updates ended on {date}.")
                        } else {
                            format!("Model updates end on {date}.")
                        };
                        ui.label(
                            egui::RichText::new(text)
                                .small()
                                .strong()
                                .color(crate::theme::ACCENT_CYAN_HOVER),
                        );
                        if let Some(link) = &banner.renew_link {
                            if ui.add(crate::theme::pill_button("Renew", true)).clicked() {
                                open_link = Some(link.clone());
                            }
                        }
                    }
                    if remaining > 0
                        && ui
                            .add(crate::theme::pill_button(
                                format!("+{remaining} more"),
                                false,
                            ))
                            .on_hover_text("Show the next notice")
                            .clicked()
                    {
                        next = true;
                    }
                    if !(notice == Notice::Model && running) {
                        let hint = if notice == Notice::Model {
                            "Hide for this model version"
                        } else {
                            "Hide this renewal reminder"
                        };
                        if ui
                            .add(crate::theme::pill_button("Dismiss", false))
                            .on_hover_text(hint)
                            .clicked()
                        {
                            dismiss = true;
                        }
                    }
                });
            });
        if start_update {
            self.start_nilabs_update();
            self.model_update.selected_notice = Some(Notice::Model);
        }
        if let Some(link) = open_link {
            ctx.open_url(egui::OpenUrl::new_tab(link));
        }
        if close_result {
            self.model_update.result_text = None;
            self.model_update.selected_notice = None;
        }
        if dismiss {
            self.dismiss_notice(notice);
        } else if next {
            let queue = self.notice_queue();
            self.rotate_notice(&queue, notice);
        }
        if running {
            ctx.request_repaint_after(Duration::from_millis(500));
        } else {
            ctx.request_repaint_after(Duration::from_secs(REREAD_INTERVAL_SECS));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Notice {
    Expired,
    App,
    Model,
    Renewal,
}

/// Order: expired entitlement, app update, model update, then an upcoming renewal.
pub(crate) fn notice_queue(
    app_update: bool,
    banner: &BannerModel,
    expired_entitlement: bool,
    model_activity: bool,
) -> Vec<Notice> {
    let mut queue = Vec::new();
    let renewal = banner.renewal_date.is_some();
    let expired = renewal && (banner.renewal_ended || expired_entitlement);
    if expired {
        queue.push(Notice::Expired);
    }
    if app_update {
        queue.push(Notice::App);
    }
    if banner.new_version.is_some() || model_activity {
        queue.push(Notice::Model);
    }
    if renewal && !expired {
        queue.push(Notice::Renewal);
    }
    queue
}

fn next_notice(queue: &[Notice], current: Notice) -> Option<Notice> {
    if queue.is_empty() {
        return None;
    }
    match queue.iter().position(|n| *n == current) {
        Some(i) => Some(queue[(i + 1) % queue.len()]),
        None => queue.first().copied(),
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
    fn banner(update: bool, renewal: bool, ended: bool) -> BannerModel {
        BannerModel {
            new_version: update.then(|| "v6.4".to_string()),
            renewal_date: renewal.then(|| "2027-01-20".to_string()),
            renewal_ended: ended,
            renew_link: None,
        }
    }

    #[test]
    fn notices_follow_priority_order() {
        assert_eq!(
            notice_queue(true, &banner(true, true, true), true, false),
            vec![Notice::Expired, Notice::App, Notice::Model]
        );
        assert_eq!(
            notice_queue(true, &banner(true, true, false), false, false),
            vec![Notice::App, Notice::Model, Notice::Renewal]
        );
        assert!(notice_queue(false, &BannerModel::default(), false, false).is_empty());
    }

    #[test]
    fn more_button_rotates_through_notices() {
        let q = vec![Notice::Expired, Notice::App, Notice::Model];
        assert_eq!(next_notice(&q, Notice::Expired), Some(Notice::App));
        assert_eq!(next_notice(&q, Notice::App), Some(Notice::Model));
        assert_eq!(next_notice(&q, Notice::Model), Some(Notice::Expired));
        assert_eq!(next_notice(&[], Notice::App), None);
    }

    #[test]
    fn expired_entitlement_without_past_date_has_first_priority() {
        assert_eq!(
            notice_queue(true, &banner(false, true, false), true, false),
            vec![Notice::Expired, Notice::App]
        );
    }
    #[test]
    fn dismissing_each_notice_reveals_the_next_one() {
        let mut app = crate::test_app(false);
        app.model_update.status = Some(ModelUpdateStatus {
            local_expires_at: Some("2020-01-01T00:00:00Z".into()),
            available_version: Some("v6.4".into()),
            update_available: true,
            ..Default::default()
        });
        app.update_check.ctx.offline_mode = false;
        app.update_check.ctx.headless_mode = false;
        app.update_check.prefs.check_for_updates = true;
        app.update_check.available_update = Some(pcc_core::AvailableUpdate {
            version: "9.9.9".into(),
            release_url: "https://example.com/release".into(),
        });

        let q = app.notice_queue();
        assert_eq!(q, vec![Notice::Expired, Notice::App, Notice::Model]);
        assert_eq!(app.selected_notice(&q), Some(Notice::Expired));

        app.dismiss_notice(Notice::Expired);
        let q = app.notice_queue();
        assert_eq!(app.selected_notice(&q), Some(Notice::App));

        app.update_check.dismiss_for_session();
        let q = app.notice_queue();
        assert_eq!(q, vec![Notice::Model]);

        app.dismiss_notice(Notice::Model);
        assert!(app.notice_queue().is_empty());

        if let Some(status) = app.model_update.status.as_mut() {
            status.available_version = Some("v6.5".into());
        }
        assert_eq!(app.notice_queue(), vec![Notice::Model]);
    }

    #[test]
    fn renew_button_hidden_without_payment_link() {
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

        // Civil date from days since 1970-01-01.
        fn date_from_days(days: i64) -> String {
            let z = days + 719_468;
            let era = z.div_euclid(146_097);
            let doe = z.rem_euclid(146_097);
            let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
            let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
            let mp = (5 * doy + 2) / 153;
            let d = doy - (153 * mp + 2) / 5 + 1;
            let m = if mp < 10 { mp + 3 } else { mp - 9 };
            let y = yoe + era * 400 + i64::from(m <= 2);
            format!("{y:04}-{m:02}-{d:02}")
        }

        let mut app = crate::test_app(false);
        let today = now_unix().div_euclid(86_400);
        let cases = [
            (
                date_from_days(today + 10),
                Notice::Renewal,
                "Model updates end on",
            ),
            (
                "2020-01-01".to_string(),
                Notice::Expired,
                "Model updates ended on",
            ),
        ];
        for (date, notice, label) in cases {
            for extra in [
                "",
                r#","payment_link":null"#,
                r#","payment_link":"""#,
                r#","payment_link":"https://northidaholabs.com/pay/local""#,
            ] {
                let json = format!(r#"{{"local_expires_at":"{date}"{extra}}}"#);
                app.model_update.status =
                    Some(pcc_core::model_update_status::parse_status(&json).expect("status"));
                assert!(app.notice_queue().contains(&notice));

                let ctx = egui::Context::default();
                crate::theme::apply_spatial_studio_theme(&ctx);
                let mut texts = Vec::new();
                for _ in 0..2 {
                    let input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::pos2(0.0, 0.0),
                            egui::vec2(1440.0, 900.0),
                        )),
                        ..Default::default()
                    };
                    let out = ctx.run(input, |ctx| app.draw_model_notice(ctx, notice, 0));
                    texts.clear();
                    for clipped in &out.shapes {
                        collect(&clipped.shape, &mut texts);
                    }
                }
                let expected = format!("{label} {date}.");
                assert!(
                    texts.contains(&expected),
                    "renewal date missing for {json}: {texts:?}"
                );
                assert_eq!(
                    texts.iter().any(|t| t == "Renew"),
                    extra.contains("https://"),
                    "unexpected Renew button visibility for {json}: {texts:?}"
                );
            }
        }
    }
}
