//! Model update status written by `nilabs update --check`.
//!
//! PointCloudCraft only reads `update-status.json` from the nilabs config
//! directory. It makes no network call to learn about model updates.

use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const STATUS_FILENAME: &str = "update-status.json";
pub const RENEWAL_NOTICE_DAYS: i64 = 30;
pub const REREAD_INTERVAL_SECS: u64 = 60 * 60;
const MAX_STATUS_BYTES: u64 = 64 * 1024;

/// Subset of `nilabs-update-status/v1` that the banner uses.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct ModelUpdateStatus {
    #[serde(default)]
    pub current_version: Option<String>,
    #[serde(default)]
    pub available_version: Option<String>,
    #[serde(default)]
    pub update_available: bool,
    #[serde(default)]
    pub local_entitled: Option<bool>,
    #[serde(default)]
    pub local_expires_at: Option<String>,
    #[serde(default)]
    pub checked_at: Option<String>,
    #[serde(default)]
    pub payment_link: Option<String>,
}

/// What the banner shows. `None` fields mean that part is hidden.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BannerModel {
    pub new_version: Option<String>,
    pub renewal_date: Option<String>,
    pub renewal_ended: bool,
    pub renew_link: Option<String>,
}

impl BannerModel {
    pub fn is_empty(&self) -> bool {
        self.new_version.is_none() && self.renewal_date.is_none()
    }

    pub fn update_label(&self) -> Option<String> {
        self.new_version
            .as_ref()
            .map(|v| format!("New model available ({v})."))
    }
}

/// Directory nilabs uses for `config.json` and `update-status.json`.
/// Mirrors nilabs `default_config_path`: `NILABS_CONFIG` names the config file,
/// else `$XDG_CONFIG_HOME/nilabs`, else `~/.config/nilabs` on every platform.
pub fn nilabs_config_dir() -> Option<PathBuf> {
    if let Some(cfg) = std::env::var_os("NILABS_CONFIG") {
        if !cfg.is_empty() {
            let p = PathBuf::from(cfg);
            if let Some(parent) = p.parent() {
                return Some(parent.to_path_buf());
            }
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("nilabs"));
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())?;
    Some(PathBuf::from(home).join(".config").join("nilabs"))
}

pub fn status_path() -> Option<PathBuf> {
    nilabs_config_dir().map(|d| d.join(STATUS_FILENAME))
}

/// Parse status JSON. Returns `None` for invalid JSON or a non-object.
pub fn parse_status(text: &str) -> Option<ModelUpdateStatus> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    if !value.is_object() {
        return None;
    }
    serde_json::from_value(value).ok()
}

/// Read the status file. Missing, oversized, or unreadable files give `None`.
pub fn read_status_file(path: &Path) -> Option<ModelUpdateStatus> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() > MAX_STATUS_BYTES {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    parse_status(&text)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Parse `YYYY-MM-DD` or ISO 8601 `YYYY-MM-DDTHH:MM:SS` with `Z` or `+HH:MM` offset.
/// Returns Unix seconds.
pub fn parse_timestamp(raw: &str) -> Option<i64> {
    let s = raw.trim();
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| -> Option<i64> {
        let part = s.get(r)?;
        if part.is_empty() || !part.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        part.parse::<i64>().ok()
    };
    let y = num(0..4)?;
    let m = num(5..7)?;
    let d = num(8..10)?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let mut secs = days_from_civil(y, m, d) * 86400;
    if b.len() == 10 {
        return Some(secs);
    }
    if b[10] != b'T' && b[10] != b' ' {
        return None;
    }
    if b.len() < 19 || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let hh = num(11..13)?;
    let mm = num(14..16)?;
    let ss = num(17..19)?;
    secs += hh * 3600 + mm * 60 + ss;
    let mut rest = &s[19..];
    if let Some(dot) = rest.strip_prefix('.') {
        let end = dot.find(|c: char| !c.is_ascii_digit()).unwrap_or(dot.len());
        rest = &dot[end..];
    }
    if rest.is_empty() || rest == "Z" || rest == "z" {
        return Some(secs);
    }
    let sign = match rest.as_bytes()[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let tz = &rest[1..];
    let (oh, om) = if tz.len() == 5 && tz.as_bytes()[2] == b':' {
        (tz[0..2].parse::<i64>().ok()?, tz[3..5].parse::<i64>().ok()?)
    } else if tz.len() == 4 {
        (tz[0..2].parse::<i64>().ok()?, tz[2..4].parse::<i64>().ok()?)
    } else {
        return None;
    };
    Some(secs - sign * (oh * 3600 + om * 60))
}

pub fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn safe_link(link: &Option<String>) -> Option<String> {
    link.as_ref()
        .map(|l| l.trim().to_string())
        .filter(|l| l.starts_with("https://") || l.starts_with("http://"))
}

/// Decide what the banner shows.
///
/// `dismissed_version` hides the update part only while the available version
/// is the one the user dismissed.
pub fn banner_for(
    status: Option<&ModelUpdateStatus>,
    dismissed_version: Option<&str>,
    now: i64,
) -> BannerModel {
    let Some(status) = status else {
        return BannerModel::default();
    };
    let mut banner = BannerModel::default();
    if status.update_available {
        if let Some(avail) = status
            .available_version
            .as_ref()
            .map(|v| v.trim())
            .filter(|v| !v.is_empty())
        {
            if dismissed_version != Some(avail) {
                banner.new_version = Some(avail.to_string());
            }
        }
    }
    if let Some(exp_raw) = status.local_expires_at.as_deref() {
        if let Some(exp) = parse_timestamp(exp_raw) {
            let remaining = exp - now;
            if remaining <= RENEWAL_NOTICE_DAYS * 86400 {
                banner.renewal_date = Some(exp_raw.trim().get(0..10).unwrap_or("").to_string());
                banner.renewal_ended = remaining < 0;
                banner.renew_link = safe_link(&status.payment_link);
            }
        }
    }
    banner
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_798_761_600; // 2027-01-01T00:00:00Z

    #[test]
    fn parses_full_status() {
        let s = parse_status(
            r#"{"schema":"nilabs-update-status/v1","current_version":"v6.3","available_version":"v6.4",
                "update_available":true,"local_entitled":true,"local_expires_at":"2027-12-21T23:22:00Z",
                "checked_at":"2027-01-01T08:00:00Z","payment_link":null}"#,
        )
        .expect("status");
        assert_eq!(s.current_version.as_deref(), Some("v6.3"));
        assert_eq!(s.available_version.as_deref(), Some("v6.4"));
        assert!(s.update_available);
        assert_eq!(s.payment_link, None);
    }

    #[test]
    fn rejects_invalid_or_non_object_json() {
        assert!(parse_status("not json").is_none());
        assert!(parse_status("[1,2]").is_none());
        assert!(parse_status("").is_none());
    }

    #[test]
    fn missing_file_shows_nothing() {
        let dir = std::env::temp_dir().join(format!("pcc_mus_missing_{}", std::process::id()));
        let status = read_status_file(&dir.join("update-status.json"));
        assert!(status.is_none());
        assert!(banner_for(status.as_ref(), None, NOW).is_empty());
    }

    #[test]
    fn reads_status_file() {
        let dir = std::env::temp_dir().join(format!("pcc_mus_read_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("update-status.json");
        std::fs::write(
            &path,
            r#"{"available_version":"v6.4","update_available":true}"#,
        )
        .unwrap();
        let s = read_status_file(&path).expect("read");
        assert_eq!(s.available_version.as_deref(), Some("v6.4"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_timestamps() {
        assert_eq!(parse_timestamp("2027-01-01T00:00:00Z"), Some(NOW));
        assert_eq!(parse_timestamp("2027-01-01"), Some(NOW));
        assert_eq!(parse_timestamp("2026-12-31T16:00:00-08:00"), Some(NOW));
        assert_eq!(parse_timestamp("2027-01-01T00:00:00.123Z"), Some(NOW));
        assert_eq!(parse_timestamp("yesterday"), None);
    }

    #[test]
    fn banner_shows_new_model() {
        let s = ModelUpdateStatus {
            available_version: Some("v6.4".into()),
            update_available: true,
            ..Default::default()
        };
        let b = banner_for(Some(&s), None, NOW);
        assert_eq!(
            b.update_label().as_deref(),
            Some("New model available (v6.4).")
        );
        assert!(b.renewal_date.is_none());
    }

    #[test]
    fn banner_hidden_when_no_update() {
        let s = ModelUpdateStatus {
            available_version: Some("v6.3".into()),
            update_available: false,
            ..Default::default()
        };
        assert!(banner_for(Some(&s), None, NOW).is_empty());
    }

    #[test]
    fn dismiss_applies_to_current_version_only() {
        let s = ModelUpdateStatus {
            available_version: Some("v6.4".into()),
            update_available: true,
            ..Default::default()
        };
        assert!(banner_for(Some(&s), Some("v6.4"), NOW).is_empty());
        let newer = ModelUpdateStatus {
            available_version: Some("v6.5".into()),
            ..s.clone()
        };
        assert_eq!(
            banner_for(Some(&newer), Some("v6.4"), NOW)
                .new_version
                .as_deref(),
            Some("v6.5")
        );
    }

    #[test]
    fn renewal_within_30_days_shows_date_and_link() {
        let s = ModelUpdateStatus {
            local_expires_at: Some("2027-01-20T00:00:00Z".into()),
            payment_link: Some("https://northidaholabs.com/pay/local".into()),
            ..Default::default()
        };
        let b = banner_for(Some(&s), None, NOW);
        assert_eq!(b.renewal_date.as_deref(), Some("2027-01-20"));
        assert!(!b.renewal_ended);
        assert_eq!(
            b.renew_link.as_deref(),
            Some("https://northidaholabs.com/pay/local")
        );
    }

    #[test]
    fn renewal_beyond_30_days_is_hidden() {
        let s = ModelUpdateStatus {
            local_expires_at: Some("2027-03-01T00:00:00Z".into()),
            ..Default::default()
        };
        assert!(banner_for(Some(&s), None, NOW).is_empty());
    }

    #[test]
    fn ended_entitlement_shows_renewal() {
        let s = ModelUpdateStatus {
            local_expires_at: Some("2026-12-01T00:00:00Z".into()),
            local_entitled: Some(false),
            ..Default::default()
        };
        let b = banner_for(Some(&s), None, NOW);
        assert!(b.renewal_ended);
        assert_eq!(b.renewal_date.as_deref(), Some("2026-12-01"));
    }

    #[test]
    fn non_http_renew_link_is_dropped() {
        let s = ModelUpdateStatus {
            local_expires_at: Some("2027-01-10T00:00:00Z".into()),
            payment_link: Some("file:///etc/passwd".into()),
            ..Default::default()
        };
        assert!(banner_for(Some(&s), None, NOW).renew_link.is_none());
    }

    #[test]
    fn config_dir_matches_nilabs() {
        // Only checks the suffix; env is process-wide so avoid mutating it here.
        if let Some(dir) = nilabs_config_dir() {
            assert!(dir.ends_with("nilabs"));
        }
    }
}
