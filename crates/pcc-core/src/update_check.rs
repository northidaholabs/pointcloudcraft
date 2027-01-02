//! Opt-out startup update check against GitHub Releases (`northidaholabs/pointcloudcraft`).
//!
//! Privacy and offline guarantees:
//! - Disabled in headless CLI/MCP and `--screenshot` runs, offline/air-gapped mode
//!   (`--offline`, `PCC_OFFLINE`, `PCC_AIRGAP`, `PCC_AIR_GAPPED`), when
//!   `PCC_NO_UPDATE_CHECK` is truthy, or when the user disables `Check for updates`.
//! - Sends at most one HTTPS GET per launch and per 24 hours, with only
//!   `User-Agent: PointCloudCraft/<version>` and `Accept: application/vnd.github+json`.
//! - Never downloads binaries or self-replaces; never sends telemetry or retries on error.

use crate::{write_file_atomic, PccError, Result};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const GITHUB_LATEST_RELEASE_URL: &str =
    "https://api.github.com/repos/northidaholabs/pointcloudcraft/releases/latest";
pub const DEFAULT_RELEASE_PAGE_URL: &str =
    "https://github.com/northidaholabs/pointcloudcraft/releases/latest";
pub const RELEASE_URL_PREFIX: &str = "https://github.com/northidaholabs/pointcloudcraft/releases/";
pub const WINGET_UPGRADE_CMD: &str = "winget upgrade NorthIdahoLabs.PointCloudCraft";
pub const CHECK_INTERVAL_SECS: u64 = 24 * 60 * 60;
pub const UPDATE_HTTP_TIMEOUT_SECS: u64 = 3;
pub const MAX_UPDATE_RESPONSE_BYTES: u64 = 256 * 1024;

pub const ENV_NO_UPDATE_CHECK: &str = "PCC_NO_UPDATE_CHECK";
pub const ENV_OFFLINE: &str = "PCC_OFFLINE";
pub const ENV_AIRGAP: &str = "PCC_AIRGAP";
pub const ENV_AIR_GAPPED: &str = "PCC_AIR_GAPPED";
pub const ENV_UPDATE_PREFS_PATH: &str = "PCC_UPDATE_PREFS_PATH";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemVer {
    pub major: u64,
    pub minor: u64,
    pub patch: u64,
}

impl fmt::Display for SemVer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_component(raw: &str) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if raw.len() > 1 && raw.starts_with('0') {
        return None;
    }
    raw.parse::<u64>().ok()
}

/// Parse a strict `MAJOR.MINOR.PATCH` version (optional leading `v`/`V` and `+build` metadata).
/// Rejects prerelease suffixes (`-alpha`, `-rc.1`, etc.) so only stable releases match.
pub fn parse_stable_semver(raw: &str) -> Option<SemVer> {
    let trimmed = raw.trim();
    let no_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let core = no_v.split('+').next()?;
    if core.contains('-') {
        return None;
    }
    let mut parts = core.split('.');
    let major = parse_component(parts.next()?)?;
    let minor = parse_component(parts.next()?)?;
    let patch = parse_component(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
    })
}

/// Parse a running version that may itself include a prerelease suffix (e.g. `1.4.2-rc.1`).
/// Returns `(base_semver, is_prerelease)`.
fn parse_running_semver(raw: &str) -> Option<(SemVer, bool)> {
    let trimmed = raw.trim();
    let no_v = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    let no_build = no_v.split('+').next()?;
    if let Some((base, pre)) = no_build.split_once('-') {
        if pre.trim().is_empty() {
            return None;
        }
        return Some((parse_stable_semver(base)?, true));
    }
    Some((parse_stable_semver(no_build)?, false))
}

/// Return `Some(candidate)` if `candidate_tag` is a stable release strictly newer than `running`.
/// Prerelease candidate tags always return `None`. A running prerelease (e.g. `1.4.2-rc.1`)
/// considers the matching stable release (`1.4.2`) newer.
pub fn is_newer_release(running: &str, candidate_tag: &str) -> Option<SemVer> {
    let (run_ver, run_is_pre) = parse_running_semver(running)?;
    let cand_ver = parse_stable_semver(candidate_tag)?;
    if cand_ver > run_ver || (run_is_pre && cand_ver == run_ver) {
        Some(cand_ver)
    } else {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AvailableUpdate {
    pub version: String,
    pub release_url: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UpdateCheckPrefs {
    pub check_for_updates: bool,
    pub show_demos_note: bool,
    pub last_checked_unix_secs: Option<u64>,
    pub skipped_version: Option<String>,
    pub cached_latest: Option<AvailableUpdate>,
}

impl Default for UpdateCheckPrefs {
    fn default() -> Self {
        Self {
            check_for_updates: true,
            show_demos_note: false,
            last_checked_unix_secs: None,
            skipped_version: None,
            cached_latest: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateDisableReason {
    SettingsDisabled,
    EnvNoUpdateCheck,
    OfflineMode,
    HeadlessMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateCheckContext {
    pub current_version: String,
    pub env_no_update_check: bool,
    pub offline_mode: bool,
    pub headless_mode: bool,
}

impl UpdateCheckContext {
    pub fn from_env(
        current_version: &str,
        offline_flag: bool,
        screenshot_mode: bool,
        is_headless_cli: bool,
    ) -> Self {
        let env_no_update_check = is_truthy_env(std::env::var(ENV_NO_UPDATE_CHECK).ok().as_deref());
        let env_offline = is_truthy_env(std::env::var(ENV_OFFLINE).ok().as_deref())
            || is_truthy_env(std::env::var(ENV_AIRGAP).ok().as_deref())
            || is_truthy_env(std::env::var(ENV_AIR_GAPPED).ok().as_deref());
        Self {
            current_version: current_version.trim().to_string(),
            env_no_update_check,
            offline_mode: offline_flag || env_offline,
            headless_mode: is_headless_cli || screenshot_mode,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateCheckOutcome {
    pub checked_network: bool,
    pub latest_update: Option<AvailableUpdate>,
}

#[derive(Debug, Deserialize)]
struct GitHubLatestRelease {
    tag_name: Option<String>,
    html_url: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReleaseParseResult {
    Newer(AvailableUpdate),
    UpToDate,
    Invalid,
}

pub fn update_user_agent(version: &str) -> String {
    format!("PointCloudCraft/{}", version.trim())
}

pub fn is_truthy_env(val: Option<&str>) -> bool {
    matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

pub fn env_or_mode_disable_reason(ctx: &UpdateCheckContext) -> Option<UpdateDisableReason> {
    if ctx.headless_mode {
        Some(UpdateDisableReason::HeadlessMode)
    } else if ctx.offline_mode {
        Some(UpdateDisableReason::OfflineMode)
    } else if ctx.env_no_update_check {
        Some(UpdateDisableReason::EnvNoUpdateCheck)
    } else {
        None
    }
}

pub fn disabled_reason(
    ctx: &UpdateCheckContext,
    prefs: &UpdateCheckPrefs,
) -> Option<UpdateDisableReason> {
    if let Some(reason) = env_or_mode_disable_reason(ctx) {
        return Some(reason);
    }
    if !prefs.check_for_updates {
        return Some(UpdateDisableReason::SettingsDisabled);
    }
    None
}

pub fn should_perform_network_check(prefs: &UpdateCheckPrefs, now_unix_secs: u64) -> bool {
    match prefs.last_checked_unix_secs {
        None => true,
        Some(last) => {
            if last > now_unix_secs {
                // Clock moved backwards; avoid hammering the endpoint.
                return false;
            }
            now_unix_secs.saturating_sub(last) >= CHECK_INTERVAL_SECS
        }
    }
}

pub fn validate_release_page_url(candidate_url: Option<&str>, version: &SemVer) -> String {
    if let Some(raw) = candidate_url {
        let trimmed = raw.trim();
        if trimmed.starts_with(RELEASE_URL_PREFIX)
            && !trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            return trimmed.to_string();
        }
    }
    format!("{}tag/v{}", RELEASE_URL_PREFIX, version)
}

fn classify_github_latest_release_json(body: &str, running_version: &str) -> ReleaseParseResult {
    let Ok(release) = serde_json::from_str::<GitHubLatestRelease>(body) else {
        return ReleaseParseResult::Invalid;
    };
    if release.draft || release.prerelease {
        return ReleaseParseResult::UpToDate;
    }
    let Some(tag) = release
        .tag_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ReleaseParseResult::Invalid;
    };
    if let Some(version) = is_newer_release(running_version, tag) {
        let release_url = validate_release_page_url(release.html_url.as_deref(), &version);
        ReleaseParseResult::Newer(AvailableUpdate {
            version: version.to_string(),
            release_url,
        })
    } else {
        ReleaseParseResult::UpToDate
    }
}

/// Parse GitHub's `/releases/latest` JSON payload and return an `AvailableUpdate`
/// if it represents a non-draft, non-prerelease stable version newer than `running_version`.
pub fn parse_github_latest_release_json(
    body: &str,
    running_version: &str,
) -> Option<AvailableUpdate> {
    match classify_github_latest_release_json(body, running_version) {
        ReleaseParseResult::Newer(update) => Some(update),
        ReleaseParseResult::UpToDate | ReleaseParseResult::Invalid => None,
    }
}

fn normalize_version_string(raw: &str) -> Option<String> {
    parse_stable_semver(raw).map(|v| v.to_string())
}

/// Filter a candidate update against `prefs` (opt-out, running version, skipped version).
pub fn visible_update_for_prefs(
    running_version: &str,
    prefs: &UpdateCheckPrefs,
    candidate: Option<&AvailableUpdate>,
) -> Option<AvailableUpdate> {
    if !prefs.check_for_updates {
        return None;
    }
    let update = candidate?;
    let newer = is_newer_release(running_version, &update.version)?;
    let normalized_cand = newer.to_string();
    if let Some(skipped) = prefs.skipped_version.as_deref() {
        let skipped_norm = normalize_version_string(skipped).unwrap_or_else(|| {
            skipped
                .trim()
                .strip_prefix('v')
                .or_else(|| skipped.trim().strip_prefix('V'))
                .unwrap_or_else(|| skipped.trim())
                .to_string()
        });
        if skipped_norm == normalized_cand {
            return None;
        }
    }
    Some(AvailableUpdate {
        version: normalized_cand,
        release_url: validate_release_page_url(Some(&update.release_url), &newer),
    })
}

pub fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Resolve the default persisted update-check preferences path:
/// - Honors `PCC_UPDATE_PREFS_PATH` if set and non-empty
/// - Windows: `%LOCALAPPDATA%/pointcloudcraft/update_check.json`
/// - macOS: `~/Library/Application Support/pointcloudcraft/update_check.json`
/// - Linux/Unix: `$XDG_DATA_HOME/pointcloudcraft/update_check.json` or `$HOME/.local/share/pointcloudcraft/update_check.json`
pub fn default_update_prefs_path() -> Result<PathBuf> {
    if let Ok(override_path) = std::env::var(ENV_UPDATE_PREFS_PATH) {
        let trimmed = override_path.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }

    #[cfg(target_os = "windows")]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("pointcloudcraft")
                    .join("update_check.json"));
            }
        }
        Err(PccError::InvalidData(
            "LOCALAPPDATA environment variable is not set".into(),
        ))
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("pointcloudcraft")
                    .join("update_check.json"));
            }
        }
        Err(PccError::InvalidData(
            "HOME environment variable is not set".into(),
        ))
    }

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join("pointcloudcraft")
                    .join("update_check.json"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed)
                    .join(".local")
                    .join("share")
                    .join("pointcloudcraft")
                    .join("update_check.json"));
            }
        }
        Err(PccError::InvalidData(
            "Neither XDG_DATA_HOME nor HOME environment variable is set".into(),
        ))
    }
}

pub fn load_update_prefs(path: &Path) -> UpdateCheckPrefs {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return UpdateCheckPrefs::default();
        }
    } else {
        return UpdateCheckPrefs::default();
    }
    std::fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<UpdateCheckPrefs>(&raw).ok())
        .unwrap_or_default()
}

pub fn save_update_prefs(path: &Path, prefs: &UpdateCheckPrefs) -> Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(PccError::InvalidData(format!(
                "Refusing to access symlinked update prefs path: {}",
                path.display()
            )));
        }
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let bytes = serde_json::to_vec_pretty(prefs)?;
    write_file_atomic(path, &bytes)
}

/// Returns true if `exe_path` looks like a WinGet portable installation of PointCloudCraft.
pub fn is_winget_install_path(exe_path: &Path) -> bool {
    let norm = exe_path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    norm.contains("/winget/packages/northidaholabs.pointcloudcraft")
        || norm.contains("/winget/links/pointcloudcraft")
}

pub fn detect_winget_install() -> bool {
    let Ok(exe) = std::env::current_exe() else {
        return false;
    };
    if is_winget_install_path(&exe) {
        return true;
    }
    std::fs::canonicalize(&exe)
        .map(|p| is_winget_install_path(&p))
        .unwrap_or(false)
}

/// Perform a single non-retrying GET with strict timeout, redirect cap, and body limit.
/// Sends only `User-Agent` and `Accept: application/vnd.github+json`.
pub fn fetch_github_latest_release_http(
    url: &str,
    user_agent: &str,
    timeout: Duration,
    https_only: bool,
) -> Option<String> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .https_only(https_only)
        .max_redirects(3)
        .http_status_as_error(false)
        .build()
        .new_agent();
    let mut resp = agent
        .get(url)
        .header("User-Agent", user_agent)
        .header("Accept", "application/vnd.github+json")
        .call()
        .ok()?;
    if resp.status().as_u16() != 200 {
        return None;
    }
    resp.body_mut()
        .with_config()
        .limit(MAX_UPDATE_RESPONSE_BYTES)
        .read_to_string()
        .ok()
}

/// Run the startup update check policy using an injected fetcher (for deterministic unit tests).
pub fn check_for_update_with_fetcher<F>(
    ctx: &UpdateCheckContext,
    prefs: &mut UpdateCheckPrefs,
    now_unix_secs: u64,
    fetcher: F,
) -> UpdateCheckOutcome
where
    F: FnOnce(&str, &str) -> Option<String>,
{
    if disabled_reason(ctx, prefs).is_some() {
        return UpdateCheckOutcome {
            checked_network: false,
            latest_update: None,
        };
    }

    if !should_perform_network_check(prefs, now_unix_secs) {
        let cached =
            visible_update_for_prefs(&ctx.current_version, prefs, prefs.cached_latest.as_ref());
        return UpdateCheckOutcome {
            checked_network: false,
            latest_update: cached,
        };
    }

    // Record the attempt timestamp before returning even on offline/error so repeated
    // launches within 24 hours do not keep hitting the network.
    prefs.last_checked_unix_secs = Some(now_unix_secs);
    let ua = update_user_agent(&ctx.current_version);
    if let Some(body) = fetcher(GITHUB_LATEST_RELEASE_URL, &ua) {
        match classify_github_latest_release_json(&body, &ctx.current_version) {
            ReleaseParseResult::Newer(update) => {
                prefs.cached_latest = Some(update);
            }
            ReleaseParseResult::UpToDate => {
                prefs.cached_latest = None;
            }
            ReleaseParseResult::Invalid => {}
        }
    }

    let visible =
        visible_update_for_prefs(&ctx.current_version, prefs, prefs.cached_latest.as_ref());
    UpdateCheckOutcome {
        checked_network: true,
        latest_update: visible,
    }
}

/// Run the live startup update check against GitHub Releases (3s timeout, HTTPS only, no retries).
pub fn check_for_update_live(
    ctx: &UpdateCheckContext,
    prefs: &mut UpdateCheckPrefs,
    now_unix_secs: u64,
) -> UpdateCheckOutcome {
    check_for_update_with_fetcher(ctx, prefs, now_unix_secs, |url, ua| {
        fetch_github_latest_release_http(
            url,
            ua,
            Duration::from_secs(UPDATE_HTTP_TIMEOUT_SECS),
            true,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    fn gui_ctx(version: &str) -> UpdateCheckContext {
        UpdateCheckContext {
            current_version: version.to_string(),
            env_no_update_check: false,
            offline_mode: false,
            headless_mode: false,
        }
    }

    fn temp_path(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pcc_update_check_{}_{}_{}",
            label,
            std::process::id(),
            current_unix_secs()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir.join("update_check.json")
    }

    #[test]
    fn semver_parsing_and_comparison() {
        assert_eq!(
            parse_stable_semver("1.4.2"),
            Some(SemVer {
                major: 1,
                minor: 4,
                patch: 2
            })
        );
        assert_eq!(
            parse_stable_semver("v1.4.2"),
            Some(SemVer {
                major: 1,
                minor: 4,
                patch: 2
            })
        );
        assert_eq!(
            parse_stable_semver("V2.0.1+build.7"),
            Some(SemVer {
                major: 2,
                minor: 0,
                patch: 1
            })
        );
        assert_eq!(parse_stable_semver("1.4.2-rc.1"), None);
        assert_eq!(parse_stable_semver("1.4.2-alpha"), None);
        assert_eq!(parse_stable_semver("01.4.2"), None);
        assert_eq!(parse_stable_semver("1.4"), None);
        assert_eq!(parse_stable_semver("not-a-version"), None);

        assert_eq!(
            is_newer_release("1.4.0", "v1.4.2"),
            Some(SemVer {
                major: 1,
                minor: 4,
                patch: 2
            })
        );
        assert_eq!(
            is_newer_release("1.4.9", "v1.5.0"),
            Some(SemVer {
                major: 1,
                minor: 5,
                patch: 0
            })
        );
        assert_eq!(
            is_newer_release("1.9.9", "v2.0.0"),
            Some(SemVer {
                major: 2,
                minor: 0,
                patch: 0
            })
        );
        assert_eq!(is_newer_release("1.4.2", "v1.4.2"), None);
        assert_eq!(is_newer_release("1.4.2", "v1.2.0"), None);
        assert_eq!(is_newer_release("1.4.0", "v1.4.2-beta.1"), None);
        assert_eq!(
            is_newer_release("1.4.2-rc.1", "v1.4.2"),
            Some(SemVer {
                major: 1,
                minor: 4,
                patch: 2
            })
        );
    }

    #[test]
    fn github_json_parsing_ignores_drafts_prereleases_and_bad_urls() {
        let valid = r#"{
            "tag_name": "v1.4.2",
            "html_url": "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2",
            "draft": false,
            "prerelease": false
        }"#;
        let parsed = parse_github_latest_release_json(valid, "1.4.0").unwrap();
        assert_eq!(parsed.version, "1.4.2");
        assert_eq!(
            parsed.release_url,
            "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2"
        );

        let draft = r#"{"tag_name":"v1.5.0","draft":true,"prerelease":false}"#;
        assert!(parse_github_latest_release_json(draft, "1.4.0").is_none());

        let pre = r#"{"tag_name":"v1.5.0","draft":false,"prerelease":true}"#;
        assert!(parse_github_latest_release_json(pre, "1.4.0").is_none());

        let pre_tag = r#"{"tag_name":"v1.5.0-rc.1","draft":false,"prerelease":false}"#;
        assert!(parse_github_latest_release_json(pre_tag, "1.4.0").is_none());

        let spoofed = r#"{
            "tag_name": "v1.4.2",
            "html_url": "https://evil.example/download.exe",
            "draft": false,
            "prerelease": false
        }"#;
        let parsed_spoof = parse_github_latest_release_json(spoofed, "1.4.0").unwrap();
        assert_eq!(
            parsed_spoof.release_url,
            "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2"
        );

        assert!(parse_github_latest_release_json("{bad json", "1.4.0").is_none());
    }

    #[test]
    fn truthy_env_and_all_opt_out_paths() {
        for v in ["1", "true", "TRUE", " yes ", "on"] {
            assert!(is_truthy_env(Some(v)), "expected truthy for {v:?}");
        }
        for v in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("off"),
        ] {
            assert!(!is_truthy_env(v), "expected falsy for {v:?}");
        }

        let cases = [
            (
                UpdateCheckContext {
                    env_no_update_check: true,
                    ..gui_ctx("1.4.0")
                },
                UpdateCheckPrefs::default(),
                Some(UpdateDisableReason::EnvNoUpdateCheck),
            ),
            (
                UpdateCheckContext {
                    offline_mode: true,
                    ..gui_ctx("1.4.0")
                },
                UpdateCheckPrefs::default(),
                Some(UpdateDisableReason::OfflineMode),
            ),
            (
                UpdateCheckContext {
                    headless_mode: true,
                    ..gui_ctx("1.4.0")
                },
                UpdateCheckPrefs::default(),
                Some(UpdateDisableReason::HeadlessMode),
            ),
            (
                gui_ctx("1.4.0"),
                UpdateCheckPrefs {
                    check_for_updates: false,
                    ..Default::default()
                },
                Some(UpdateDisableReason::SettingsDisabled),
            ),
        ];

        for (ctx, mut prefs, expected) in cases {
            assert_eq!(disabled_reason(&ctx, &prefs), expected);
            let calls = Cell::new(0usize);
            let outcome = check_for_update_with_fetcher(&ctx, &mut prefs, 1_000_000, |_, _| {
                calls.set(calls.get() + 1);
                None
            });
            assert_eq!(calls.get(), 0);
            assert!(!outcome.checked_network);
            assert!(outcome.latest_update.is_none());
        }
    }

    #[test]
    fn mocked_http_checks_once_per_24h_with_exact_url_and_ua() {
        let ctx = gui_ctx("1.4.0");
        let mut prefs = UpdateCheckPrefs::default();
        let body = r#"{
            "tag_name": "v1.4.2",
            "html_url": "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2",
            "draft": false,
            "prerelease": false
        }"#;

        let calls = Cell::new(0usize);
        let outcome = check_for_update_with_fetcher(&ctx, &mut prefs, 100_000, |url, ua| {
            calls.set(calls.get() + 1);
            assert_eq!(url, GITHUB_LATEST_RELEASE_URL);
            assert_eq!(ua, "PointCloudCraft/1.4.0");
            Some(body.to_string())
        });
        assert_eq!(calls.get(), 1);
        assert!(outcome.checked_network);
        assert_eq!(prefs.last_checked_unix_secs, Some(100_000));
        assert_eq!(outcome.latest_update.as_ref().unwrap().version, "1.4.2");

        // Second launch 1h later: no network call, returns cached update.
        let outcome2 = check_for_update_with_fetcher(&ctx, &mut prefs, 103_600, |_, _| {
            calls.set(calls.get() + 1);
            None
        });
        assert_eq!(calls.get(), 1);
        assert!(!outcome2.checked_network);
        assert_eq!(outcome2.latest_update.as_ref().unwrap().version, "1.4.2");

        // Clock skewed backwards: still does not hammer network.
        let outcome_skew = check_for_update_with_fetcher(&ctx, &mut prefs, 50_000, |_, _| {
            calls.set(calls.get() + 1);
            None
        });
        assert_eq!(calls.get(), 1);
        assert!(!outcome_skew.checked_network);

        // 24h later with offline error: called exactly once (no retries), timestamp updated.
        let outcome_err = check_for_update_with_fetcher(
            &ctx,
            &mut prefs,
            100_000 + CHECK_INTERVAL_SECS,
            |_, _| {
                calls.set(calls.get() + 1);
                None
            },
        );
        assert_eq!(calls.get(), 2);
        assert!(outcome_err.checked_network);
        assert_eq!(
            prefs.last_checked_unix_secs,
            Some(100_000 + CHECK_INTERVAL_SECS)
        );
        // Existing valid cached update remains intact on transient offline failure.
        assert_eq!(outcome_err.latest_update.as_ref().unwrap().version, "1.4.2");

        // Next 24h later with valid up-to-date release: clears stale cache.
        let up_to_date = r#"{"tag_name":"v1.4.0","draft":false,"prerelease":false}"#;
        let outcome_clear = check_for_update_with_fetcher(
            &ctx,
            &mut prefs,
            100_000 + 2 * CHECK_INTERVAL_SECS,
            |_, _| Some(up_to_date.to_string()),
        );
        assert!(outcome_clear.checked_network);
        assert!(outcome_clear.latest_update.is_none());
        assert!(prefs.cached_latest.is_none());
    }

    #[test]
    fn skipped_version_suppresses_matching_release_only() {
        let mut prefs = UpdateCheckPrefs {
            skipped_version: Some("v1.4.2".to_string()),
            ..Default::default()
        };
        let u142 = AvailableUpdate {
            version: "1.4.2".to_string(),
            release_url: "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2"
                .to_string(),
        };
        let u143 = AvailableUpdate {
            version: "1.4.3".to_string(),
            release_url: "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.3"
                .to_string(),
        };
        assert!(visible_update_for_prefs("1.4.0", &prefs, Some(&u142)).is_none());
        assert_eq!(
            visible_update_for_prefs("1.4.0", &prefs, Some(&u143))
                .unwrap()
                .version,
            "1.4.3"
        );
        prefs.check_for_updates = false;
        assert!(visible_update_for_prefs("1.4.0", &prefs, Some(&u143)).is_none());
    }

    #[test]
    fn http_transport_sends_minimal_headers_and_fails_silently() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 2048];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"tag_name":"v1.4.2","html_url":"https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2","draft":false,"prerelease":false}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
            req
        });
        let url = format!("http://{addr}/releases/latest");
        let body = fetch_github_latest_release_http(
            &url,
            "PointCloudCraft/1.4.0",
            Duration::from_secs(2),
            false,
        )
        .unwrap();
        let req = server.join().unwrap();
        let req_lower = req.to_ascii_lowercase();
        assert!(req_lower.starts_with("get /releases/latest http/1.1"));
        assert!(req_lower.contains("user-agent: pointcloudcraft/1.4.0"));
        assert!(req_lower.contains("accept: application/vnd.github+json"));
        assert!(!req_lower.contains("x-"));
        assert_eq!(
            parse_github_latest_release_json(&body, "1.4.0")
                .unwrap()
                .version,
            "1.4.2"
        );

        // Non-200 status fails silently.
        let listener_err = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_err = listener_err.local_addr().unwrap();
        let server_err = thread::spawn(move || {
            let (mut stream, _) = listener_err.accept().unwrap();
            let mut buf = [0u8; 512];
            let _ = stream.read(&mut buf);
            stream
                .write_all(
                    b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .unwrap();
        });
        let url_err = format!("http://{addr_err}/releases/latest");
        assert!(fetch_github_latest_release_http(
            &url_err,
            "PointCloudCraft/1.4.0",
            Duration::from_secs(2),
            false
        )
        .is_none());
        server_err.join().unwrap();

        // Timeout fails silently.
        let listener_slow = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_slow = listener_slow.local_addr().unwrap();
        let server_slow = thread::spawn(move || {
            if let Ok((_stream, _)) = listener_slow.accept() {
                thread::sleep(Duration::from_millis(350));
            }
        });
        let url_slow = format!("http://{addr_slow}/releases/latest");
        assert!(fetch_github_latest_release_http(
            &url_slow,
            "PointCloudCraft/1.4.0",
            Duration::from_millis(120),
            false
        )
        .is_none());
        server_slow.join().unwrap();
    }

    #[test]
    fn prefs_round_trip_corrupt_fallback_and_symlink_refusal() {
        let path = temp_path("roundtrip");
        let prefs = UpdateCheckPrefs {
            check_for_updates: false,
            show_demos_note: true,
            last_checked_unix_secs: Some(42),
            skipped_version: Some("1.4.2".to_string()),
            cached_latest: Some(AvailableUpdate {
                version: "1.4.2".to_string(),
                release_url:
                    "https://github.com/northidaholabs/pointcloudcraft/releases/tag/v1.4.2"
                        .to_string(),
            }),
        };
        save_update_prefs(&path, &prefs).unwrap();
        assert_eq!(load_update_prefs(&path), prefs);

        let prefs_off = UpdateCheckPrefs {
            show_demos_note: false,
            ..prefs.clone()
        };
        save_update_prefs(&path, &prefs_off).unwrap();
        assert!(!load_update_prefs(&path).show_demos_note);

        // Legacy prefs JSON without show_demos_note keeps it off by default.
        std::fs::write(
            &path,
            r#"{"check_for_updates":true,"last_checked_unix_secs":42,"skipped_version":null,"cached_latest":null}"#,
        )
        .unwrap();
        let legacy = load_update_prefs(&path);
        assert!(legacy.check_for_updates);
        assert!(!legacy.show_demos_note);
        assert_eq!(legacy.last_checked_unix_secs, Some(42));

        std::fs::write(&path, "{corrupt json").unwrap();
        assert_eq!(load_update_prefs(&path), UpdateCheckPrefs::default());

        #[cfg(unix)]
        {
            let link_path = path.with_file_name("symlink_prefs.json");
            let _ = std::fs::remove_file(&link_path);
            std::os::unix::fs::symlink(&path, &link_path).unwrap();
            assert!(save_update_prefs(&link_path, &prefs).is_err());
            assert_eq!(load_update_prefs(&link_path), UpdateCheckPrefs::default());
        }

        if let Some(dir) = path.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn winget_install_path_detection() {
        assert!(is_winget_install_path(Path::new(
            r"C:\Users\jim\AppData\Local\Microsoft\WinGet\Packages\NorthIdahoLabs.PointCloudCraft_Microsoft.Winget.Source_8wekyb3d8bbwe\pointcloudcraft.exe"
        )));
        assert!(is_winget_install_path(Path::new(
            r"C:\Users\jim\AppData\Local\Microsoft\WinGet\Links\pointcloudcraft.exe"
        )));
        assert!(!is_winget_install_path(Path::new(
            r"C:\Tools\pointcloudcraft-v1.4.0-windows-x86_64\pointcloudcraft.exe"
        )));
        assert!(!is_winget_install_path(Path::new(
            "/usr/local/bin/pointcloudcraft"
        )));
    }

    #[test]
    fn demos_note_defaults_off() {
        let prefs = UpdateCheckPrefs::default();
        assert!(prefs.check_for_updates);
        assert!(!prefs.show_demos_note);
    }
}
