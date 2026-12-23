use crate::{CrsInfo, PccError, QaFlag, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

/// Shared profile depth bounds enforced identically by Copilot validation and UI sliders.
pub const PROFILE_DEPTH_MIN: f32 = 0.2;
pub const PROFILE_DEPTH_MAX: f32 = 20.0;

/// Strictly validated deterministic actions a Foundation LLM Copilot may invoke.
/// The LLM can NEVER invent raw coordinates, synthetic geometry, or bypass survey QA.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
pub enum PccAction {
    SetColorMode {
        mode: ColorModeArg,
    },
    HighlightClass {
        class: Option<u8>,
    },
    SetCameraView {
        view: CameraViewArg,
    },
    FocusQaFlag {
        id: String,
    },
    AcceptQa,
    RejectQa,
    SetProfile {
        depth: Option<f32>,
        sync_3d: Option<bool>,
        visible: Option<bool>,
    },
    StepProfile {
        delta: f32,
    },
    ExportDxf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorModeArg {
    Rgb,
    Intensity,
    Elevation,
    Asprs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CameraViewArg {
    Top,
    Iso,
    Front,
    Fit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CopilotPlan {
    pub reply: String,
    #[serde(default)]
    pub actions: Vec<PccAction>,
}

/// Compact read-only workspace snapshot passed to the Foundation LLM so it can explain
/// QA flags, CRS/units, and planimetrics without ever touching raw point arrays.
#[derive(Debug, Clone, Serialize)]
pub struct CopilotContext {
    pub cloud_name: String,
    pub point_count: usize,
    pub crs: CrsInfo,
    pub origin_world: [f64; 3],
    pub active_lens: String,
    pub profile_station_x: f32,
    pub profile_depth: f32,
    pub qa_flags: Vec<QaFlag>,
}

/// Execution backend for the Foundation-LLM Copilot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CopilotBackend {
    /// OpenAI-compatible HTTP endpoint (local Ollama on 127.0.0.1:11434 or HTTPS BYOK).
    OpenAiCompat,
    /// Local Grok / Cursor CLI (`cursor-agent` / `grok -p ... --output-format plain`).
    GrokCli,
    /// Local Claude CLI (`claude -p ... --output-format text`).
    ClaudeCli,
}

/// Local-first Foundation LLM endpoint configuration.
/// Supports local Ollama HTTP, BYOK HTTPS, or local signed-in CLIs (`grok` / `claude`).
#[derive(Debug, Clone)]
pub struct CopilotConfig {
    pub backend: CopilotBackend,
    pub endpoint_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
}

impl Default for CopilotConfig {
    fn default() -> Self {
        Self::from_env()
    }
}

impl CopilotConfig {
    pub fn from_env() -> Self {
        let backend = match std::env::var("PCC_LLM_BACKEND")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("grok") | Some("cursor") | Some("cursor-agent") => CopilotBackend::GrokCli,
            Some("claude") => CopilotBackend::ClaudeCli,
            _ => CopilotBackend::OpenAiCompat,
        };
        let endpoint_url = std::env::var("PCC_LLM_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:11434/v1/chat/completions".to_string());
        let default_model = match backend {
            CopilotBackend::GrokCli => "grok",
            CopilotBackend::ClaudeCli => "sonnet",
            CopilotBackend::OpenAiCompat => "llama3.2",
        };
        let model = std::env::var("PCC_LLM_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| default_model.to_string());
        let api_key = std::env::var("PCC_LLM_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self {
            backend,
            endpoint_url,
            model,
            api_key,
            timeout_secs: 25,
        }
    }

    pub fn badge_label(&self) -> String {
        match self.backend {
            CopilotBackend::GrokCli => format!("GROK CLI ({})", self.model),
            CopilotBackend::ClaudeCli => format!("CLAUDE CLI ({})", self.model),
            CopilotBackend::OpenAiCompat => {
                if self.is_local() {
                    format!("LOCAL ({})", self.model)
                } else {
                    format!("BYOK ({})", self.model)
                }
            }
        }
    }

    /// Strictly check whether `endpoint_url` targets loopback (`127.0.0.1`, `localhost`, `::1`),
    /// rejecting lookalike hostnames like `http://127.0.0.1.evil.com` or `http://localhost.attacker.net`.
    pub fn is_local(&self) -> bool {
        let Some(host) = extract_url_host(&self.endpoint_url) else {
            return false;
        };
        matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1")
    }

    /// Validate transport security before sending requests (refuses to send Bearer tokens
    /// over cleartext `http://` to non-loopback hosts).
    pub fn validate_transport(&self) -> Result<()> {
        let lower = self.endpoint_url.to_ascii_lowercase();
        if !lower.starts_with("http://") && !lower.starts_with("https://") {
            return Err(PccError::InvalidData(
                "Copilot endpoint URL must start with http:// or https://".into(),
            ));
        }
        if self.api_key.is_some() && !self.is_local() && !lower.starts_with("https://") {
            return Err(PccError::InvalidData(
                "Refusing to send API key over non-HTTPS remote URL".into(),
            ));
        }
        Ok(())
    }
}

fn extract_url_host(url: &str) -> Option<String> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))?;
    let authority = rest.split(['/', '?', '#']).next()?;
    if authority.is_empty() {
        return None;
    }
    // Strip optional userinfo (`user@host`)
    let host_port = authority.rsplit('@').next()?;
    let host = if let Some(after_bracket) = host_port.strip_prefix('[') {
        after_bracket.split(']').next()?
    } else {
        host_port.split(':').next()?
    };
    if host.is_empty() {
        None
    } else {
        Some(host.to_ascii_lowercase())
    }
}

const SYSTEM_PROMPT: &str = r#"You are the PointCloudCraft (PCC) spatial copilot.
Respond ONLY with a valid JSON object matching this exact schema (no prose outside JSON):
{
  "reply": "Short, clear surveyor-grade response (1-2 sentences)",
  "actions": [
    {"type": "SetColorMode", "mode": "rgb" | "intensity" | "elevation" | "asprs"},
    {"type": "HighlightClass", "class": 15 | null},
    {"type": "SetCameraView", "view": "top" | "iso" | "front" | "fit"},
    {"type": "FocusQaFlag", "id": "QA-001"},
    {"type": "AcceptQa"},
    {"type": "RejectQa"},
    {"type": "SetProfile", "depth": 2.0, "sync_3d": true, "visible": true},
    {"type": "StepProfile", "delta": 5.0},
    {"type": "ExportDxf"}
  ]
}
Rules:
- Never invent survey coordinates or geometry.
- Only include actions explicitly requested by the user.
- For pure questions (e.g. explaining a QA flag or CRS), return "actions": []."#;

/// Strictly parse and validate a `CopilotPlan` from raw LLM output (accepting optional
/// ```json ... ``` markdown fences). Rejects unknown fields, unknown actions, and NaN/Inf floats.
pub fn parse_copilot_plan(raw: &str) -> Result<CopilotPlan> {
    let trimmed = raw.trim();
    let json_slice = extract_json_object(trimmed).ok_or_else(|| {
        PccError::InvalidData("Copilot response did not contain a JSON object".into())
    })?;
    let plan: CopilotPlan = serde_json::from_str(json_slice)
        .map_err(|e| PccError::InvalidData(format!("Invalid Copilot action JSON: {}", e)))?;
    validate_plan(&plan)?;
    Ok(plan)
}

fn extract_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end >= start {
        Some(&s[start..=end])
    } else {
        None
    }
}

fn validate_plan(plan: &CopilotPlan) -> Result<()> {
    for action in &plan.actions {
        match action {
            PccAction::SetProfile { depth: Some(d), .. } => {
                if !d.is_finite() || *d < PROFILE_DEPTH_MIN || *d > PROFILE_DEPTH_MAX {
                    return Err(PccError::InvalidData(format!(
                        "Profile depth must be within {}..={}",
                        PROFILE_DEPTH_MIN, PROFILE_DEPTH_MAX
                    )));
                }
            }
            PccAction::StepProfile { delta } => {
                if !delta.is_finite() || delta.abs() > 10_000.0 {
                    return Err(PccError::InvalidData("Invalid step delta".into()));
                }
            }
            PccAction::FocusQaFlag { id } if id.trim().is_empty() => {
                return Err(PccError::InvalidData("Empty QA flag id".into()));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Token-boundary check so `"iso"` does not match `"revision"` and `"qa-001"` does not
/// match inside `"qa-0010"`.
fn contains_token(haystack: &str, needle: &str) -> bool {
    let h = haystack.to_ascii_lowercase();
    let n = needle.to_ascii_lowercase();
    let bytes = h.as_bytes();
    let mut start = 0;
    while let Some(pos) = h[start..].find(&n) {
        let abs = start + pos;
        let end = abs + n.len();
        let left_ok = abs == 0
            || !bytes[abs - 1].is_ascii_alphanumeric()
                && bytes[abs - 1] != b'-'
                && bytes[abs - 1] != b'_';
        let right_ok = end == bytes.len()
            || !bytes[end].is_ascii_alphanumeric() && bytes[end] != b'-' && bytes[end] != b'_';
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

/// Fast deterministic offline fallback for common surveyor intents when no local Ollama
/// server is running yet.
pub fn fallback_parse_intent(prompt: &str, ctx: &CopilotContext) -> Option<CopilotPlan> {
    let q = prompt.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }

    let mut actions = Vec::new();
    let mut notes = Vec::new();

    if contains_token(&q, "asprs") || contains_token(&q, "classes") {
        actions.push(PccAction::SetColorMode {
            mode: ColorModeArg::Asprs,
        });
        notes.push("Switched to ASPRS classification lens");
    } else if contains_token(&q, "intensity")
        || contains_token(&q, "stripes")
        || contains_token(&q, "markings")
    {
        actions.push(PccAction::SetColorMode {
            mode: ColorModeArg::Intensity,
        });
        notes.push("Switched to Intensity lens");
    } else if contains_token(&q, "elevation") || contains_token(&q, "height") {
        actions.push(PccAction::SetColorMode {
            mode: ColorModeArg::Elevation,
        });
        notes.push("Switched to Elevation lens");
    } else if contains_token(&q, "rgb") || q.contains("true color") {
        actions.push(PccAction::SetColorMode {
            mode: ColorModeArg::Rgb,
        });
        notes.push("Switched to RGB lens");
    }

    if q.contains("top view") || q == "top" || q.contains("plan view") {
        actions.push(PccAction::SetCameraView {
            view: CameraViewArg::Top,
        });
        notes.push("Set Top / Plan view");
    } else if q.contains("front view") || q == "front" {
        actions.push(PccAction::SetCameraView {
            view: CameraViewArg::Front,
        });
        notes.push("Set Front elevation view");
    } else if contains_token(&q, "iso") || contains_token(&q, "isometric") {
        actions.push(PccAction::SetCameraView {
            view: CameraViewArg::Iso,
        });
        notes.push("Set Isometric view");
    } else if contains_token(&q, "fit") || q.contains("reset view") {
        actions.push(PccAction::SetCameraView {
            view: CameraViewArg::Fit,
        });
        notes.push("Fit full cloud extents");
    }

    // Match explicit QA flag IDs using strict token boundaries (so QA-001 never matches QA-0010).
    let mut matched_flag_id: Option<String> = None;
    for flag in &ctx.qa_flags {
        if contains_token(&q, &flag.id) {
            matched_flag_id = Some(flag.id.clone());
            actions.push(PccAction::FocusQaFlag {
                id: flag.id.clone(),
            });
            notes.push("Focused QA flag");
            break;
        }
    }

    if q.contains("sync") && q.contains("slice") {
        actions.push(PccAction::SetProfile {
            depth: None,
            sync_3d: Some(true),
            visible: Some(true),
        });
        notes.push("Synced 3D cyan slice to 2D profile");
    }

    // Never emit QA sign-off decisions from questions, negations, or without a matched known flag ID.
    let is_question_or_negation = q.contains('?')
        || q.starts_with("what ")
        || q.starts_with("why ")
        || q.starts_with("how ")
        || q.contains("don't")
        || q.contains("dont ")
        || q.contains("do not")
        || q.contains("never ")
        || q.contains(" not ");
    if !is_question_or_negation && matched_flag_id.is_some() {
        if q.starts_with("accept ") {
            actions.push(PccAction::AcceptQa);
            notes.push("Staged QA acceptance for confirmation");
        } else if q.starts_with("reject ") {
            actions.push(PccAction::RejectQa);
            notes.push("Staged QA rejection for confirmation");
        }
    }

    if q.contains("export") && q.contains("dxf") {
        actions.push(PccAction::ExportDxf);
        notes.push("Opened 3D DXF export");
    }

    if !actions.is_empty() {
        return Some(CopilotPlan {
            reply: format!("{} (offline quick-intent).", notes.join(" · ")),
            actions,
        });
    }

    // Pure Q&A fallback for CRS / point count questions
    if q.contains("crs") || q.contains("unit") || q.contains("coordinate") {
        return Some(CopilotPlan {
            reply: format!(
                "{} has {} pts in {} (units: {}).",
                ctx.cloud_name, ctx.point_count, ctx.crs.label, ctx.crs.units
            ),
            actions: Vec::new(),
        });
    }

    None
}

/// Only fall back to offline quick-intents when a local Ollama endpoint is genuinely
/// unreachable (DNS / connection refused), NEVER hiding timeouts or HTTP 4xx/5xx errors.
fn is_unreachable_transport_err(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::HostNotFound | ureq::Error::ConnectionFailed => true,
        ureq::Error::Io(io_err) => matches!(
            io_err.kind(),
            std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::AddrNotAvailable
        ),
        _ => false,
    }
}

fn run_cli_copilot(config: &CopilotConfig, prompt: &str, ctx_json: &str) -> Result<CopilotPlan> {
    let user_msg = format!(
        "Workspace context:\n{}\n\nUser request:\n{}",
        ctx_json, prompt
    );
    let output = match config.backend {
        CopilotBackend::GrokCli => {
            let mut cmd = std::process::Command::new("cursor-agent");
            cmd.args([
                "-p",
                &user_msg,
                "--system-prompt",
                SYSTEM_PROMPT,
                "--output-format",
                "plain",
                "--no-subagents",
                "--no-plan",
                "--tools",
                "",
            ]);
            if !config.model.is_empty() && config.model != "grok" {
                cmd.args(["-m", &config.model]);
            }
            cmd.output()
        }
        CopilotBackend::ClaudeCli => {
            let mut cmd = std::process::Command::new("claude");
            cmd.args([
                "-p",
                &user_msg,
                "--system-prompt",
                SYSTEM_PROMPT,
                "--model",
                &config.model,
                "--output-format",
                "text",
                "--tools",
                "",
            ]);
            cmd.output()
        }
        CopilotBackend::OpenAiCompat => unreachable!(),
    }
    .map_err(|e| PccError::InvalidData(format!("Failed to launch CLI copilot: {}", e)))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        return Err(PccError::InvalidData(format!(
            "CLI copilot error: {}",
            detail
        )));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_copilot_plan(&stdout)
}

/// Query the configured Foundation LLM backend (local Ollama HTTP, BYOK HTTPS, Grok CLI,
/// or Claude CLI) on a blocking worker thread.
pub fn run_copilot_query(
    config: &CopilotConfig,
    prompt: &str,
    ctx: &CopilotContext,
) -> Result<CopilotPlan> {
    let prompt = prompt.trim();
    if prompt.is_empty() {
        return Err(PccError::InvalidData("Empty Copilot prompt".into()));
    }
    let ctx_json = serde_json::to_string(ctx)?;

    if matches!(
        config.backend,
        CopilotBackend::GrokCli | CopilotBackend::ClaudeCli
    ) {
        return run_cli_copilot(config, prompt, &ctx_json);
    }

    config.validate_transport()?;

    let body = json!({
        "model": config.model,
        "temperature": 0.0,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT },
            { "role": "user", "content": format!("Workspace context:\n{}\n\nUser request:\n{}", ctx_json, prompt) }
        ]
    });

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(config.timeout_secs)))
        .build()
        .new_agent();

    let mut req = agent.post(&config.endpoint_url);
    if let Some(key) = &config.api_key {
        req = req.header("Authorization", &format!("Bearer {}", key));
    }

    match req.send_json(&body) {
        Ok(mut resp) => {
            let val: Value = resp.body_mut().read_json().map_err(|e| {
                PccError::InvalidData(format!("Invalid JSON from LLM endpoint: {}", e))
            })?;
            let content = val["choices"][0]["message"]["content"]
                .as_str()
                .ok_or_else(|| {
                    PccError::InvalidData("LLM response missing choices[0].message.content".into())
                })?;
            parse_copilot_plan(content)
        }
        Err(err) => {
            if config.is_local() && is_unreachable_transport_err(&err) {
                if let Some(mut plan) = fallback_parse_intent(prompt, ctx) {
                    plan.reply = format!(
                        "{} (Ollama unreachable at {})",
                        plan.reply, config.endpoint_url
                    );
                    return Ok(plan);
                }
            }
            Err(PccError::InvalidData(format!(
                "Copilot request failed ({}): {}",
                config.endpoint_url, err
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ctx() -> CopilotContext {
        CopilotContext {
            cloud_name: "demo_corridor.laz".into(),
            point_count: 135_000,
            crs: CrsInfo {
                label: "Local Metric".into(),
                units: "m".into(),
                wkt: None,
            },
            origin_world: [2_415_200.0, 1_842_600.0, 650.0],
            active_lens: "rgb".into(),
            profile_station_x: 0.0,
            profile_depth: 2.0,
            qa_flags: crate::QaQueue::demo_corridor_flags().flags,
        }
    }

    #[test]
    fn parses_valid_fenced_copilot_plan() {
        let raw = r#"```json
        {
          "reply": "Switching to ASPRS and focusing QA-001.",
          "actions": [
            {"type": "SetColorMode", "mode": "asprs"},
            {"type": "FocusQaFlag", "id": "QA-001"},
            {"type": "StepProfile", "delta": 5.0}
          ]
        }
        ```"#;
        let plan = parse_copilot_plan(raw).unwrap();
        assert_eq!(plan.actions.len(), 3);
        assert_eq!(
            plan.actions[0],
            PccAction::SetColorMode {
                mode: ColorModeArg::Asprs
            }
        );
    }

    #[test]
    fn rejects_unknown_action_and_extra_fields_and_bad_depth() {
        let unknown = r#"{"reply":"ok","actions":[{"type":"DeleteDisk"}]}"#;
        assert!(parse_copilot_plan(unknown).is_err());

        let extra = r#"{"reply":"ok","actions":[],"sneaky":true}"#;
        assert!(parse_copilot_plan(extra).is_err());

        let bad_depth = r#"{"reply":"ok","actions":[{"type":"SetProfile","depth":-5.0,"sync_3d":null,"visible":null}]}"#;
        assert!(parse_copilot_plan(bad_depth).is_err());
    }

    #[test]
    fn offline_fallback_handles_common_surveyor_intents() {
        let ctx = sample_ctx();
        let plan = fallback_parse_intent("switch to intensity and fly to QA-002", &ctx).unwrap();
        assert_eq!(plan.actions.len(), 2);
        assert_eq!(
            plan.actions[0],
            PccAction::SetColorMode {
                mode: ColorModeArg::Intensity
            }
        );
        assert_eq!(
            plan.actions[1],
            PccAction::FocusQaFlag {
                id: "QA-002".into()
            }
        );
    }

    #[test]
    fn fallback_does_not_emit_qa_decision_for_question_or_negation() {
        let ctx = sample_ctx();
        assert!(fallback_parse_intent("what does reject mean?", &ctx).is_none());
        let neg = fallback_parse_intent("don't accept QA-001", &ctx);
        if let Some(p) = neg {
            assert!(!p.actions.contains(&PccAction::AcceptQa));
            assert!(!p.actions.contains(&PccAction::RejectQa));
        }
    }

    #[test]
    fn fallback_accept_unknown_id_emits_no_qa_decision() {
        let ctx = sample_ctx();
        assert!(fallback_parse_intent("accept QA-999", &ctx).is_none());
        assert!(fallback_parse_intent("reject QA-999", &ctx).is_none());
    }

    #[test]
    fn is_local_rejects_lookalike_hosts_and_blocks_cleartext_remote_api_key() {
        for bad_url in [
            "http://127.0.0.1.evil.com/v1/chat/completions",
            "http://localhost.attacker.net/v1/chat/completions",
            "http://127.0.0.1@evil.com/v1/chat/completions",
            "http://evil.com#@127.0.0.1",
            "HTTP://evil.com/v1/chat/completions",
        ] {
            let cfg = CopilotConfig {
                backend: CopilotBackend::OpenAiCompat,
                endpoint_url: bad_url.into(),
                model: "m".into(),
                api_key: Some("secret".into()),
                timeout_secs: 5,
            };
            assert!(!cfg.is_local(), "should not be local: {}", bad_url);
            assert!(
                cfg.validate_transport().is_err(),
                "should reject cleartext key for: {}",
                bad_url
            );
        }

        let local = CopilotConfig {
            backend: CopilotBackend::OpenAiCompat,
            endpoint_url: "http://127.0.0.1:11434/v1/chat/completions".into(),
            model: "llama3.2".into(),
            api_key: None,
            timeout_secs: 5,
        };
        assert!(local.is_local());
        assert!(local.validate_transport().is_ok());

        // HTTP 401/404/500 and Timeout must NOT be treated as unreachable transport errors.
        assert!(!is_unreachable_transport_err(&ureq::Error::StatusCode(401)));
        assert!(!is_unreachable_transport_err(&ureq::Error::StatusCode(404)));
        assert!(!is_unreachable_transport_err(&ureq::Error::Timeout(
            ureq::Timeout::Global
        )));
        assert!(is_unreachable_transport_err(&ureq::Error::ConnectionFailed));
    }

    #[test]
    fn fallback_flag_id_and_keywords_require_exact_token_boundaries() {
        let mut ctx = sample_ctx();
        let mut flag10 = ctx.qa_flags[0].clone();
        flag10.id = "QA-0010".into();
        ctx.qa_flags.push(flag10);

        // "QA-0010" must match QA-0010, NOT QA-001.
        let p = fallback_parse_intent("focus QA-0010", &ctx).unwrap();
        assert_eq!(
            p.actions,
            vec![PccAction::FocusQaFlag {
                id: "QA-0010".into()
            }]
        );
        // "revision" / "profit" / "classify" must NOT trigger iso/fit/asprs.
        assert!(fallback_parse_intent("check revision profit classify", &ctx).is_none());
    }
}
