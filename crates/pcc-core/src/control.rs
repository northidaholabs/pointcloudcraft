use crate::{PccError, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Default local loopback port for the PointCloudCraft Desktop Control Protocol.
/// Strictly bound to `127.0.0.1` — never exposed on non-loopback network interfaces.
pub const DEFAULT_CONTROL_PORT: u16 = 17420;
/// Maximum single JSON-RPC request line size (64 KiB) to prevent memory exhaustion.
pub const MAX_CONTROL_LINE_BYTES: usize = 64 * 1024;
/// Maximum single JSON-RPC response line size read by local control clients (4 MiB).
pub const MAX_CONTROL_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

/// Normalize shorthand control RPC method names (e.g. `"state"` -> `"pcc.state"`,
/// `"open"` -> `"pcc.open"`) so both CLI shorthand and canonical JSON-RPC names resolve identically.
pub fn normalize_control_method(method: &str) -> String {
    let trimmed = method.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let normalized = if trimmed.contains('.') {
        trimmed.to_string()
    } else {
        format!("pcc.{}", trimmed)
    };
    match normalized.as_str() {
        "pcc.extract-native" => "pcc.extract_native".to_string(),
        "pcc.x9-status" => "pcc.x9_status".to_string(),
        "pcc.x9-sync" => "pcc.x9_sync".to_string(),
        _ => normalized,
    }
}

/// Parse `pcc ctl <method> [params]` arguments into a JSON object.
/// Supports both full JSON object parameters (`'{"path":"..."}'`) and ergonomic
/// positional shorthand (`pcc ctl open /path/to/file.laz`, `pcc ctl open demo`,
/// `pcc ctl screenshot /tmp/shot.png`, `pcc ctl extract corridor`).
pub fn parse_ctl_params(normalized_method: &str, raw_params: &str) -> Result<Value> {
    let trimmed = raw_params.trim();
    if trimmed.is_empty() {
        return Ok(json!({}));
    }
    if !trimmed.starts_with('{') {
        match normalized_method {
            "pcc.open" => {
                if trimmed.eq_ignore_ascii_case("demo") {
                    return Ok(json!({ "demo": true }));
                }
                return Ok(json!({ "path": trimmed }));
            }
            "pcc.screenshot" => {
                return Ok(json!({ "out": trimmed }));
            }
            "pcc.save_workspace" | "pcc.load_workspace" => {
                return Ok(json!({ "path": trimmed }));
            }
            "pcc.extract" | "pcc.run_ai" => {
                return Ok(json!({ "workflow": trimmed }));
            }
            "pcc.extract_native" => {
                let lower = trimmed.to_ascii_lowercase();
                if lower.ends_with(".las")
                    || lower.ends_with(".laz")
                    || lower.ends_with(".tzf")
                    || lower.ends_with(".ply")
                {
                    return Ok(json!({ "cloud_path": trimmed }));
                }
                return Ok(json!({ "out_dxf": trimmed }));
            }
            "pcc.x9_status" => {
                if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                    return Ok(json!({ "bridge_url": trimmed, "refresh": true }));
                }
            }
            "pcc.x9_sync" => {
                return Ok(json!({ "project_id": trimmed }));
            }
            "pcc.adapt" => {
                return Ok(json!({ "adapter_name": trimmed }));
            }
            _ => {}
        }
    }
    let val: Value = serde_json::from_str(trimmed)?;
    if !val.is_object() {
        return Err(PccError::InvalidData(
            "Control RPC params must be a JSON object".into(),
        ));
    }
    Ok(val)
}

pub fn control_port_from_env() -> u16 {
    std::env::var("PCC_CONTROL_PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(DEFAULT_CONTROL_PORT)
}

/// Path to the per-user 0600 session token file for the local Desktop Control Protocol.
/// Requires `$XDG_RUNTIME_DIR` on Unix (refuses shared world-writable `/tmp` fallback).
pub fn control_token_path() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed).join("pointcloudcraft.token"));
        }
    }
    #[cfg(unix)]
    {
        Err(PccError::InvalidData(
            "XDG_RUNTIME_DIR is not set; refusing to place control token in shared /tmp".into(),
        ))
    }
    #[cfg(not(unix))]
    {
        Ok(std::env::temp_dir().join("pointcloudcraft.token"))
    }
}

/// Generate a cryptographically random 32-byte hex session token from OS randomness
/// (`getrandom`) and write it atomically with mode `0600` on Unix.
pub fn create_and_write_control_token() -> Result<String> {
    let path = control_token_path()?;
    write_control_token_to_path(&path)
}

pub fn write_control_token_to_path(path: &Path) -> Result<String> {
    let mut entropy = [0u8; 32];
    getrandom::fill(&mut entropy).map_err(|e| {
        PccError::InvalidData(format!(
            "OS randomness failure generating control token: {}",
            e
        ))
    })?;
    let token = hex::encode(entropy);

    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        if let Ok(meta) = std::fs::symlink_metadata(path) {
            // Refuse to follow symlinks or clobber a non-0600 file created by another user.
            if meta.file_type().is_symlink() || (meta.mode() & 0o077) != 0 {
                return Err(PccError::InvalidData(format!(
                    "Refusing unsafe pre-existing token path: {}",
                    path.display()
                )));
            }
            let _ = std::fs::remove_file(path);
        }
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(token.as_bytes())?;
        f.flush()?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, &token)?;
    }
    Ok(token)
}

pub fn read_control_token() -> Result<String> {
    let path = control_token_path()?;
    let tok = std::fs::read_to_string(&path).map_err(|e| {
        PccError::InvalidData(format!(
            "Could not read control token at {} ({}). Is pointcloudcraft running?",
            path.display(),
            e
        ))
    })?;
    Ok(tok.trim().to_string())
}

/// Validate a `pcc.screenshot` destination path: must be absolute, end in `.png`,
/// and must not already exist (actual write uses `create_new(true)` to avoid TOCTOU).
pub fn validate_screenshot_path(out: &str) -> Result<PathBuf> {
    let p = Path::new(out);
    if !p.is_absolute() {
        return Err(PccError::InvalidData(
            "Screenshot output path must be an absolute .png path".into(),
        ));
    }
    let is_png = p
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if !is_png {
        return Err(PccError::InvalidData(
            "Screenshot output path must have a .png extension".into(),
        ));
    }
    if p.exists() {
        return Err(PccError::InvalidData(format!(
            "Refusing to overwrite existing file: {}",
            p.display()
        )));
    }
    Ok(p.to_path_buf())
}

/// Send an authenticated JSON-RPC 2.0 request to a live `pointcloudcraft` window on `127.0.0.1:<port>`.
pub fn send_control_request(port: u16, method: &str, params: Value) -> Result<Value> {
    let token = read_control_token()?;
    send_control_request_with_token(port, &token, method, params)
}

pub const CONTROL_CLIENT_DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);
pub const CONTROL_CLIENT_LONG_TIMEOUT: Duration = Duration::from_secs(600);

pub fn control_client_read_timeout(canonical_method: &str) -> Duration {
    match canonical_method {
        "pcc.play_camera_path" | "pcc.export_flythrough" => CONTROL_CLIENT_LONG_TIMEOUT,
        _ => CONTROL_CLIENT_DEFAULT_TIMEOUT,
    }
}

/// Send an authenticated JSON-RPC 2.0 request using an explicit session token.
pub fn send_control_request_with_token(
    port: u16,
    token: &str,
    method: &str,
    params: Value,
) -> Result<Value> {
    let canonical_method = normalize_control_method(method);
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).map_err(|e| {
        PccError::InvalidData(format!(
            "Could not connect to live PointCloudCraft window on 127.0.0.1:{} ({}). Is pointcloudcraft running?",
            port, e
        ))
    })?;
    stream.set_read_timeout(Some(control_client_read_timeout(&canonical_method)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;

    let req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "token": token,
        "method": canonical_method,
        "params": params
    });
    writeln!(stream, "{}", req)?;
    stream.flush()?;

    let mut line = String::new();
    let mut reader = BufReader::new(stream.take(MAX_CONTROL_RESPONSE_BYTES as u64));
    reader.read_line(&mut line)?;
    if line.trim().is_empty() {
        return Err(PccError::InvalidData(
            "Empty response from PointCloudCraft control socket".into(),
        ));
    }
    let resp: Value = serde_json::from_str(&line)?;
    if let Some(err) = resp.get("error") {
        let msg = err["message"].as_str().unwrap_or("Control RPC error");
        return Err(PccError::InvalidData(msg.to_string()));
    }
    Ok(resp.get("result").cloned().unwrap_or(Value::Null))
}

/// Parse and authenticate an incoming JSON-RPC 2.0 line on the desktop control socket.
/// Rejects HTTP verbs / non-JSON lines immediately (caller MUST close the socket on `Err`
/// to prevent browser cross-protocol `fetch(..., {mode:'no-cors'})` attacks).
pub fn parse_control_line(
    line: &str,
    expected_token: &str,
) -> std::result::Result<(Value, String, Value), Value> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('{') {
        return Err(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": { "code": -32700, "message": "Parse error: expected JSON object" }
        }));
    }
    let req: Value = serde_json::from_str(trimmed).map_err(|_| {
        json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": { "code": -32700, "message": "Parse error" }
        })
    })?;
    if !req.is_object() {
        return Err(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": { "code": -32600, "message": "Invalid Request" }
        }));
    }
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let provided = req.get("token").and_then(|t| t.as_str()).unwrap_or("");
    if provided != expected_token || expected_token.is_empty() {
        return Err(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32001, "message": "Unauthorized: invalid control token" }
        }));
    }
    let Some(method) = req.get("method").and_then(|m| m.as_str()) else {
        return Err(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32600, "message": "Invalid Request: missing method" }
        }));
    };
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));
    if !params.is_object() {
        return Err(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32602, "message": "Invalid params: expected object" }
        }));
    }
    Ok((id, normalize_control_method(method), params))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_line_parser_enforces_token_and_rejects_http_cross_protocol() {
        let tok = "test-secret-token";
        let (id, method, params) = parse_control_line(
            r#"{"jsonrpc":"2.0","id":3,"token":"test-secret-token","method":"pcc.state","params":{}}"#,
            tok,
        )
        .unwrap();
        assert_eq!(id, 3);
        assert_eq!(method, "pcc.state");
        assert!(params.is_object());

        // Cross-protocol browser POST request must fail immediately on the first line.
        let http_err = parse_control_line("POST / HTTP/1.1\r\n", tok).unwrap_err();
        assert_eq!(http_err["error"]["code"], -32700);

        // Missing or wrong token must return -32001 Unauthorized.
        let unauth = parse_control_line(
            r#"{"jsonrpc":"2.0","id":4,"method":"pcc.state","params":{}}"#,
            tok,
        )
        .unwrap_err();
        assert_eq!(unauth["error"]["code"], -32001);

        let bad_params = parse_control_line(
            r#"{"jsonrpc":"2.0","id":5,"token":"test-secret-token","method":"pcc.open","params":"x"}"#,
            tok,
        )
        .unwrap_err();
        assert_eq!(bad_params["error"]["code"], -32602);
    }

    #[test]
    fn screenshot_path_validation_requires_absolute_png_and_refuses_overwrite() {
        assert!(validate_screenshot_path("relative.png").is_err());
        assert!(validate_screenshot_path("/home/jim/.bashrc").is_err());
        assert!(validate_screenshot_path("/tmp/not_a_png.txt").is_err());

        let existing = std::env::temp_dir().join("pcc_existing_test.png");
        std::fs::write(&existing, b"existing").unwrap();
        assert!(validate_screenshot_path(&existing.display().to_string()).is_err());
        let _ = std::fs::remove_file(&existing);

        assert!(validate_screenshot_path(&existing.display().to_string()).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn write_control_token_refuses_world_readable_preexisting_file() {
        use std::os::unix::fs::PermissionsExt;
        let p = std::env::temp_dir().join("pcc_unsafe_0644.token");
        let _ = std::fs::remove_file(&p);
        std::fs::write(&p, b"attacker").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();

        assert!(write_control_token_to_path(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }

    #[cfg(unix)]
    #[test]
    fn write_control_token_refuses_symlink() {
        let dir = std::env::temp_dir();
        let target = dir.join("pcc_symlink_target.txt");
        let link = dir.join("pcc_symlink_test.token");
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_file(&target);
        std::fs::write(&target, b"untouched").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        assert!(write_control_token_to_path(&link).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "untouched");

        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_file(&target);
    }

    #[test]
    fn write_control_token_generates_unique_os_random_tokens() {
        let p1 = std::env::temp_dir().join("pcc_rand_tok_1.token");
        let p2 = std::env::temp_dir().join("pcc_rand_tok_2.token");
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);

        let t1 = write_control_token_to_path(&p1).unwrap();
        let t2 = write_control_token_to_path(&p2).unwrap();
        assert_eq!(t1.len(), 64);
        assert_eq!(t2.len(), 64);
        assert_ne!(t1, t2);

        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn normalize_method_and_parse_ctl_params_handle_shorthand_and_json() {
        assert_eq!(normalize_control_method("state"), "pcc.state");
        assert_eq!(normalize_control_method("pcc.state"), "pcc.state");
        assert_eq!(normalize_control_method(" open "), "pcc.open");
        assert_eq!(normalize_control_method(""), "");

        let (_, method, _) = parse_control_line(
            r#"{"jsonrpc":"2.0","id":9,"token":"tok","method":"state","params":{}}"#,
            "tok",
        )
        .unwrap();
        assert_eq!(method, "pcc.state");

        assert_eq!(
            parse_ctl_params("pcc.open", "/data/corridor.laz").unwrap(),
            json!({ "path": "/data/corridor.laz" })
        );
        assert_eq!(
            parse_ctl_params("pcc.open", "demo").unwrap(),
            json!({ "demo": true })
        );
        assert_eq!(
            parse_ctl_params("pcc.open", r#"{"path":"/data/corridor.laz"}"#).unwrap(),
            json!({ "path": "/data/corridor.laz" })
        );
        assert_eq!(
            parse_ctl_params("pcc.screenshot", "/tmp/shot.png").unwrap(),
            json!({ "out": "/tmp/shot.png" })
        );
        assert_eq!(
            parse_ctl_params("pcc.extract", "corridor").unwrap(),
            json!({ "workflow": "corridor" })
        );
        assert_eq!(
            normalize_control_method("extract-native"),
            "pcc.extract_native"
        );
        assert_eq!(
            normalize_control_method("extract_native"),
            "pcc.extract_native"
        );
        assert_eq!(
            normalize_control_method("pcc.extract-native"),
            "pcc.extract_native"
        );
        assert_eq!(
            parse_ctl_params("pcc.extract_native", "/tmp/out.dxf").unwrap(),
            json!({ "out_dxf": "/tmp/out.dxf" })
        );
        assert_eq!(
            parse_ctl_params("pcc.extract_native", "/data/site.laz").unwrap(),
            json!({ "cloud_path": "/data/site.laz" })
        );
        assert_eq!(parse_ctl_params("pcc.state", "{}").unwrap(), json!({}));
        assert!(parse_ctl_params("pcc.state", "not-json").is_err());
        assert!(parse_ctl_params("pcc.view", "[1,2,3]").is_err());
    }
}
