//! Static + live stdio parity test between `pcc-ui` control RPCs (`pcc.*`)
//! and `pcc-cli` MCP tools (`pcc_*`) across all non-test source modules.

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const INTERNAL_ONLY_RPCS: &[&str] = &["pcc.ping", "pcc.activity"];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve repo root")
}

fn collect_non_test_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).expect("read src dir");
    for entry in entries {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if matches!(name, "tests" | "benches" | "examples") {
                continue;
            }
            collect_non_test_rs_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "tests.rs" || name.ends_with("_tests.rs") || name.starts_with("test_") {
                continue;
            }
            out.push(path);
        }
    }
}

/// Strip `//` and nested `/* */` comments while preserving string literals and newlines.
fn strip_comments_preserve_strings(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'/' && next == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && next == b'*' {
            let mut depth = 1usize;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            out.push(' ');
            continue;
        }
        if b == b'r' || (b == b'b' && next == b'r') {
            let raw_start = if b == b'b' { i + 1 } else { i };
            let mut j = raw_start + 1;
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let end_delim = format!("\"{}", "#".repeat(hashes));
                let rest = &src[j + 1..];
                let end_idx = rest
                    .find(&end_delim)
                    .map(|p| j + 1 + p + end_delim.len())
                    .unwrap_or(src.len());
                out.push_str(&src[i..end_idx]);
                i = end_idx;
                continue;
            }
        }
        if b == b'"' || (b == b'b' && next == b'"') {
            let start = i;
            i += if b == b'b' { 2 } else { 1 };
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&src[start..i.min(src.len())]);
            continue;
        }
        let ch = src[i..].chars().next().expect("valid utf-8 char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Remove `#[cfg(test)]` items (modules, functions, impls) from comment-stripped source.
fn strip_cfg_test_items(src: &str) -> String {
    let cleaned = strip_comments_preserve_strings(src);
    let mut out = String::with_capacity(cleaned.len());
    let mut i = 0;
    while i < cleaned.len() {
        let rest = &cleaned[i..];
        if let Some(after_attr) = rest.strip_prefix("#[cfg(test)]") {
            let mut j = i + (rest.len() - after_attr.len());
            let bytes = cleaned.as_bytes();
            while j < bytes.len() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'#' {
                    let mut bracket_depth = 0i32;
                    while j < bytes.len() {
                        if bytes[j] == b'[' {
                            bracket_depth += 1;
                        } else if bytes[j] == b']' {
                            bracket_depth -= 1;
                            if bracket_depth <= 0 {
                                j += 1;
                                break;
                            }
                        }
                        j += 1;
                    }
                    continue;
                }
                break;
            }
            let mut brace_depth = 0i32;
            let mut started = false;
            while j < bytes.len() {
                if bytes[j] == b'{' {
                    brace_depth += 1;
                    started = true;
                } else if bytes[j] == b'}' {
                    brace_depth -= 1;
                    if started && brace_depth <= 0 {
                        j += 1;
                        break;
                    }
                } else if bytes[j] == b';' && !started {
                    j += 1;
                    break;
                }
                j += 1;
            }
            i = j;
            continue;
        }
        let ch = rest.chars().next().expect("valid utf-8 char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn read_combined_non_test_src(dir: &Path) -> String {
    let mut files = Vec::new();
    collect_non_test_rs_files(dir, &mut files);
    files.sort();
    let mut combined = String::new();
    for path in files {
        let raw = std::fs::read_to_string(&path).expect("read rs file");
        let stripped = strip_cfg_test_items(&raw);
        if stripped.contains("#![cfg(test)]") {
            continue;
        }
        combined.push_str(&stripped);
        combined.push('\n');
    }
    combined
}

fn is_valid_ident_token(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn extract_quoted_tokens_with_prefix(text: &str, prefix: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find('"') {
        let after_open = &rest[pos + 1..];
        let Some(end) = after_open.find('"') else {
            break;
        };
        let lit = &after_open[..end];
        if let Some(suffix) = lit.strip_prefix(prefix) {
            if is_valid_ident_token(suffix) {
                out.push(lit.to_string());
            }
        }
        rest = &after_open[end + 1..];
    }
    out
}

fn strip_prefix_guards(lhs: &str) -> String {
    let mut cleaned = lhs.to_string();
    for fn_name in ["starts_with", "strip_prefix"] {
        while let Some(pos) = cleaned.find(fn_name) {
            let after = &cleaned[pos + fn_name.len()..];
            let ws_len = after.len() - after.trim_start().len();
            let after_ws = &after[ws_len..];
            if !after_ws.starts_with('(') {
                break;
            }
            let Some(close_rel) = after_ws.find(')') else {
                break;
            };
            let end = pos + fn_name.len() + ws_len + close_rel + 1;
            cleaned.replace_range(pos..end, " ");
        }
    }
    cleaned
}

fn extract_ui_rpcs(ui_src: &str) -> BTreeSet<String> {
    let mut rpcs = BTreeSet::new();
    for line in ui_src.lines() {
        if let Some((lhs, _)) = line.split_once("=>") {
            if lhs.contains("pcc.") {
                let sanitized = strip_prefix_guards(lhs);
                for tok in extract_quoted_tokens_with_prefix(&sanitized, "pcc.") {
                    if !tok.ends_with('_') {
                        rpcs.insert(tok);
                    }
                }
            }
        }
    }
    let mut rest = ui_src;
    while let Some(pos) = rest.find("==") {
        let after = rest[pos + 2..].trim_start();
        if let Some(after_quote) = after.strip_prefix("\"pcc.") {
            if let Some(end) = after_quote.find('"') {
                let suffix = &after_quote[..end];
                if is_valid_ident_token(suffix) && !suffix.ends_with('_') {
                    rpcs.insert(format!("pcc.{suffix}"));
                }
            }
        }
        rest = &rest[pos + 2..];
    }
    rpcs
}

/// Extract all `send_control_request(..., "pcc.<name>", ...)` targets across single- or multi-line calls.
fn extract_cli_rpcs(cli_src: &str) -> BTreeSet<String> {
    let mut rpcs = BTreeSet::new();
    let mut rest = cli_src;
    let needle = "send_control_request";
    while let Some(pos) = rest.find(needle) {
        let after = rest[pos + needle.len()..].trim_start();
        if let Some(after_paren) = after.strip_prefix('(') {
            if let Some(comma) = after_paren.find(',') {
                let after_arg1 = after_paren[comma + 1..].trim_start();
                if let Some(after_quote) = after_arg1.strip_prefix("\"pcc.") {
                    if let Some(end) = after_quote.find('"') {
                        let suffix = &after_quote[..end];
                        if is_valid_ident_token(suffix) {
                            rpcs.insert(format!("pcc.{suffix}"));
                        }
                    }
                }
            }
        }
        rest = &rest[pos + needle.len()..];
    }
    rpcs
}

fn extract_mcp_listed(cli_src: &str) -> BTreeSet<String> {
    let mut listed = BTreeSet::new();
    let mut rest = cli_src;
    while let Some(pos) = rest.find("\"name\"") {
        let after = rest[pos + 6..].trim_start();
        if let Some(after_colon) = after.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(after_quote) = val.strip_prefix("\"pcc_") {
                if let Some(end) = after_quote.find('"') {
                    let suffix = &after_quote[..end];
                    if is_valid_ident_token(suffix) {
                        listed.insert(format!("pcc_{suffix}"));
                    }
                }
            }
        }
        rest = &rest[pos + 6..];
    }
    listed
}

fn extract_mcp_handled(cli_src: &str) -> BTreeSet<String> {
    let mut handled = BTreeSet::new();
    for line in cli_src.lines() {
        if let Some((lhs, _)) = line.split_once("=>") {
            if lhs.contains("pcc_") {
                for tok in extract_quoted_tokens_with_prefix(lhs, "pcc_") {
                    handled.insert(tok);
                }
            }
        }
    }
    handled
}

fn query_live_mcp_tools() -> BTreeMap<String, Value> {
    let bin = env!("CARGO_BIN_EXE_pcc");
    let mut child = Command::new(bin)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn pcc mcp");
    {
        let stdin = child.stdin.as_mut().expect("mcp stdin");
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{{}}}}"#
        )
        .expect("write tools/list");
        stdin.flush().expect("flush tools/list");
    }
    let stdout = child.stdout.take().expect("mcp stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read tools/list line");
    drop(child.stdin.take());
    let status = child.wait().expect("wait pcc mcp");
    assert!(status.success(), "pcc mcp exited with {status}");

    let resp: Value = serde_json::from_str(&line).expect("parse tools/list JSON");
    let tools = resp["result"]["tools"]
        .as_array()
        .expect("result.tools array");
    let mut by_name = BTreeMap::new();
    for tool in tools {
        let name = tool["name"].as_str().expect("tool name").to_string();
        by_name.insert(name, tool.clone());
    }
    by_name
}

#[test]
fn scanner_ignores_prefix_guards_and_detects_missing_ui_rpc() {
    let synthetic_ui = r#"
        match method {
            "pcc.open" => {}
            "pcc.unwrapped_demo" => {}
            other if other.starts_with("pcc.scene_") => self.handle_scene(other),
            "pcc.scene_list" => {}
            _ => {}
        }
    "#;
    let synthetic_cli = r#"
        "pcc_live_open" => send_control_request(
            port,
            "pcc.open",
            json!({}),
        ),
        "pcc_scene_list" => send_control_request(port, "pcc.scene_list", json!({})),
    "#;
    let ui_rpcs = extract_ui_rpcs(synthetic_ui);
    assert!(!ui_rpcs.contains("pcc.scene_"));
    assert!(ui_rpcs.contains("pcc.scene_list"));
    assert!(ui_rpcs.contains("pcc.unwrapped_demo"));

    let cli_rpcs = extract_cli_rpcs(synthetic_cli);
    assert!(cli_rpcs.contains("pcc.open"));
    assert!(cli_rpcs.contains("pcc.scene_list"));

    let missing: Vec<_> = ui_rpcs.difference(&cli_rpcs).cloned().collect();
    assert_eq!(missing, vec!["pcc.unwrapped_demo".to_string()]);
}

#[test]
fn all_ui_rpcs_have_cli_mcp_wrappers_and_valid_schemas() {
    let root = repo_root();
    let ui_src = read_combined_non_test_src(&root.join("crates/pcc-ui/src"));
    let cli_src = read_combined_non_test_src(&root.join("crates/pcc-cli/src"));

    let ui_rpcs = extract_ui_rpcs(&ui_src);
    let cli_rpcs = extract_cli_rpcs(&cli_src);
    let internal: BTreeSet<String> = INTERNAL_ONLY_RPCS.iter().map(|s| s.to_string()).collect();

    assert!(
        !ui_rpcs.contains("pcc.scene_"),
        "prefix guard pcc.scene_ must not be treated as a concrete RPC"
    );

    let ui_missing_in_cli: Vec<_> = ui_rpcs
        .difference(&cli_rpcs)
        .filter(|r| !internal.contains(*r))
        .cloned()
        .collect();
    assert!(
        ui_missing_in_cli.is_empty(),
        "UI RPCs missing MCP wrapper in crates/pcc-cli/src: {ui_missing_in_cli:?}"
    );

    let cli_missing_in_ui: Vec<_> = cli_rpcs.difference(&ui_rpcs).cloned().collect();
    assert!(
        cli_missing_in_ui.is_empty(),
        "CLI calls UI RPCs with no handler in crates/pcc-ui/src: {cli_missing_in_ui:?}"
    );

    let mcp_listed = extract_mcp_listed(&cli_src);
    let mcp_handled = extract_mcp_handled(&cli_src);
    let listed_not_handled: Vec<_> = mcp_listed.difference(&mcp_handled).cloned().collect();
    let handled_not_listed: Vec<_> = mcp_handled.difference(&mcp_listed).cloned().collect();
    assert!(
        listed_not_handled.is_empty(),
        "MCP tools listed in tools/list but missing match arm: {listed_not_handled:?}"
    );
    assert!(
        handled_not_listed.is_empty(),
        "MCP tools handled in match arm but missing from tools/list: {handled_not_listed:?}"
    );

    let live_tools = query_live_mcp_tools();
    let live_names: BTreeSet<String> = live_tools.keys().cloned().collect();
    assert_eq!(
        live_names, mcp_listed,
        "live tools/list names differ from static pcc-cli scan"
    );

    for (name, tool) in &live_tools {
        let desc = tool["description"].as_str().unwrap_or("");
        assert!(!desc.trim().is_empty(), "tool {name} has empty description");
        assert_eq!(
            tool["inputSchema"]["type"].as_str(),
            Some("object"),
            "tool {name} inputSchema.type must be 'object'"
        );
    }

    let mutate_desc = live_tools["pcc_scene_mutate"]["description"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(
        mutate_desc.contains("destructive") && mutate_desc.contains("delete"),
        "pcc_scene_mutate must clearly describe destructive delete behavior: {mutate_desc}"
    );

    for (name, keywords) in [
        ("pcc_export_ifc", &["export", ".ifc"][..]),
        ("pcc_export_bcf", &["export", ".bcfzip"][..]),
        ("pcc_export_raster", &["export", "geotiff"][..]),
        ("pcc_export_sim", &["export", "out_dir"][..]),
        ("pcc_export_survey", &["export", "receipt.json"][..]),
        ("pcc_export_flythrough", &["export", ".mp4"][..]),
    ] {
        let desc = live_tools[name]["description"]
            .as_str()
            .unwrap_or("")
            .to_ascii_lowercase();
        for kw in keywords {
            assert!(
                desc.contains(kw),
                "file-writing tool {name} description missing {kw:?}: {desc}"
            );
        }
    }

    for cam_tool in [
        "pcc_get_camera",
        "pcc_set_camera",
        "pcc_list_viewpoints",
        "pcc_add_viewpoint",
        "pcc_update_viewpoint",
        "pcc_delete_viewpoint",
        "pcc_play_camera_path",
        "pcc_stop_camera_path",
        "pcc_export_flythrough",
    ] {
        assert!(
            live_tools.contains_key(cam_tool),
            "missing required camera/flythrough MCP tool {cam_tool}"
        );
    }
    let del_vp_desc = live_tools["pcc_delete_viewpoint"]["description"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(
        del_vp_desc.contains("destructive") && del_vp_desc.contains("delete"),
        "pcc_delete_viewpoint must clearly describe destructive delete behavior: {del_vp_desc}"
    );
}
