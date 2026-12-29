use std::io::Read;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_pointcloudcraft");
const TIMEOUT: Duration = Duration::from_secs(5);

struct CmdOutput {
    status_code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run_bin(args: &[&str]) -> CmdOutput {
    let mut cmd = Command::new(BIN);
    cmd.args(args)
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn {BIN} {args:?}: {e}"));

    let deadline = Instant::now() + TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "pointcloudcraft {args:?} timed out after {TIMEOUT:?} (likely launched GUI instead of exiting)"
                    );
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("failed waiting on pointcloudcraft {args:?}: {e}");
            }
        }
    };

    let mut stdout = String::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut stdout);
    }
    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }

    CmdOutput {
        status_code: status.code(),
        stdout,
        stderr,
    }
}

#[test]
fn pointcloudcraft_version_long_prints_and_exits_zero() {
    let out = run_bin(&["--version"]);
    assert_eq!(out.status_code, Some(0), "stderr: {}", out.stderr);
    assert_eq!(
        out.stdout.trim(),
        format!("pointcloudcraft {}", env!("CARGO_PKG_VERSION"))
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr, got: {}",
        out.stderr
    );
}

#[test]
fn pointcloudcraft_version_short_prints_and_exits_zero() {
    let out = run_bin(&["-V"]);
    assert_eq!(out.status_code, Some(0), "stderr: {}", out.stderr);
    assert_eq!(
        out.stdout.trim(),
        format!("pointcloudcraft {}", env!("CARGO_PKG_VERSION"))
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr, got: {}",
        out.stderr
    );
}

#[test]
fn pointcloudcraft_help_long_prints_usage_and_exits_zero() {
    let out = run_bin(&["--help"]);
    assert_eq!(out.status_code, Some(0), "stderr: {}", out.stderr);
    assert!(
        out.stdout
            .contains("Usage: pointcloudcraft [OPTIONS] [PATH]"),
        "stdout: {}",
        out.stdout
    );
    assert!(
        out.stdout.contains("--screenshot"),
        "stdout: {}",
        out.stdout
    );
    assert!(out.stdout.contains("--version"), "stdout: {}", out.stdout);
    assert!(out.stdout.contains("--help"), "stdout: {}", out.stdout);
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr, got: {}",
        out.stderr
    );
}

#[test]
fn pointcloudcraft_help_short_prints_usage_and_exits_zero() {
    let out = run_bin(&["-h"]);
    assert_eq!(out.status_code, Some(0), "stderr: {}", out.stderr);
    assert!(
        out.stdout
            .contains("Usage: pointcloudcraft [OPTIONS] [PATH]"),
        "stdout: {}",
        out.stdout
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr, got: {}",
        out.stderr
    );
}

#[test]
fn pointcloudcraft_unknown_flag_exits_nonzero_without_launching_gui() {
    let out = run_bin(&["--not-a-real-flag"]);
    assert_eq!(
        out.status_code,
        Some(2),
        "stdout: {} stderr: {}",
        out.stdout,
        out.stderr
    );
    assert!(
        out.stderr.contains("unexpected argument"),
        "stderr: {}",
        out.stderr
    );
    assert!(out.stderr.contains("--help"), "stderr: {}", out.stderr);
}

#[test]
fn pointcloudcraft_screenshot_missing_value_exits_nonzero() {
    let out = run_bin(&["--screenshot"]);
    assert_eq!(
        out.status_code,
        Some(2),
        "stdout: {} stderr: {}",
        out.stdout,
        out.stderr
    );
    assert!(
        out.stderr.contains("--screenshot"),
        "stderr: {}",
        out.stderr
    );
}
