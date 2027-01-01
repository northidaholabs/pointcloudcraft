use std::ffi::OsString;
use std::path::PathBuf;

const USAGE: &str = "Usage: pointcloudcraft [OPTIONS] [PATH]";

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CliAction {
    Launch {
        initial_path: Option<PathBuf>,
        screenshot_out: Option<PathBuf>,
        offline: bool,
    },
    PrintAndExit(String),
    UsageError(String),
}

pub(crate) fn version_text() -> String {
    format!("pointcloudcraft {}", env!("CARGO_PKG_VERSION"))
}

pub(crate) fn help_text() -> String {
    format!(
        "PointCloudCraft (PCC) — Native desktop workbench (Pure Rust + wgpu + egui)\n\n\
         {USAGE}\n\n\
         Arguments:\n  \
           [PATH]               Optional point cloud, workspace, or DXF file to open on startup\n\n\
         Options:\n  \
           --offline            Skip the startup update check\n  \
           --screenshot <PATH>  Capture a screenshot to <PATH> and exit\n  \
           -h, --help           Print help\n  \
           -V, --version        Print version"
    )
}

pub(crate) fn parse_args<I, S>(args: I) -> CliAction
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let mut initial_path: Option<PathBuf> = None;
    let mut screenshot_out: Option<PathBuf> = None;
    let mut offline = false;
    let mut positional_only = false;
    let mut iter = args.into_iter().map(Into::into);

    while let Some(raw) = iter.next() {
        if !positional_only {
            if let Some(s) = raw.to_str() {
                if s == "--" {
                    positional_only = true;
                    continue;
                }
                if s == "-h" || s == "--help" {
                    return CliAction::PrintAndExit(help_text());
                }
                if s == "-V" || s == "--version" {
                    return CliAction::PrintAndExit(version_text());
                }
                if s == "--offline" {
                    offline = true;
                    continue;
                }
                if s == "--screenshot" {
                    match iter.next() {
                        Some(p) if !p.is_empty() => {
                            screenshot_out = Some(PathBuf::from(p));
                            continue;
                        }
                        _ => {
                            return CliAction::UsageError(
                                "error: '--screenshot' requires a file path\n\n\
                                 For more information, try '--help'."
                                    .to_string(),
                            );
                        }
                    }
                }
                if let Some(val) = s.strip_prefix("--screenshot=") {
                    if !val.is_empty() {
                        screenshot_out = Some(PathBuf::from(val));
                        continue;
                    }
                    return CliAction::UsageError(
                        "error: '--screenshot' requires a non-empty file path\n\n\
                         For more information, try '--help'."
                            .to_string(),
                    );
                }
                if s.starts_with("-psn_") {
                    continue;
                }
                if s.starts_with('-') && s != "-" {
                    return CliAction::UsageError(format!(
                        "error: unexpected argument '{s}'\n\n\
                         {USAGE}\n\n\
                         For more information, try '--help'."
                    ));
                }
            }
        }

        if initial_path.is_none() {
            initial_path = Some(PathBuf::from(raw));
        }
    }

    CliAction::Launch {
        initial_path,
        screenshot_out,
        offline,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_args_launches_with_defaults() {
        let action = parse_args(Vec::<&str>::new());
        assert_eq!(
            action,
            CliAction::Launch {
                initial_path: None,
                screenshot_out: None,
                offline: false,
            }
        );
    }

    #[test]
    fn version_flags_print_version() {
        let expected = CliAction::PrintAndExit(version_text());
        assert_eq!(parse_args(["--version"]), expected);
        assert_eq!(parse_args(["-V"]), expected);
        assert!(version_text().starts_with("pointcloudcraft "));
    }

    #[test]
    fn help_flags_print_help() {
        let expected = CliAction::PrintAndExit(help_text());
        assert_eq!(parse_args(["--help"]), expected);
        assert_eq!(parse_args(["-h"]), expected);
        let text = help_text();
        assert!(text.contains("Usage: pointcloudcraft [OPTIONS] [PATH]"));
        assert!(text.contains("--offline"));
        assert!(text.contains("--offline            Skip the startup update check"));
        assert!(!text.contains("Run offline"));
        assert!(text.contains("--screenshot"));
        assert!(text.contains("--help"));
        assert!(text.contains("--version"));
    }

    #[test]
    fn offline_flag_sets_offline_mode() {
        assert_eq!(
            parse_args(["--offline", "corridor.laz"]),
            CliAction::Launch {
                initial_path: Some(PathBuf::from("corridor.laz")),
                screenshot_out: None,
                offline: true,
            }
        );
    }

    #[test]
    fn positional_path_sets_initial_path() {
        assert_eq!(
            parse_args(["corridor.laz"]),
            CliAction::Launch {
                initial_path: Some(PathBuf::from("corridor.laz")),
                screenshot_out: None,
                offline: false,
            }
        );
    }

    #[test]
    fn screenshot_separate_and_equals_forms() {
        assert_eq!(
            parse_args(["--screenshot", "out.png"]),
            CliAction::Launch {
                initial_path: None,
                screenshot_out: Some(PathBuf::from("out.png")),
                offline: false,
            }
        );
        assert_eq!(
            parse_args(["--screenshot=out.png"]),
            CliAction::Launch {
                initial_path: None,
                screenshot_out: Some(PathBuf::from("out.png")),
                offline: false,
            }
        );
    }

    #[test]
    fn combined_path_and_screenshot() {
        assert_eq!(
            parse_args(["--screenshot", "shot.png", "scan.laz"]),
            CliAction::Launch {
                initial_path: Some(PathBuf::from("scan.laz")),
                screenshot_out: Some(PathBuf::from("shot.png")),
                offline: false,
            }
        );
    }

    #[test]
    fn double_dash_treats_following_arg_as_positional() {
        assert_eq!(
            parse_args(["--", "--version"]),
            CliAction::Launch {
                initial_path: Some(PathBuf::from("--version")),
                screenshot_out: None,
                offline: false,
            }
        );
    }

    #[test]
    fn ignores_macos_psn_arg() {
        assert_eq!(
            parse_args(["-psn_0_12345"]),
            CliAction::Launch {
                initial_path: None,
                screenshot_out: None,
                offline: false,
            }
        );
    }

    #[test]
    fn unknown_flag_returns_usage_error() {
        match parse_args(["--bogus"]) {
            CliAction::UsageError(msg) => {
                assert!(msg.contains("unexpected argument '--bogus'"));
                assert!(msg.contains("--help"));
            }
            other => panic!("expected UsageError, got {other:?}"),
        }
    }

    #[test]
    fn screenshot_missing_or_empty_value_returns_usage_error() {
        for args in [vec!["--screenshot"], vec!["--screenshot="]] {
            match parse_args(args) {
                CliAction::UsageError(msg) => {
                    assert!(msg.contains("--screenshot"));
                }
                other => panic!("expected UsageError, got {other:?}"),
            }
        }
    }
}
