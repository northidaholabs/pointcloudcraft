fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_path_segment_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_email_local_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-' | b'%')
}

fn is_email_domain_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

fn match_ci_prefix(bytes: &[u8], pos: usize, prefix: &[u8]) -> bool {
    if pos + prefix.len() > bytes.len() {
        return false;
    }
    bytes[pos..pos + prefix.len()].eq_ignore_ascii_case(prefix)
}

fn match_home_path(bytes: &[u8], pos: usize) -> Option<usize> {
    for prefix in [b"/home/" as &[u8], b"/Users/"] {
        if bytes[pos..].starts_with(prefix) {
            let mut end = pos + prefix.len();
            while end < bytes.len() && is_path_segment_char(bytes[end]) {
                end += 1;
            }
            if end > pos + prefix.len() {
                return Some(end);
            }
        }
    }
    if pos + 9 < bytes.len()
        && bytes[pos].is_ascii_alphabetic()
        && bytes[pos + 1] == b':'
        && (bytes[pos + 2] == b'\\' || bytes[pos + 2] == b'/')
        && match_ci_prefix(bytes, pos + 3, b"Users")
        && (bytes[pos + 8] == b'\\' || bytes[pos + 8] == b'/')
    {
        let mut end = pos + 9;
        while end < bytes.len() && is_path_segment_char(bytes[end]) {
            end += 1;
        }
        if end > pos + 9 {
            return Some(end);
        }
    }
    None
}

fn match_secret_at(bytes: &[u8], pos: usize) -> Option<(usize, &'static str)> {
    let boundary_ok = pos == 0 || !is_token_char(bytes[pos - 1]);
    if !boundary_ok {
        return None;
    }
    if match_ci_prefix(bytes, pos, b"Bearer ") {
        let mut end = pos + 7;
        while end < bytes.len() && bytes[end] == b' ' {
            end += 1;
        }
        let tok_start = end;
        while end < bytes.len() && is_token_char(bytes[end]) {
            end += 1;
        }
        if end > tok_start {
            return Some((end, "Bearer <REDACTED_SECRET>"));
        }
    }
    for pfx in [
        b"nilc_" as &[u8],
        b"ghp_",
        b"gho_",
        b"github_pat_",
        b"sk_live_",
        b"sk_test_",
    ] {
        if bytes[pos..].starts_with(pfx) {
            let mut end = pos + pfx.len();
            while end < bytes.len() && is_token_char(bytes[end]) {
                end += 1;
            }
            if end > pos + pfx.len() {
                return Some((end, "<REDACTED_SECRET>"));
            }
        }
    }
    if bytes[pos..].starts_with(b"AKIA") && pos + 20 <= bytes.len() {
        let all_ok = bytes[pos + 4..pos + 20]
            .iter()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
        let after_ok = pos + 20 == bytes.len() || !is_token_char(bytes[pos + 20]);
        if all_ok && after_ok {
            return Some((pos + 20, "<REDACTED_SECRET>"));
        }
    }
    for kv_pfx in [
        b"api_key=" as &[u8],
        b"apikey=",
        b"token=",
        b"access_token=",
        b"secret=",
    ] {
        if match_ci_prefix(bytes, pos, kv_pfx) {
            let mut end = pos + kv_pfx.len();
            let val_start = end;
            while end < bytes.len() && is_token_char(bytes[end]) {
                end += 1;
            }
            if end > val_start {
                return Some((end, "<REDACTED_SECRET>"));
            }
        }
    }
    None
}

fn redact_emails(text: &str) -> (String, bool) {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut redacted = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let out_bytes = out.as_bytes();
            let mut local_start = out_bytes.len();
            while local_start > 0 && is_email_local_char(out_bytes[local_start - 1]) {
                local_start -= 1;
            }
            let local_len = out_bytes.len() - local_start;
            let mut dom_end = i + 1;
            let mut saw_dot = false;
            while dom_end < bytes.len() && is_email_domain_char(bytes[dom_end]) {
                if bytes[dom_end] == b'.' {
                    saw_dot = true;
                }
                dom_end += 1;
            }
            let dom_len = dom_end - (i + 1);
            let local_boundary_ok =
                local_start == 0 || !is_email_local_char(out_bytes[local_start - 1]);
            if local_boundary_ok && local_len >= 1 && dom_len >= 4 && saw_dot {
                out.truncate(local_start);
                out.push_str("<REDACTED_EMAIL>");
                redacted = true;
                i = dom_end;
                continue;
            }
        }
        if let Some(ch) = text[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    (out, redacted)
}

/// Pure-Rust redactor for local user paths, common secrets/API tokens, and free-text emails.
/// Returns `(redacted_text, paths_redacted, secrets_redacted)`.
pub fn redact_sensitive_text(input: &str) -> (String, bool, bool) {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut paths_redacted = false;
    let mut secrets_redacted = false;
    let mut i = 0usize;

    while i < bytes.len() {
        if let Some((end, replacement)) = match_secret_at(bytes, i) {
            out.push_str(replacement);
            secrets_redacted = true;
            i = end;
            continue;
        }
        if let Some(end) = match_home_path(bytes, i) {
            out.push_str("<HOME>");
            paths_redacted = true;
            i = end;
            continue;
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    let (email_redacted, saw_email) = redact_emails(&out);
    if saw_email {
        secrets_redacted = true;
    }
    (email_redacted, paths_redacted, secrets_redacted)
}
