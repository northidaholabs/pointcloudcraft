const DATA_EXTENSIONS: &[&str] = &[
    ".las", ".laz", ".copc", ".ply", ".e57", ".tzf", ".dxf", ".dwg", ".tif", ".tiff", ".dzt",
    ".dt1", ".rd3", ".xyz", ".csv", ".nilm", ".onnx", ".json",
];

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn is_bearer_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'+' | b'/' | b'-' | b'=')
}

fn is_path_segment_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')
}

fn is_path_delim(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'"' | b'\'' | b'`' | b'<' | b'>' | b'|' | b';' | b',' | b')' | b']'
        )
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

fn is_path_boundary_before(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 {
        return true;
    }
    let prev = bytes[pos - 1];
    prev.is_ascii_whitespace()
        || matches!(
            prev,
            b'"' | b'\'' | b'`' | b'(' | b'[' | b'<' | b'=' | b':' | b','
        )
}

fn is_new_path_or_url_start(bytes: &[u8], pos: usize) -> bool {
    if pos >= bytes.len() {
        return false;
    }
    if matches!(bytes[pos], b'/' | b'\\') {
        return true;
    }
    if bytes[pos..].starts_with(b"~/") {
        return true;
    }
    if match_ci_prefix(bytes, pos, b"http://")
        || match_ci_prefix(bytes, pos, b"https://")
        || match_ci_prefix(bytes, pos, b"file://")
    {
        return true;
    }
    pos + 2 < bytes.len()
        && bytes[pos].is_ascii_alphabetic()
        && bytes[pos + 1] == b':'
        && matches!(bytes[pos + 2], b'/' | b'\\')
}

fn consume_path_token(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while end < bytes.len() && !is_path_delim(bytes[end]) {
        end += 1;
    }
    // Extend across spaces when the next whitespace-delimited token continues a path
    // (contains '/' or '\' and does not start a new root path, drive path, or URL).
    while end < bytes.len() && bytes[end] == b' ' {
        let next_start = end + 1;
        if next_start >= bytes.len() || is_new_path_or_url_start(bytes, next_start) {
            break;
        }
        let mut next_end = next_start;
        while next_end < bytes.len() && !is_path_delim(bytes[next_end]) {
            next_end += 1;
        }
        let next = &bytes[next_start..next_end];
        if !next.is_empty() && next.iter().any(|b| matches!(*b, b'/' | b'\\')) {
            end = next_end;
        } else {
            break;
        }
    }
    // Preserve trailing sentence punctuation (e.g. `scan.laz.`).
    while end > start && matches!(bytes[end - 1], b'.' | b':') {
        end -= 1;
    }
    end
}

fn match_full_path(bytes: &[u8], pos: usize) -> Option<usize> {
    // Never eat the path portion of an http:// or https:// URL.
    if match_ci_prefix(bytes, pos, b"http://") || match_ci_prefix(bytes, pos, b"https://") {
        return None;
    }
    // file:// URI (e.g. file:///home/alice/ClientX/site)
    if is_path_boundary_before(bytes, pos) && match_ci_prefix(bytes, pos, b"file://") {
        let end = consume_path_token(bytes, pos);
        if end > pos + 7 {
            return Some(end);
        }
    }
    if !is_path_boundary_before(bytes, pos) {
        return None;
    }
    // Tilde paths (~/...)
    if bytes[pos..].starts_with(b"~/") && pos + 2 < bytes.len() {
        let end = consume_path_token(bytes, pos);
        if end > pos + 2 {
            return Some(end);
        }
    }
    // General 2+ segment absolute Unix paths (/home/..., /run/media/..., /private/var/...)
    // preserving /api/corridor/... route paths.
    if bytes[pos] == b'/' && pos + 3 < bytes.len() {
        let mut seg_end = pos + 1;
        while seg_end < bytes.len() && is_path_segment_char(bytes[seg_end]) {
            seg_end += 1;
        }
        if seg_end > pos + 1 && seg_end + 1 < bytes.len() && bytes[seg_end] == b'/' {
            let end = consume_path_token(bytes, pos);
            if end > seg_end + 1 {
                let candidate = &bytes[pos..end];
                if !candidate.starts_with(b"/api/corridor/") && candidate != b"/api/corridor" {
                    return Some(end);
                }
            }
        }
    }
    // Windows drive paths (D:\Jobs\Acme\scan.laz or C:/Users/Bob/scan.laz)
    if pos + 3 < bytes.len()
        && bytes[pos].is_ascii_alphabetic()
        && bytes[pos + 1] == b':'
        && (bytes[pos + 2] == b'\\' || bytes[pos + 2] == b'/')
    {
        let end = consume_path_token(bytes, pos);
        if end > pos + 3 {
            return Some(end);
        }
    }
    // Windows UNC paths (\\server\share\scan.laz)
    if pos + 2 < bytes.len() && bytes[pos] == b'\\' && bytes[pos + 1] == b'\\' {
        let end = consume_path_token(bytes, pos);
        if end > pos + 2 {
            return Some(end);
        }
    }
    None
}

fn has_data_extension(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    for ext in DATA_EXTENSIONS {
        if let Some(stem) = lower.strip_suffix(ext) {
            if !stem.is_empty()
                && !stem.ends_with('/')
                && !stem.ends_with('\\')
                && !lower.starts_with("http://")
                && !lower.starts_with("https://")
            {
                return true;
            }
        }
    }
    false
}

fn redact_data_filenames(text: &str) -> (String, bool) {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut hit = false;
    let mut i = 0usize;

    while i < bytes.len() {
        if is_path_delim(bytes[i]) {
            if let Some(ch) = text[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
                continue;
            }
            break;
        }
        let mut end = i;
        while end < bytes.len() && !is_path_delim(bytes[end]) {
            end += 1;
        }
        let mut trimmed_end = end;
        while trimmed_end > i && matches!(bytes[trimmed_end - 1], b'.' | b':') {
            trimmed_end -= 1;
        }
        let token = &text[i..trimmed_end];
        if token != "<PATH>" && has_data_extension(token) {
            out.push_str("<PATH>");
            out.push_str(&text[trimmed_end..end]);
            hit = true;
        } else {
            out.push_str(&text[i..end]);
        }
        i = end;
    }

    (out, hit)
}

fn match_bare_hex64(bytes: &[u8], pos: usize) -> Option<(usize, &'static str)> {
    if pos + 64 > bytes.len() {
        return None;
    }
    let before_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
    let after_ok = pos + 64 == bytes.len() || !bytes[pos + 64].is_ascii_alphanumeric();
    if before_ok && after_ok && bytes[pos..pos + 64].iter().all(|b| b.is_ascii_hexdigit()) {
        return Some((pos + 64, "<REDACTED_SECRET>"));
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
        while end < bytes.len() && is_bearer_token_char(bytes[end]) {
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
    match_bare_hex64(bytes, pos)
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

/// Pure-Rust redactor for local paths (`file://`, 2+ segment Unix, `~/`, Windows/UNC),
/// spatial/CAD/data filenames, secrets/Bearer/64-hex tokens, and free-text emails.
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
        if let Some(end) = match_full_path(bytes, i) {
            out.push_str("<PATH>");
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

    let (file_redacted, saw_file) = redact_data_filenames(&out);
    if saw_file {
        paths_redacted = true;
    }
    let (email_redacted, saw_email) = redact_emails(&file_redacted);
    if saw_email {
        secrets_redacted = true;
    }
    (email_redacted, paths_redacted, secrets_redacted)
}
