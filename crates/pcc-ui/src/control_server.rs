use eframe::egui;
use pcc_core::{create_and_write_control_token, parse_control_line, MAX_CONTROL_LINE_BYTES};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(crate) const MAX_CONTROL_CONNS: usize = 8;
/// Short pre-auth read timeout so idle local sockets cannot pin control slots.
pub(crate) const CONTROL_PRE_AUTH_READ_TIMEOUT: Duration = Duration::from_secs(2);
/// UI screenshot expiry sits 1 s below the TCP handler's 10 s reply timeout so the UI
/// always delivers a single clean timeout reply instead of racing with the TCP thread.
pub(crate) const RPC_SCREENSHOT_TIMEOUT: Duration = Duration::from_secs(9);
pub(crate) const CONTROL_HANDLER_TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) struct ControlEnvelope {
    pub(crate) id: Value,
    pub(crate) method: String,
    pub(crate) params: Value,
    pub(crate) enqueued_at: Instant,
    pub(crate) reply_tx: Sender<Value>,
}

struct ControlConnGuard(Arc<AtomicUsize>);

impl Drop for ControlConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Spawn a strictly loopback (`127.0.0.1`), token-authenticated JSON-RPC 2.0 desktop
/// control listener. Closes the connection on the FIRST parse/auth error (blocking browser
/// cross-protocol `fetch(..., {mode:'no-cors'})` attacks), caps line length to 64 KiB,
/// and bounds concurrent handler threads to `MAX_CONTROL_CONNS`.
pub(crate) fn spawn_control_server(
    port: u16,
    egui_ctx: egui::Context,
) -> Option<(u16, Receiver<ControlEnvelope>)> {
    // Bind FIRST so a second launch on an occupied port NEVER clobbers the live token file.
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = TcpListener::bind(addr).ok()?;
    let token = create_and_write_control_token().ok()?;
    spawn_control_server_on_listener(listener, token, CONTROL_PRE_AUTH_READ_TIMEOUT, move || {
        egui_ctx.request_repaint()
    })
}

pub(crate) fn spawn_control_server_on_listener<F>(
    listener: TcpListener,
    token: String,
    read_timeout: Duration,
    wake: F,
) -> Option<(u16, Receiver<ControlEnvelope>)>
where
    F: Fn() + Send + Sync + 'static,
{
    let bound_port = listener.local_addr().ok()?.port();
    let (tx, rx) = mpsc::channel::<ControlEnvelope>();
    let wake = Arc::new(wake);
    let active_conns = Arc::new(AtomicUsize::new(0));

    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let acquired = loop {
                let n = active_conns.load(Ordering::Acquire);
                if n >= MAX_CONTROL_CONNS {
                    break false;
                }
                if active_conns
                    .compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    break true;
                }
            };
            if !acquired {
                if let Err(err) = stream.set_write_timeout(Some(Duration::from_millis(50))) {
                    eprintln!("pcc control: set_write_timeout failed: {err}");
                }
                if let Err(err) = writeln!(
                    stream,
                    "{}",
                    json!({
                        "jsonrpc": "2.0",
                        "id": null,
                        "error": { "code": -32002, "message": "Control server busy" }
                    })
                ) {
                    eprintln!("pcc control: write busy response failed: {err}");
                }
                if let Err(err) = stream.flush() {
                    eprintln!("pcc control: flush busy response failed: {err}");
                }
                if let Err(err) = stream.shutdown(std::net::Shutdown::Write) {
                    if err.kind() != std::io::ErrorKind::NotConnected {
                        eprintln!("pcc control: shutdown busy stream failed: {err}");
                    }
                }
                drop(stream);
                continue;
            }
            let guard = ControlConnGuard(Arc::clone(&active_conns));
            let tx = tx.clone();
            let wake = Arc::clone(&wake);
            let token = token.clone();
            std::thread::spawn(move || {
                let _guard = guard;
                if let Err(err) = stream.set_read_timeout(Some(read_timeout)) {
                    eprintln!("pcc control: set_read_timeout failed: {err}");
                }
                if let Err(err) = stream.set_write_timeout(Some(CONTROL_HANDLER_TIMEOUT)) {
                    eprintln!("pcc control: set_write_timeout failed: {err}");
                }
                let Ok(mut writer) = stream.try_clone() else {
                    return;
                };
                let mut reader = BufReader::new(stream.take(MAX_CONTROL_LINE_BYTES as u64));
                let mut line = String::new();
                if let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        return;
                    }
                    let resp = match parse_control_line(&line, &token) {
                        Ok((id, method, params)) => {
                            let (rtx, rrx) = mpsc::channel();
                            if tx
                                .send(ControlEnvelope {
                                    id: id.clone(),
                                    method,
                                    params,
                                    enqueued_at: Instant::now(),
                                    reply_tx: rtx,
                                })
                                .is_err()
                            {
                                return;
                            }
                            wake();
                            rrx.recv_timeout(CONTROL_HANDLER_TIMEOUT).unwrap_or_else(|_| {
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "error": { "code": -32000, "message": "Control handler timeout" }
                                })
                            })
                        }
                        Err(err_resp) => err_resp,
                    };
                    if let Err(err) = writeln!(writer, "{}", resp) {
                        eprintln!("pcc control: write response failed: {err}");
                    }
                    if let Err(err) = writer.flush() {
                        eprintln!("pcc control: flush response failed: {err}");
                    }
                    if let Err(err) = writer.shutdown(std::net::Shutdown::Write) {
                        if err.kind() != std::io::ErrorKind::NotConnected {
                            eprintln!("pcc control: shutdown writer failed: {err}");
                        }
                    }
                }
            });
        }
    });

    Some((bound_port, rx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{test_app, PccApp};

    #[test]
    fn control_server_end_to_end_tcp_roundtrip_for_p0_and_activity_rpcs() {
        use std::net::TcpStream;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let tok = "e2e-p0-token".to_string();
        let (port, rx) = spawn_control_server_on_listener(
            listener,
            tok.clone(),
            CONTROL_PRE_AUTH_READ_TIMEOUT,
            || {},
        )
        .unwrap();

        let send_rpc = |id: i64, method: &str, params: Value, app: &mut PccApp| -> Value {
            let mut stream = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let req = json!({
                "jsonrpc": "2.0",
                "id": id,
                "token": tok,
                "method": method,
                "params": params
            });
            writeln!(stream, "{}", req).unwrap();
            stream.flush().unwrap();

            // Process on the UI thread side via the channel.
            let env = rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let resp = app
                .handle_control_rpc(env.id, &env.method, &env.params)
                .unwrap();
            env.reply_tx.send(resp).unwrap();

            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            serde_json::from_str(&line).unwrap()
        };

        let mut app = test_app(false);
        let ping = send_rpc(1, "pcc.ping", json!({}), &mut app);
        assert_eq!(ping["result"]["status"], "ok");

        let meas = send_rpc(
            2,
            "pcc.measure",
            json!({"p1": [0.0, 0.0, 0.0], "p2": [3.0, 4.0, 0.0]}),
            &mut app,
        );
        assert!((meas["result"]["horiz_dist"].as_f64().unwrap() - 5.0).abs() < 1e-9);

        let draft = send_rpc(
            3,
            "pcc.draft",
            json!({"layer": "CURB", "vertices": [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]}),
            &mut app,
        );
        assert_eq!(draft["result"]["drafted_count"], 1);

        let undo = send_rpc(4, "pcc.draft", json!({"undo": true}), &mut app);
        assert_eq!(undo["result"]["undone"], true);
        assert_eq!(undo["result"]["drafted_count"], 0);

        // Also exercise `pcc.review` (add_point + list + focus_id) over the live loopback TCP server.
        let o = app.cloud.origin_world;
        let rev_add = send_rpc(
            5,
            "pcc.review",
            json!({
                "tab": "features",
                "add_point": {"layer": "POLE", "pos": [o.x + 15.0, o.y + 3.0, o.z]},
                "list": true
            }),
            &mut app,
        );
        assert_eq!(rev_add["result"]["layers"]["POLE"]["added_by_human"], 1);
        let feats = rev_add["result"]["features"].as_array().unwrap();
        assert_eq!(feats.len(), 1);
        let fid = feats[0]["id"].as_str().unwrap().to_string();
        let rev_focus = send_rpc(6, "pcc.review", json!({"focus_id": fid}), &mut app);
        assert_eq!(rev_focus["result"]["active_feature_id"], fid);
    }

    #[test]
    fn control_server_rejects_http_oversize_and_bad_token_over_tcp() {
        use std::net::TcpStream;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let (port, _rx) = spawn_control_server_on_listener(
            listener,
            "secret-token-xyz".into(),
            CONTROL_PRE_AUTH_READ_TIMEOUT,
            || {},
        )
        .unwrap();

        let send_and_expect_closed = |payload: &[u8]| -> Value {
            let mut stream = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            stream
                .set_write_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let _ = stream.write_all(payload);
            let _ = stream.flush();

            let mut reader = BufReader::new(stream);
            let mut resp_line = String::new();
            let n = reader.read_line(&mut resp_line).unwrap();
            assert!(n > 0, "expected JSON-RPC error response line");

            // Server must close the connection immediately after the single reply
            // (EOF or RST if unread client bytes remained in the kernel recv buffer).
            let mut trailing = String::new();
            match reader.read_line(&mut trailing) {
                Ok(0) => {}
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => {}
                other => panic!(
                    "expected server to close socket after error reply, got {:?}",
                    other
                ),
            }

            serde_json::from_str(&resp_line).unwrap()
        };

        // 1. Cross-protocol HTTP POST must be rejected immediately with -32700 and closed.
        let http_resp = send_and_expect_closed(
            b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 4\r\n\r\n{}\r\n",
        );
        assert_eq!(http_resp["error"]["code"], -32700);

        // 2. Oversize 70 KiB payload without newline must hit the 64 KiB cap, return -32700, and close.
        let mut oversize = Vec::with_capacity(70 * 1024);
        oversize.extend_from_slice(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"pad\":\"");
        oversize.resize(70 * 1024, b'a');
        let oversize_resp = send_and_expect_closed(&oversize);
        assert_eq!(oversize_resp["error"]["code"], -32700);

        // 3. Valid JSON with wrong token must return -32001 Unauthorized and close.
        let bad_tok_resp = send_and_expect_closed(
            b"{\"jsonrpc\":\"2.0\",\"id\":7,\"token\":\"wrong\",\"method\":\"pcc.ping\",\"params\":{}}\n",
        );
        assert_eq!(bad_tok_resp["error"]["code"], -32001);
        assert_eq!(bad_tok_resp["id"], 7);
    }

    #[test]
    fn control_server_returns_busy_when_full_and_reclaims_slots_after_timeout() {
        use std::net::TcpStream;

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        // Use a 600ms pre-auth read timeout so the test exercises real slot reclaim reliably
        // even under slow CI runner scheduling jitter (e.g. macOS VMs).
        let (port, _rx) = spawn_control_server_on_listener(
            listener,
            "busy-test-tok".into(),
            Duration::from_millis(600),
            || {},
        )
        .unwrap();

        // Hold all MAX_CONTROL_CONNS slots open without sending data.
        let mut stalled = Vec::new();
        for _ in 0..MAX_CONTROL_CONNS {
            stalled.push(TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap());
        }
        // Brief pause so the accept thread acquires all 8 slots.
        std::thread::sleep(Duration::from_millis(120));

        // 9th connection must receive -32002 Server Busy immediately.
        let ninth = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
        ninth
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut reader = BufReader::new(ninth);
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0);
        let busy_resp: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(busy_resp["error"]["code"], -32002);

        // Wait past the 600ms pre-auth read timeout so idle handlers exit and reclaim slots.
        std::thread::sleep(Duration::from_millis(800));
        drop(stalled);

        // New connection must now be accepted and reach auth (-32001, not -32002).
        let mut after = TcpStream::connect(SocketAddr::from(([127, 0, 0, 1], port))).unwrap();
        after
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        after
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":1,\"token\":\"bad\",\"method\":\"pcc.ping\"}\n",
            )
            .unwrap();
        let mut reader2 = BufReader::new(after);
        let mut line2 = String::new();
        reader2.read_line(&mut line2).unwrap();
        let resp2: Value = serde_json::from_str(&line2).unwrap();
        assert_eq!(resp2["error"]["code"], -32001);
    }

    #[test]
    fn send_control_request_roundtrips_ping_state_open_and_audit_against_live_server() {
        use pcc_core::{parse_ctl_params, send_control_request_with_token};

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let tok = "e2e-client-roundtrip-token".to_string();
        let (port, rx) = spawn_control_server_on_listener(
            listener,
            tok.clone(),
            CONTROL_PRE_AUTH_READ_TIMEOUT,
            || {},
        )
        .unwrap();

        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let mut app = test_app(false);
            loop {
                if stop_rx.try_recv().is_ok() {
                    break;
                }
                match rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(env) => {
                        if let Some(resp) = app.handle_control_rpc(env.id, &env.method, &env.params)
                        {
                            let _ = env.reply_tx.send(resp);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });

        // Exercise both shorthand (`ping`, `state`, `open`, `audit`) and canonical `pcc.*` names.
        let ping = send_control_request_with_token(port, &tok, "ping", json!({})).unwrap();
        assert_eq!(ping["status"], "ok");

        let state = send_control_request_with_token(port, &tok, "state", json!({})).unwrap();
        assert_eq!(state["point_count"], 135_000);
        assert_eq!(state["is_demo"], true);

        let open_demo_params = parse_ctl_params("pcc.open", "demo").unwrap();
        let open_demo =
            send_control_request_with_token(port, &tok, "open", open_demo_params).unwrap();
        assert_eq!(open_demo["opened"], "demo");

        let open_path_params = parse_ctl_params("pcc.open", "/tmp/nonexistent_probe.laz").unwrap();
        let open_path =
            send_control_request_with_token(port, &tok, "pcc.open", open_path_params).unwrap();
        assert_eq!(open_path["loading"], "/tmp/nonexistent_probe.laz");

        let audit = send_control_request_with_token(port, &tok, "pcc.audit", json!({})).unwrap();
        assert_eq!(audit["meets_uav_15_spec"], true);
        assert!(audit["mean_density_per_sq_m"].as_f64().unwrap() > 0.0);

        let _ = stop_tx.send(());
        worker.join().unwrap();
    }
}
