use clap::{Parser, Subcommand};
use pcc_core::{DxfDocument, PointCloud, QaQueue, Receipt};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "pcc",
    version,
    about = "PointCloudCraft (PCC) headless CLI and MCP server by North Idaho Labs"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a .las/.laz point cloud and print a deterministic JSON summary
    Inspect {
        /// Path to a .las or .laz file (omit to inspect the built-in demo corridor)
        path: Option<PathBuf>,
    },
    /// Export the synthetic demo corridor DXF + cryptographic receipt.json
    DemoExport {
        /// Output .dxf file path
        #[arg(short, long, default_value = "pcc_demo_corridor.dxf")]
        out: PathBuf,
    },
    /// Run the stdio JSON-RPC 2.0 MCP server for local AI agents
    Mcp,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { path } => {
            let cloud = match path {
                Some(p) => PointCloud::from_las_path(&p)?,
                None => PointCloud::demo_corridor(),
            };
            println!("{}", serde_json::to_string_pretty(&cloud.summary())?);
        }
        Commands::DemoExport { out } => {
            let cloud = PointCloud::demo_corridor();
            let qa = QaQueue::demo_corridor_flags();
            let doc = DxfDocument::from_cloud_and_qa(&cloud, &qa)?;
            doc.write_dxf(&out)?;
            let receipt_path = out.with_extension("receipt.json");
            let receipt = Receipt::build_and_write(&cloud, &out, &qa, &receipt_path)?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
        Commands::Mcp => run_mcp_stdio()?,
    }
    Ok(())
}

/// Process a single JSON-RPC 2.0 line for MCP.
/// Returns `None` for valid notifications (requests without an `id`), and a
/// `-32700` Parse error response for malformed JSON.
fn handle_mcp_line(line: &str) -> Option<Value> {
    if line.trim().is_empty() {
        return None;
    }
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(_) => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": "Parse error" }
            }));
        }
    };

    // Per JSON-RPC 2.0, the top-level request must be a JSON object.
    if !req.is_object() {
        return Some(json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": { "code": -32600, "message": "Invalid Request" }
        }));
    }

    // Per JSON-RPC 2.0, notifications have no "id" member and must NOT receive a reply.
    let id = req.get("id")?.clone();
    let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");

    let resp = match method {
        "initialize" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {
                    "name": "pointcloudcraft",
                    "version": env!("CARGO_PKG_VERSION")
                },
                "capabilities": { "tools": {} }
            }
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": [
                    {
                        "name": "pcc_inspect_cloud",
                        "description": "Inspect a local .las/.laz point cloud (or synthetic demo corridor if path omitted) and return CRS, f64 bounds, point count, and ASPRS class counts.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string", "description": "Optional path to local .las/.laz file" }
                            }
                        }
                    }
                ]
            }
        }),
        "tools/call" => {
            let Some(params) = req.get("params").and_then(|p| p.as_object()) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "Invalid params: missing params object" }
                }));
            };
            let Some(name) = params.get("name").and_then(|n| n.as_str()) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32602, "message": "Invalid params: missing tool name" }
                }));
            };
            if name == "pcc_inspect_cloud" {
                let args_obj = match params.get("arguments") {
                    None | Some(Value::Null) => None,
                    Some(Value::Object(map)) => Some(map),
                    Some(_) => {
                        return Some(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32602, "message": "Invalid params: 'arguments' must be an object" }
                        }));
                    }
                };
                let path = match args_obj.and_then(|m| m.get("path")) {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(PathBuf::from(s)),
                    Some(_) => {
                        return Some(json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32602, "message": "Invalid params: 'path' must be a string" }
                        }));
                    }
                };
                let res = match path {
                    Some(p) => PointCloud::from_las_path(&p).map(|c| c.summary()),
                    None => Ok(PointCloud::demo_corridor().summary()),
                };
                match res {
                    Ok(summary) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{
                                "type": "text",
                                "text": serde_json::to_string_pretty(&summary).unwrap_or_default()
                            }]
                        }
                    }),
                    Err(err) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "isError": true,
                            "content": [{ "type": "text", "text": err.to_string() }]
                        }
                    }),
                }
            } else {
                json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "error": { "code": -32601, "message": format!("Unknown tool: {}", name) }
                })
            }
        }
        _ => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": -32601, "message": format!("Method not found: {}", method) }
        }),
    };
    Some(resp)
}

fn run_mcp_stdio() -> io::Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        if let Some(resp) = handle_mcp_line(&line) {
            writeln!(stdout, "{}", resp)?;
            stdout.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_notifications_produce_no_reply_and_bad_json_returns_32700() {
        assert!(handle_mcp_line(r#"{"jsonrpc":"2.0","method":"notifications/cancelled"}"#).is_none());
        assert!(handle_mcp_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#).is_none());

        let err = handle_mcp_line("{not valid json").unwrap();
        assert_eq!(err["error"]["code"], -32700);
        assert!(err["id"].is_null());

        let invalid = handle_mcp_line("[]").unwrap();
        assert_eq!(invalid["error"]["code"], -32600);
        assert!(invalid["id"].is_null());

        let list = handle_mcp_line(r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#).unwrap();
        assert_eq!(list["id"], 7);
        assert_eq!(list["result"]["tools"][0]["name"], "pcc_inspect_cloud");

        // Non-string path must return -32602 Invalid params instead of falling back to demo data.
        let bad_path = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"pcc_inspect_cloud","arguments":{"path":123}}}"#,
        )
        .unwrap();
        assert_eq!(bad_path["error"]["code"], -32602);

        // Missing params on tools/call must return -32602 Invalid params.
        let no_params = handle_mcp_line(r#"{"jsonrpc":"2.0","id":9,"method":"tools/call"}"#).unwrap();
        assert_eq!(no_params["error"]["code"], -32602);

        // Non-object arguments (e.g. "x") must return -32602 instead of falling back to demo data.
        let bad_args = handle_mcp_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"pcc_inspect_cloud","arguments":"x"}}"#,
        )
        .unwrap();
        assert_eq!(bad_args["error"]["code"], -32602);
    }
}
