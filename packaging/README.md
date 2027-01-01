# PointCloudCraft Packaging & Registry Submissions

## 1. WinGet (`microsoft/winget-pkgs`)
Manifests for `v1.4.1` live in:
`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/1.4.1/`

Validated SHA-256 for `pointcloudcraft-v1.4.1-windows-x86_64.zip`:
`B8C0CF687FDDE83F93BC0CA20187A619B57108663998DD30FBEAADB70B98D78F`

Submit from Windows (or fork `microsoft/winget-pkgs` and copy the `manifests/n/NorthIdahoLabs/PointCloudCraft/1.4.1/` folder):
```powershell
winget validate --manifest packaging\winget\manifests\n\NorthIdahoLabs\PointCloudCraft\1.4.1
wingetcreate submit packaging\winget\manifests\n\NorthIdahoLabs\PointCloudCraft\1.4.1
```
*(First PR to `microsoft/winget-pkgs` prompts the Microsoft CLA in GitHub. Note: `0.6.0` is submitted in `microsoft/winget-pkgs#519929` — wait for it to merge before submitting newer versions as update PRs.)*

## 2. Official MCP Registry (`server.json`)
`server.json` follows the `2025-12-11` MCP Registry schema (`io.github.northidaholabs/pointcloudcraft`, OCI image `ghcr.io/northidaholabs/pointcloudcraft` running `mcp`). `.github/workflows/publish-mcp.yml` is now auto-chained from `.github/workflows/release.yml` via `workflow_call` on `v*` tag pushes, with `workflow_dispatch` still available for manual re-runs.

```bash
mcp-publisher login github
mcp-publisher publish
```

## 3. Smithery (`smithery.yaml`)
Claim `northidaholabs/pointcloudcraft` on https://smithery.ai/new after merging `smithery.yaml` to `main`.
