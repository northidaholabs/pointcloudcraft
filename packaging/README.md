# PointCloudCraft Packaging & Registry Submissions

## 1. WinGet (`microsoft/winget-pkgs`)
Manifests for `v1.4.0` live in:
`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/1.4.0/`

Validated SHA-256 for `pointcloudcraft-v1.4.0-windows-x86_64.zip`:
`57EFC518CA9C84BB746D36C1955E2389BD9D48B62D50C9E8FE364EE665F44765`

Submit from Windows (or fork `microsoft/winget-pkgs` and copy the `manifests/n/NorthIdahoLabs/PointCloudCraft/1.4.0/` folder):
```powershell
winget validate --manifest packaging\winget\manifests\n\NorthIdahoLabs\PointCloudCraft\1.4.0
wingetcreate submit packaging\winget\manifests\n\NorthIdahoLabs\PointCloudCraft\1.4.0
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
