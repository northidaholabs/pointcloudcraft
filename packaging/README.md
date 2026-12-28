# PointCloudCraft Packaging & Registry Submissions

## 1. WinGet (`microsoft/winget-pkgs`)
Manifests for `v0.6.0` live in:
`packaging/winget/manifests/n/NorthIdahoLabs/PointCloudCraft/0.6.0/`

Validated SHA-256 for `pointcloudcraft-v0.6.0-windows-x86_64.zip`:
`ABC67F0CAA5FA7AFC251E24FE7EFC031B5B2551DFE72890EDE4B77C804295095`

Submit from Windows (or fork `microsoft/winget-pkgs` and copy the `manifests/n/NorthIdahoLabs/PointCloudCraft/0.6.0/` folder):
```powershell
winget validate --manifest packaging\winget\manifests\n\NorthIdahoLabs\PointCloudCraft\0.6.0
wingetcreate submit packaging\winget\manifests\n\NorthIdahoLabs\PointCloudCraft\0.6.0
```
*(First PR to `microsoft/winget-pkgs` prompts the Microsoft CLA in GitHub.)*

## 2. Official MCP Registry (`server.json`)
`server.json` follows the `2025-07-09` MCP Registry schema (`com.northidaholabs/pointcloudcraft`, stdio `pcc mcp`). Note: swap the `packages` entry to the published distribution artifact once `mcp-publisher` validates live registry resolution (`pcc` ships as native GitHub Release archives today, not an OCI image).

```bash
mcp-publisher login github
mcp-publisher publish
```

## 3. Smithery (`smithery.yaml`)
Claim `northidaholabs/pointcloudcraft` on https://smithery.ai/new after merging `smithery.yaml` to `main`.
