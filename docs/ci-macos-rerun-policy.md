# macOS CI Runner Capacity Rerun Policy

GitHub hosted `macos-latest` (arm64) runners occasionally cancel CI jobs before any step starts with the annotation:

```
The job was not acquired by Runner of type hosted even after multiple attempts
Due to capacity constraints, jobs targeting macOS arm64 runners may experience longer queue times.
```

## Policy
- **Never skip macOS coverage.** All PR and `main` CI runs keep `macos-latest` required in `.github/workflows/ci.yml`.
- **Bounded automatic retry:** `.github/workflows/ci-macos-retry.yml` runs after a `CI` workflow finishes with `conclusion == 'cancelled'` and `run_attempt < 3`. It calls `scripts/macos_runner_retry.py` and runs `gh run rerun <run_id> --failed` only when:
  1. `run_attempt < 3` (at most 2 automatic retries, 3 total attempts),
  2. at least one macOS job was cancelled with zero steps started or carried the `"not acquired by Runner"` annotation, and
  3. no non-macOS job failed or was cancelled.
- **Manual rerun (after attempt 3):** If all 3 attempts hit runner capacity, inspect the job annotation first. When it is confirmed to be capacity only (not a build or test failure), rerun only the cancelled job:

```bash
gh run rerun <run_id> -R northidaholabs/pointcloudcraft --failed
```

Do not rerun real test, lint, or compiler failures blindly; inspect the failing log first.
