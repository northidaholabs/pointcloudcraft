# Subsample benchmark note

This note records a local CPU timing for the streaming subsample path. It is a
development measurement, not a product claim.

## Method

A synthetic LAS fixture of 200,000 points was written with classification,
intensity, RGB, and GPS time. Each method streamed the file, wrote a new LAZ,
and left the source bytes unchanged.

Hardware for the recorded run: Linux x86_64 cloud VM, release build.

Reproduce with:

```bash
cargo test -p pcc-core --release --lib bench_streamed_subsample_200k -- --ignored --nocapture
```

## Recorded times

| Method | Input points | Output points | Wall time |
|---|---|---|---|
| Random count 20,000 | 200,000 | 20,000 | 70 ms |
| Spatial min spacing 0.50 | 200,000 | 2,225 | 111 ms |
| Voxel size 0.50 | 200,000 | 2,000 | 69 ms |

## Memory approach

LAS, LAZ, and COPC inputs are read with `las::Reader` one point at a time.
The selector keeps only the output set:

- Random: sequential sampling, O(kept) memory
- Spatial: kept points plus a spacing hash, O(kept) memory
- Voxel: one kept return per occupied voxel, O(voxels) memory

PLY, E57, and TZF still load through the existing full-cloud readers because
those formats do not currently expose a LAS-style point iterator in PCC.
