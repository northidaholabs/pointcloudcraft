# pcc-features-py

Optional PyO3 Python extension module wrapping `crates/pcc-features` so Python training and
evaluation scripts use the exact same compiled Rust 10 cm BEV feature extractor and
`FEATURE_SPEC_HASH` as `pcc-core`.

## Build & Install (maturin)

```bash
cd crates/pcc-features-py
maturin develop --release
```

## Usage

```python
import pcc_features

print(pcc_features.FEATURE_SPEC_HASH)
res = pcc_features.extract_bev_features(
    xs, ys, zs, intensities,
    rgb=rgb,
    include_rgb=True,
    include_phys=True,
    include_intensity_mask=False,
)
```
