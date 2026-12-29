# Outputs

This directory is reserved for generated experiment artifacts.

Typical layout for the current cleaning run and IQ split

```text
outputs/
├── logs/                         # Command and runtime logs
├── S2_A1_seed43_*/               # DeepCluster checkpoints, reviews, audit and cleaning manifest
└── splits/detection_iq_seed42/
    ├── file_split.csv            # MAT assignments
    ├── sample_split.csv          # Included IQ samples
    ├── excluded_audit.csv        # Both channels of each excluded audit pair
    └── split_summary.json        # Counts, settings and checksums
```

Keep the four split files together. Use `load_detection_iq_splits()` to validate the split and exclude audit pairs. See the [IQ loading example](../readme.md#图传检测-iq-固定划分-v2).

Files generated under `outputs/` are ignored by git. Keep only this README tracked.
