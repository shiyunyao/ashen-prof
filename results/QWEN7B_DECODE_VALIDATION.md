# Qwen2.5-7B Decode Validation

The current Qwen2.5-7B results are frozen in:

- `results/v6_1/qwen7b_ground_truth_ncu.csv`
- `results/v6_1/qwen7b_fast_model.csv`

The end-to-end extrapolation error is `+7.484%` at sequence length `512` and
`+8.392%` at sequence length `4096`. See `results/CALIBRATION_REPORT.md` for
the consolidated methodology and limitations.
