# External Method Smoke Test

HardCases methods can run outside the package as long as they accept a case JSON
and write a `MethodOutput` NPZ file. This dummy method emits all-zero
biological probabilities and exists only to exercise the method-agnostic runner.

```bash
PYTHONPATH=src python -m aerotrack_hardcases.cli run-external \
  --manifest runs/rvfm/layer1_paper_gap_closeout_20260427/freeze_leakage_clean/hardcases_prototype_v0_1_manifest.jsonl \
  --method-name external_dummy \
  --output-dir runs/external_dummy \
  --command "python examples/external_method_dummy.py --case-json {case_json} --output {output}" \
  --max-cases 1 \
  --max-files 1 \
  --max-times 2 \
  --max-azimuth 16 \
  --max-range 16
```

The command writes outputs under `runs/external_dummy/external_dummy/`.
