# Benchmarks

Reproducible Monte-Carlo size and power studies for the inference primitives
in `forecast_compare`. Each script is self-contained, uses fixed seeds, and
writes a small markdown summary to `benchmarks/results/`.

These are not unit tests (they are slower and stochastic) but they document
that the implementations behave the way the underlying papers predict.

| Script | Question answered |
| --- | --- |
| `dm_size_power.py` | Does `dm_test` hold its nominal size, and what is its power against a constant mean shift in the loss differential? |
| `fsd_size_power.py` | Does `stability_diagnostic` hold its size under a stationary differential, and how accurately does it localize a single break? |
| `mcs_coverage.py` | Does `model_confidence_set` retain the true best model with probability `>= 1 - alpha`? |

## Reproduce

```bash
pip install -e ".[examples]"
python benchmarks/dm_size_power.py
python benchmarks/fsd_size_power.py
python benchmarks/mcs_coverage.py
```

Outputs land under `benchmarks/results/` as committed markdown.
