# MBMF v10

Revised release built from the `v8` branch of `prestigegitserp/mb_v9`. Persian documentation:

- [README_FA.md](README_FA.md) — install, the three main commands, outputs
- [docs/ARGUMENTS_FA.md](docs/ARGUMENTS_FA.md) — every argument, profile budget and per-model setting
- [docs/PROTOCOLS_AND_BASELINES_FA.md](docs/PROTOCOLS_AND_BASELINES_FA.md) — competitor papers, protocols A/B, reproduction
- [docs/V8_RESULTS_REVIEW_FA.md](docs/V8_RESULTS_REVIEW_FA.md) — review of the V8 results and the full v10 change list

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python paper_v10.py --stage all --profile light --datasets ml-1m --output ./results_v10/light_ml1m --device cuda
```
