# MBMF 10.0.4

This release builds on the 10.0.3 archive. It includes dataset-specific validation candidates, paper baseline replay, and paired Refit reports. [راهنمای اجرای ۱۰.۰.۴](docs/RELEASE_10_0_4_FA.md)

- [README_FA.md](README_FA.md) — install, the three main commands, outputs
- [notebooks/V10_Workflow_FA.ipynb](notebooks/V10_Workflow_FA.ipynb) — paper runs, Refit and resume in Jupyter
- [docs/ARGUMENTS_FA.md](docs/ARGUMENTS_FA.md) — every argument, profile budget and per-model setting
- [docs/PROTOCOLS_AND_BASELINES_FA.md](docs/PROTOCOLS_AND_BASELINES_FA.md) — competitor papers, protocols A/B, reproduction
- [docs/V8_RESULTS_REVIEW_FA.md](docs/V8_RESULTS_REVIEW_FA.md) — review of the V8 results and the full v10 change list

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python paper_v10.py --stage plan --profile paper --protocol aemc-paper --datasets ml-1m --output ./results_v104/aemc_1m
python paper_v10.py --stage all --output ./results_v104/aemc_1m --include-refit --device cuda
```
