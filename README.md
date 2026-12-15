# MBMF 10.0.11

Version 10.0.10 adds mechanism-specific training candidates for all eight methods. Primary and Refit retain paired validation roles and record training ridge, factor fits and risk routing. [راهنمای اجرای ۱۰.۰.۱۰](docs/RELEASE_10_0_10_FA.md)

- [README_FA.md](README_FA.md) — install, the three main commands, outputs
- [notebooks/V10_Workflow_FA.ipynb](notebooks/V10_Workflow_FA.ipynb) — paper runs, Refit and resume in Jupyter
- [docs/ARGUMENTS_FA.md](docs/ARGUMENTS_FA.md) — every argument, profile budget and per-model setting
- [docs/PROTOCOLS_AND_BASELINES_FA.md](docs/PROTOCOLS_AND_BASELINES_FA.md) — competitor papers, protocols A/B, reproduction
- [docs/V8_RESULTS_REVIEW_FA.md](docs/V8_RESULTS_REVIEW_FA.md) — review of the V8 results and the full v10 change list

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python paper_v10.py --stage plan --profile paper --protocol aemc-paper --datasets ml-1m --paired-response --search-all-splits --output ./results_v110/aemc_1m
python paper_v10.py --stage develop --output ./results_v110/aemc_1m --include-refit --device cuda
```

## BHE-CF paper experiments

[Complete paper and referee reproduction guide](docs/PAPER_REPRODUCTION_10_0_11_FA.md) and
[study notebook](notebooks/V10_Paper_Reproduction_FA.ipynb).
