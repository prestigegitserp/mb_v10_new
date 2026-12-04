# MBMF 10.0.8

Version 10.0.8 trains Method7 with a pair-held-out ridge anchor and directional co-rating evidence. The MovieLens paired report compares base, native and shared responses for both Primary and Refit. [راهنمای اجرای ۱۰.۰.۸](docs/RELEASE_10_0_8_FA.md)

- [README_FA.md](README_FA.md) — install, the three main commands, outputs
- [notebooks/V10_Workflow_FA.ipynb](notebooks/V10_Workflow_FA.ipynb) — paper runs, Refit and resume in Jupyter
- [docs/ARGUMENTS_FA.md](docs/ARGUMENTS_FA.md) — every argument, profile budget and per-model setting
- [docs/PROTOCOLS_AND_BASELINES_FA.md](docs/PROTOCOLS_AND_BASELINES_FA.md) — competitor papers, protocols A/B, reproduction
- [docs/V8_RESULTS_REVIEW_FA.md](docs/V8_RESULTS_REVIEW_FA.md) — review of the V8 results and the full v10 change list

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python paper_v10.py --stage plan --profile paper --protocol aemc-paper --datasets ml-1m --paired-response --search-all-splits --output ./results_v108/aemc_1m
python paper_v10.py --stage develop --output ./results_v108/aemc_1m --include-refit --device cuda
```
