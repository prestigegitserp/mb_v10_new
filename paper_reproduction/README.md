# BHE-CF manuscript study

Run the companion from the repository root with `python reproduce_paper_v10.py --stage plan`.
The [10.0.11 guide](../docs/PAPER_REPRODUCTION_10_0_11_FA.md) gives the complete and
staged commands, the five prospective partitions, the targeted audits and the replay archive layout.

The embedded `bhe/` package freezes the complete reference and the compact bilateral
estimator used in the manuscript. The normal `v10/` training path is shared by previous
workflows and is also used to validate the legacy prediction archive format.

The fresh evaluation uses independent selection, calibration Fit, calibration Hold and TEST
roles. Refit holds TEST and calibration membership fixed. Shared point treatment, the hard
mean-constrained ordinal law and the absolute-error action operate on frozen forecasts.

The paper profile uses the declared CPU settings. The historic development comparisons in
the supplement use external archived CSVs passed through `--historical-evidence`.
The named public data sources and checksums are pinned. The package contains source code
and configuration. Ratings, training checkpoints and unpublished experiment rows are
written under the user's chosen run directory.

The structural CF-NADE-S and OrdRec controls are local evaluations. Their reported budgets
and selection criteria describe those implementations.
