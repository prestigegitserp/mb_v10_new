"""Collect manuscript exports and optional audit arrays without scientific dependencies."""
import hashlib
import json
from pathlib import Path
import shutil

MARKERS=("PAPER_REPRODUCTION_RUN.json","PAPER_REPRODUCTION_MANIFEST.json",
         "PAPER_FOLLOWUP_MANIFEST.json","PAPER_REVISED_FIGURES.json","paper_integrity.json","paper_results.xlsx")
ARRAYS={"responses.npz","ordinal_round2_probs.npz","nade_probabilities.npz","nade_wide_probabilities.npz",
        "seed_predictions.npz","locked_predictions.npz","predictions.npz","ordinal_features.npz","ordinal_probs.npz"}


def is_study(path):
    return any((path/name).is_file() for name in MARKERS) or (path/"legacy").is_dir()


def discover(root):
    if is_study(root):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and is_study(p)) if root.is_dir() else []


def collect(root,work,target,*,tables_only=False,pairs=False,checkpoints=False,resume=False,history=None):
    sources={}
    visible={".csv",".json",".jsonl",".md",".tex",".txt"}
    if not tables_only:
        visible|={".pdf",".png",".svg",".xlsx"}

    def add(path,base,prefix=Path()):
        if path.is_file() and base in path.resolve().parents:
            sources[prefix/path.relative_to(base)]=path

    for name in MARKERS:
        if Path(name).suffix in visible:
            add(root/name,root)
    for path in root.glob("integrity_*.json"):
        add(path, root)
    for folder in ("publication","numerical_data","legacy"):
        for p in (root/folder).rglob("*"):
            if not any("cache"==part for part in p.relative_to(root).parts) and (p.suffix in visible or pairs and p.name in ARRAYS):
                add(p,root)
    for path in work.rglob("*"):
        parts = path.relative_to(work).parts
        is_state_directory = any(part == "cache" or "recovery" in part for part in parts[:-1])
        if (is_state_directory and not resume) or ".tmp" in parts[-1]:
            continue
        ordinal_fallback = (pairs and path.name in {"nade.pt", "nade_wide.pt"}
                            and (path.parent / f"{path.stem}_metrics.csv").exists()
                            and not (path.parent / f"{path.stem}_probabilities.npz").exists())
        final_checkpoint = checkpoints and path.suffix == ".pt" and "resume" not in path.stem
        if (path.suffix in {".json", ".csv", ".md", ".txt"} or (pairs and path.name in ARRAYS)
                or final_checkpoint or ordinal_fallback or (resume and path.suffix in {".pt", ".npz"})):
            add(path, work, Path("revision_work"))
    history = history or root / "historical_evidence"
    if history.is_dir():
        for path in history.rglob("*"):
            if path.suffix in {".csv", ".json", ".md", ".txt", ".sha256"}:
                add(path, history, Path("historical_evidence"))
    if pairs and not any(p.suffix==".npz" for p in sources):
        raise FileNotFoundError(f"No paper prediction arrays in {work}. For replay add --paper-work.")
    if checkpoints and not any(p.suffix==".pt" for p in sources):
        raise FileNotFoundError(f"No final checkpoints in {work}.")
    replay_gaps = []
    if pairs:
        for name in sorted(sources):
            if name.name != "LOCK.json" or "round2_runs" not in name.parts:
                continue
            directory = name.parent
            required = ("cohort.json", "responses.npz", "round2_metrics.csv", "round2_pairs.csv",
                        "gate_strata.csv", "shared.json", "bank_shared.json", "risk.json",
                        "ordinal_round2_metrics.csv", "ordinal_round2_parameters.json",
                        "ordinal_round2_lock.json", "ordinal_round2_probs.npz", "ordinal_rounding_actions.csv")
            missing = [file for file in required if directory / file not in sources]
            if missing:
                replay_gaps.append({"cohort": directory.as_posix(), "missing": missing})
        if ((root / "publication/figures/anchor_sensitivity.pdf").exists()
                and Path("revision_work/anchor_sensitivity.csv") not in sources):
            replay_gaps.append({"cohort": "revision_work", "missing": ["anchor_sensitivity.csv"]})
    copied,errors=[],[]
    for name,source in sorted(sources.items()):
        path=target/name
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,path)
            with path.open("rb") as handle:
                checksum = hashlib.file_digest(handle, "sha256").hexdigest()
            copied.append(dict(path=name.as_posix(),bytes=path.stat().st_size,sha256=checksum))
        except OSError as err:
            path.unlink(missing_ok=True)
            errors.append(dict(path=name.as_posix(),error=str(err)))
    record=dict(version="paper-reproduction",source=str(root),work_source=str(work),destination=str(target),
                includes_pairs=pairs, includes_checkpoints=checkpoints, includes_recovery=resume,
                replay_gaps=replay_gaps, files=copied,copy_errors=errors,bytes=sum(x["bytes"] for x in copied))
    (target/"PAPER_COLLECTION.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(f"{target}: {len(copied)} files, {record['bytes']/1_000_000:.2f} MB")
    if replay_gaps:
        print(f"  Incomplete replay inputs in {len(replay_gaps)} scope(s); see PAPER_COLLECTION.json.")
    return record
