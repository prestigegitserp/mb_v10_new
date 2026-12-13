"""Collect manuscript exports and optional audit arrays without scientific dependencies."""
import json
from pathlib import Path
import shutil

MARKERS=("PAPER_REPRODUCTION_RUN.json","PAPER_REPRODUCTION_MANIFEST.json","paper_integrity.json","paper_results.xlsx")
ARRAYS={"responses.npz","ordinal_round2_probs.npz","nade_probabilities.npz","nade_wide_probabilities.npz",
        "seed_predictions.npz","locked_predictions.npz","predictions.npz","ordinal_features.npz","ordinal_probs.npz"}
SCOPES=("round2_runs","runs","collected","seed_extension","width_audit","review")


def is_study(path):
    return any((path/name).is_file() for name in MARKERS) or (path/"legacy").is_dir()


def discover(root):
    if is_study(root):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and is_study(p)) if root.is_dir() else []


def collect(root,work,target,*,tables_only=False,pairs=False,checkpoints=False):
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
    for folder in ("publication","numerical_data","legacy"):
        for p in (root/folder).rglob("*"):
            if not any("cache"==part for part in p.relative_to(root).parts) and (p.suffix in visible or pairs and p.name in ARRAYS):
                add(p,root)
    for folder in SCOPES:
        for p in (work/folder).rglob("*"):
            if any("recovery" in part for part in p.relative_to(work).parts):
                continue
            if p.suffix in {".json",".csv",".md"} or pairs and p.name in ARRAYS or (
                    checkpoints and p.suffix==".pt" and "resume" not in p.stem):
                add(p,work,Path("revision_work"))
    if pairs and not any(p.suffix==".npz" for p in sources):
        raise FileNotFoundError(f"No paper prediction arrays in {work}. For replay add --paper-work.")
    if checkpoints and not any(p.suffix==".pt" for p in sources):
        raise FileNotFoundError(f"No final checkpoints in {work}.")
    copied,errors=[],[]
    for name,source in sorted(sources.items()):
        path=target/name
        try:
            path.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,path)
            copied.append(dict(path=name.as_posix(),bytes=path.stat().st_size))
        except OSError as err:
            path.unlink(missing_ok=True)
            errors.append(dict(path=name.as_posix(),error=str(err)))
    record=dict(version="paper-reproduction",source=str(root),work_source=str(work),destination=str(target),
                files=copied,copy_errors=errors,bytes=sum(x["bytes"] for x in copied))
    (target/"PAPER_COLLECTION.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(f"{target}: {len(copied)} files, {record['bytes']/1_000_000:.2f} MB")
    return record
