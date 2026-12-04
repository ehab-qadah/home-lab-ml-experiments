"""Pull a dataset and record the exact bytes it came from.

No dataset bytes in git. The manifest (sha256 of every raw file, plus the Kaggle ref and the
pull timestamp) *is* committed, so any MLflow run can be traced back to specific bytes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from .catalog import Dataset

MANIFEST = "MANIFEST.json"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _kaggle_cmd(ds: Dataset) -> list[str]:
    """Competitions and datasets are different endpoints and different flags (`-c` vs `-d`)."""
    if ds.source == "competition":
        return ["kaggle", "competitions", "download", "-c", ds.ref,
                "-p", str(ds.local_dir), "--unzip"]
    return ["kaggle", "datasets", "download", "-d", ds.ref,
            "-p", str(ds.local_dir), "--unzip"]


def pull(ds: Dataset, force: bool = False) -> Path:
    """Download `ds` into its local dir if the file is not already there."""
    ds.local_dir.mkdir(parents=True, exist_ok=True)
    if ds.local_path.exists() and not force:
        print(f"[pull] already present: {ds.local_path}")
        return ds.local_path

    if ds.source != "competition" and "/" not in ds.ref:
        raise SystemExit(f"'{ds.ref}' is not a kaggle slug (owner/dataset)")

    print(f"[pull] {' '.join(_kaggle_cmd(ds)[:5])}")
    subprocess.run(_kaggle_cmd(ds), check=True)
    if not ds.local_path.exists():
        found = sorted(p.name for p in ds.local_dir.glob("*"))
        raise SystemExit(f"expected {ds.filename!r} in {ds.local_dir}, found {found}")
    return ds.local_path


def write_manifest(ds: Dataset) -> Path:
    files = {}
    for path in sorted(ds.local_dir.rglob("*")):
        if path.is_file() and path.name != MANIFEST:
            files[str(path.relative_to(ds.local_dir))] = {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
    payload = {
        "dataset": ds.key,
        "ref": ds.ref,
        "pulled_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "target": ds.target,
        "files": files,
    }
    out = ds.local_dir / MANIFEST
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[pull] manifest -> {out}")
    return out


def read_manifest(ds: Dataset) -> dict:
    path = ds.local_dir / MANIFEST
    if not path.exists():
        raise SystemExit(f"no manifest at {path} — run pull first")
    return json.loads(path.read_text())


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .catalog import get

    ap = argparse.ArgumentParser(description="pull a dataset declared in src/catalog.py")
    ap.add_argument("dataset")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args(argv)

    ds = get(args.dataset)
    existed = ds.local_path.exists()
    pull(ds, force=args.force)
    manifest_path = ds.local_dir / MANIFEST
    if args.force or not manifest_path.exists() or not existed:
        write_manifest(ds)
    manifest = read_manifest(ds)
    for name, meta in manifest["files"].items():
        print(f"[pull] {name}  sha256={meta['sha256'][:16]}…  {meta['bytes']:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
