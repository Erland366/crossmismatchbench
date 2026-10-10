"""Build a reference pack from a finished NVIDIA reference run (Q47, E7).

The pack is a directory holding copies of the run's artifacts, the site list
and inventory the captures were made with, and `pack.json`: a ReferencePack
record with the sha256 of every file. `verify_pack` re-hashes everything, so a
target user can check the pack before comparing against it.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from .levels import Track, Vendor
from .model import ModelSpec
from .record import ReferencePack, read_record, write_record
from .stack import stack_from_dict
from .workload import InputSet, Mode, Workload

ROLES = {
    "top_k": "top_k.safetensors",
    "tokens": "tokens.json",
    "probe_logits": "probe_logits.safetensors",
    "record": "record.json",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pack(run_dir: Path, pack_dir: Path, sites: Path, inventory: Path, pack_id: str) -> ReferencePack:
    """Copy a reference run into a pack. Refuses non-NVIDIA runs and existing pack dirs."""
    run_dir, pack_dir = Path(run_dir), Path(pack_dir)
    rec = read_record(run_dir / "record.json")
    stack = stack_from_dict(rec["stack"])
    if stack.vendor is not Vendor.NVIDIA or rec["role"] != "reference":
        raise ValueError(f"{run_dir}: a reference pack is built from an NVIDIA reference run "
                         f"(got vendor {stack.vendor.value}, role {rec['role']})")
    if pack_dir.exists():
        raise FileExistsError(f"refusing to overwrite {pack_dir}")
    pack_dir.mkdir(parents=True)
    files: dict[str, str] = {}
    for role, name in ROLES.items():
        if (run_dir / name).exists():
            shutil.copy2(run_dir / name, pack_dir / name)
            files[role] = name
    if (run_dir / "captures").is_dir():
        shutil.copytree(run_dir / "captures", pack_dir / "captures")
        for f in sorted((pack_dir / "captures").iterdir()):
            files[f"captures/{f.name}"] = f"captures/{f.name}"
    for role, src in (("site_list", Path(sites)), ("inventory", Path(inventory))):
        shutil.copy2(src, pack_dir / src.name)
        files[role] = src.name
    sha = {role: _sha256(pack_dir / rel) for role, rel in files.items()}
    w = rec["workload"]
    workload = Workload(w["name"], Track(w["track"]), Mode(w["mode"]), InputSet(**w["inputs"]),
                        max_new_tokens=w["max_new_tokens"], top_k_saved=w["top_k_saved"])
    m = rec["model"]
    pack = ReferencePack(
        pack_id=pack_id, reference_run=rec["run_id"], model=ModelSpec(m["hf_id"], m["revision"], m.get("family")),
        workload=workload, reference_stack=stack, site_list=Path(sites).name, inventory=Path(inventory).name,
        files=files, sha256=sha,
    )
    write_record(pack, pack_dir / "pack.json")
    return pack


def verify_pack(pack_dir: Path) -> None:
    """Re-hash every file named in pack.json; raise on any difference or missing file."""
    pack = read_record(Path(pack_dir) / "pack.json")
    bad = []
    for role, rel in pack["files"].items():
        p = Path(pack_dir) / rel
        if not p.exists():
            bad.append(f"{role}: missing {rel}")
        elif _sha256(p) != pack["sha256"][role]:
            bad.append(f"{role}: hash differs for {rel}")
    if bad:
        raise ValueError(f"reference pack {pack_dir} failed verification:\n  - " + "\n  - ".join(bad))
