"""Fingerprint DALY-CARE source files without loading the package or records."""

import argparse
import hashlib
import json
from pathlib import Path
import re


# Git blob hashes from RH-CLL-LAB/dalycare_package at a0742b0.
PUBLIC_GRADERS = {
    "AE_anemia.R": "46a0670ac8967943a209a4943b01fcc0d9d9d33d",
    "AE_platelets_decreased.R": "2e6aca32375d68b60b421daea3af6212baec1e48",
    "AE_hypercalcemia.R": "72f8f053eadd9bc6439bb2883bc40b5105d4d3a8",
    "AE_hypocalcemia.R": "f249e2e48866955e1c47aabbbc204f184b97bdff",
}


def fingerprint(path):
    if not path.is_file():
        return {"present": False}
    content = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    result = {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(content).hexdigest(),
        "git_blob": blob,
    }
    if path.name in PUBLIC_GRADERS:
        result["matches_public_a0742b0"] = blob == PUBLIC_GRADERS[path.name]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loader", type=Path, default=Path(
        "/ngc/projects2/dalyca_r/clean_r/load_dalycare_package.R"))
    parser.add_argument("--package-root", type=Path, default=Path(
        "/ngc/projects2/dalyca_r/data/dalycare_r_package"))
    args = parser.parse_args()
    roots = [args.package_root / "current", *sorted((args.package_root / "old").glob("*"))]
    sources = {}
    for root in roots:
        if not (root / "load_functions.R").is_file():
            continue
        paths = [root / "load_functions.R", root / "NPU_codes.R", root / "package_releases.R"]
        paths.extend(root / "functions" / "CTCAE" / name for name in PUBLIC_GRADERS)
        record = {"files": {p.name: fingerprint(p) for p in paths}}
        version_file = root / "package_releases.R"
        if version_file.is_file():
            match = re.search(
                r"""DALYCARE_PACKAGE_VERSION\s*(?:=|<-)\s*['"]([0-9]+)['"]""",
                version_file.read_text(errors="replace"),
            )
            if match:
                record["declared_version"] = match.group(1)
        sources[str(root)] = record
    print(json.dumps({
        "scope": "Source files currently present. Historical selection requires a build log or receipt.",
        "loader": fingerprint(args.loader),
        "releases": sources,
    }, indent=2))


if __name__ == "__main__":
    main()
