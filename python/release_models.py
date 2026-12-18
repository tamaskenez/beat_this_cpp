"""
Prepares exported .pte files for a release, or checks a downloaded release.

    python python/release_models.py DIR            writes DIR/SHA256SUMS and DIR/NOTES.md for DIR/*.pte
    python python/release_models.py DIR --verify   checks DIR/*.pte against DIR/SHA256SUMS

NOTES.md lists each model's metadata (the constant methods export_executorch.py stores in it).
"""

import argparse
import hashlib
import sys
from pathlib import Path

from executorch.runtime import Runtime


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_metadata(path: Path) -> dict:
    program = Runtime.get().load_program(path)
    meta = {}
    for name in sorted(program.method_names):
        if name != "forward":
            values = program.load_method(name).execute([])
            if len(values) == 1:
                meta[name] = values[0]
    return meta


def write(directory: Path, ptes: list[Path]) -> None:
    (directory / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in ptes))
    metas = {p: read_metadata(p) for p in ptes}
    first = metas[ptes[0]]
    shared = ["beat_this_pte_version", "executorch_version", "torch_version", "beat_this_commit", "exporter_commit"]
    lines = [
        "Beat This! models exported to ExecuTorch, for the beat_this C++ library.",
        "",
        "Load them with a beat_this library built against the same ExecuTorch version and accepting",
        f"the same .pte version (beat_this_pte_version {first.get('beat_this_pte_version')}).",
        "",
        "| file | checkpoint | backend | size | SHA-256 |",
        "|---|---|---|---|---|",
    ]
    for p in ptes:
        m = metas[p]
        lines.append(f"| {p.name} | {m.get('checkpoint')} | {m.get('backend')} | "
                     f"{p.stat().st_size / 1e6:.1f} MB | `{sha256(p)}` |")
    lines += ["", "Made with:", ""]
    for key in shared:
        values = {str(metas[p].get(key)) for p in ptes}
        lines.append(f"- {key}: {', '.join(sorted(values))}")
    lines += ["", "Checkpoints (SHA-256 of the original PyTorch checkpoint files):", ""]
    for p in ptes:
        lines.append(f"- {metas[p].get('checkpoint')}: `{metas[p].get('checkpoint_sha256')}`")
    lines += [
        "",
        "The model weights are by the Beat This! authors, Institute of Computational Perception,",
        "JKU Linz, released under the MIT license (LICENSE-beat_this.txt): https://github.com/CPJKU/beat_this",
        "",
    ]
    (directory / "NOTES.md").write_text("\n".join(lines))
    print((directory / "NOTES.md").read_text())


def verify(directory: Path, ptes: list[Path]) -> bool:
    expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.lstrip("*")] = digest
    ok = True
    for name, digest in expected.items():
        path = directory / name
        actual = sha256(path) if path.is_file() else "missing"
        print(f"{name}: {'OK' if actual == digest else 'FAILED (' + actual + ')'}")
        ok = ok and actual == digest
    extra = {p.name for p in ptes} - set(expected)
    if extra:
        print(f"not in SHA256SUMS: {', '.join(sorted(extra))}")
    return ok and not extra


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    ptes = sorted(args.dir.glob("*.pte"))
    if not ptes:
        print(f"no .pte files in {args.dir}")
        return 1
    if args.verify:
        return 0 if verify(args.dir, ptes) else 1
    write(args.dir, ptes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
