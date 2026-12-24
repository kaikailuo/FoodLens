"""Stage a fresh run without touching any earlier experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]


def prepare(name):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Use a new directory name under artifacts")
    out = ENGINE / "artifacts" / name
    out.mkdir(parents=True, exist_ok=False)
    source = out / "source"
    package = source / "foodlens"
    # Use the archived code before the later training changes, including its
    # prompt modifications. The screen's original base SHA lacks those edits.
    revision = "683351e99d8c310a223acc40565e5ed694f38183"
    plan = json.loads((HERE / "plan.json").read_text())
    for path in plan["source_hashes"]:
        target = source / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(
            ["git", "show", f"{revision}:foodlens_engineering/{path}"], cwd=ENGINE))
    subprocess.run(["patch", "--batch", "--forward", "-p0", "-i",
                    str(HERE / "caption-b.patch")], cwd=package, check=True)
    for path, expected in plan["source_hashes"].items():
        if hashlib.sha256((source / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source differs from the screened version: {path}")
    for path in HERE.glob("*.py"):
        if path.name != "prepare.py":
            shutil.copyfile(path, out / path.name)
    for name in ("clip-revision.json", "scst.json"):
        shutil.copyfile(HERE / name, out / name)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    prepare(parser.parse_args().name)
