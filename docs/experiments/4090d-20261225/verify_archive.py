"""Run the two original validators against the untouched package on Windows.

Use disposable scripts for case-sensitive path sorting and LF-only SVG output.
No changes to scoring, paired bootstrap, tolerances or manifest checks.
"""
import hashlib
import tarfile
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parents[3] / "outputs"
name = "foodlens-4090d-20261225-191100"
archive = here / (name + ".tar.gz")
expected = "275664f39a92492ae40c8f678a3795ef1ddd46392f592ebce0d7176c4d8bb7c1"


def replace_once(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError("Unexpected script version: " + old)
    return src.replace(old, new)


def main():
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Archive hash mismatch")
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               TMPDIR=str(here), TMP=str(here), TEMP=str(here))
    with tempfile.TemporaryDirectory(dir=here) as tmp:
        # Only the checksum-pinned package is used. Never execute from an unpacked user directory.
        work = Path(tmp)
        root = work / name
        with tarfile.open(archive, "r:gz") as tf:
            for member in tf:
                target = (work / member.name).resolve()
                if not target.is_relative_to(root.resolve()):
                    raise ValueError(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        shutil.copyfile(root / "night_stats.py", work / "night_stats.py")
        for sub in ["first-round", ""]:
            source, dest = root / sub, work / sub
            dest.mkdir(exist_ok=True)
            for script in ["verify.py", "recompute.py", "figures.py"]:
                code = (source / script).read_text(encoding="utf8")
                if script == "verify.py":
                    code = replace_once(code, "str(root/script)", "str(Path(__file__).parent/script)")
                    if not sub:
                        code = replace_once(code, "root=Path(__file__).resolve().parent",
                                            "root=Path(sys.argv[1]).resolve()")
                        code = replace_once(code, "str(root/'first-round/verify.py')",
                                            "str(Path(__file__).parent/'first-round/verify.py'),str(root/'first-round')")
                elif script == "recompute.py" and sub:
                    code = replace_once(code, "sorted((root/'derived').glob(task+'_*.csv'))",
                                        "sorted((root/'derived').glob(task+'_*.csv'), key=lambda p: p.name)")
                elif script == "figures.py":
                    # Match the original server's LF text mode. CSV files already use newline=''.
                    lines = code.splitlines(keepends=True)
                    index, = [i for i, line in enumerate(lines) if ".write_text(" in line]
                    lines[index] = replace_once(lines[index], "encoding='utf-8')",
                                                 "encoding='utf-8',newline='\\n')")
                    code = "".join(lines)
                (dest / script).write_text(code, encoding="utf8", newline="\n")
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(work / "verify.py"), str(root)],
                       env=env, cwd=work, check=True)
    print("Archive and original files unchanged. Windows compatibility checks passed.")


if __name__ == "__main__":
    main()
