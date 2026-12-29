"""Compare recomputed rows to the published table without rewriting either archive."""
import csv
from math import isclose
from pathlib import Path


def check(name, rows):
    path = Path(__file__).with_name(name)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(rows[0]):
            raise ValueError(f"Unexpected columns in {name}")
        for index, (saved, actual) in enumerate(zip(reader, rows, strict=True), 2):
            for field, value in actual.items():
                cell = saved[field]
                if cell == str(value):
                    continue
                if not isinstance(value, str) and isclose(float(cell), value, abs_tol=1e-10, rel_tol=1e-12):
                    continue
                raise ValueError(f"{name} row {index}, {field}: {cell!r} vs {value!r}")
    print("PASS", name, len(rows))
