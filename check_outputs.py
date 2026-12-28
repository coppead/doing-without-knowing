#!/usr/bin/env python3
"""
check_outputs.py: compares every file in data/ with its copy in data_reference/ (made by run_all.py before it re-ran
the analyses, from the results that came with the package).

    python3 check_outputs.py            # numbers may differ by 1e-9 (relative), to allow for other processors
    python3 check_outputs.py --tol=0    # exact

For each file: "identical" (same bytes), "same values" (same content; only the order of keys, or numbers within the
tolerance, differ), or "DIFFERENT", with the first places where it differs. Ends with code 1 if any file is different
or missing.
"""
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).parent
NEW, REF = HERE / "data", HERE / "data_reference"
TOL = float(next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tol=")), "1e-9"))


def load(f):
    if f.suffix == ".json":
        return json.loads(f.read_text(encoding="utf-8"))
    if f.suffix == ".jsonl":
        return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    if f.suffix == ".gz":
        import gzip
        return json.loads(gzip.open(f, "rt", encoding="utf-8").read())
    if f.suffix == ".xlsx":
        from openpyxl import load_workbook
        return {ws.title: [[c.value for c in row] for row in ws.iter_rows()] for ws in load_workbook(f)}
    if f.suffix == ".csv":
        return list(csv.reader(f.open(encoding="utf-8", newline="")))
    return f.read_text(encoding="utf-8").splitlines()


def diff(x, y, path, out):
    if len(out) >= 50:
        return
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y), key=str):
            if k not in x or k not in y:
                out.append(f"{path}/{k}: only in the {'new' if k in x else 'reference'} file")
            else:
                diff(x[k], y[k], f"{path}/{k}", out)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append(f"{path}: {len(x)} items, reference has {len(y)}")
        else:
            for i, (u, v) in enumerate(zip(x, y)):
                diff(u, v, f"{path}/{i}", out)
    elif isinstance(x, bool) or isinstance(y, bool) or not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
        if x != y:
            out.append(f"{path}: {str(x)[:60]!r}, reference {str(y)[:60]!r}")
    elif not (x == y or (math.isnan(x) and math.isnan(y)) or abs(x - y) <= TOL * max(abs(x), abs(y), 1e-300)):
        out.append(f"{path}: {x!r}, reference {y!r}")


def main():
    if not REF.exists():
        sys.exit("data_reference/ is missing: run run_all.py, which makes it before re-running the analyses")
    count = {"identical": 0, "same values": 0, "DIFFERENT": 0}
    for ref in sorted(REF.iterdir()):
        new = NEW / ref.name
        if not new.exists():
            status, out = "DIFFERENT", ["missing in data/"]
        elif new.read_bytes() == ref.read_bytes():
            status, out = "identical", []
        else:
            out = []
            diff(load(new), load(ref), "", out)
            status = "DIFFERENT" if out else "same values"
        count[status] += 1
        print(f"  {status:<12} {ref.name}")
        for line in out[:5]:
            print(f"               {line}")
        if len(out) > 5:
            print(f"               ... and {'at least ' if len(out) >= 50 else ''}{len(out) - 5} more")
    print(f"\n{sum(count.values())} files: {count['identical']} identical, {count['same values']} same values, "
          f"{count['DIFFERENT']} different (tolerance {TOL:g})")
    sys.exit(1 if count["DIFFERENT"] else 0)


if __name__ == "__main__":
    main()
