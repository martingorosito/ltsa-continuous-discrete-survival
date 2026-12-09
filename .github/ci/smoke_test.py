"""Smoke test: run every notebook end to end on the toy data with reduced settings.

This checks that the code runs; it does not reproduce the paper's numbers. It
  1. shrinks the YAML settings (fewer folds, trees and iterations, first value of each grid),
  2. copies each notebook, overrides the run-size constants given with --set, and
  3. executes the copies in order with nbconvert, stopping at the first error.
The repository's own notebooks and settings are restored afterwards (CI runs on a throwaway checkout).

Usage: python .github/ci/smoke_test.py --notebooks notebooks --set N_BOOTSTRAP=10 --sub 'nsamples=500=>nsamples=50'
"""
import argparse, glob, json, os, re, subprocess, sys
import yaml

CAPS = {"n_estimators": 20, "max_iter": 200, "n_iter": 200, "n_alphas": 10, "cv_folds": 2,
        "epochs": 2, "TM_EPOCHS": 2, "number_of_clauses": 100, "tm_epochs": 2}

def shrink(node, in_grid=False):
    if isinstance(node, dict):
        return {k: cap(k, shrink(v, in_grid)) for k, v in node.items()}
    if isinstance(node, list) and in_grid and node and all(not isinstance(x, (dict, list)) for x in node):
        return node[:1]
    if isinstance(node, list):
        return [shrink(x, in_grid) for x in node]
    return node

def cap(key, value):
    lim = CAPS.get(key)
    if lim is None:
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return min(value, lim)
    if isinstance(value, list):
        return [min(v, lim) if isinstance(v, (int, float)) and not isinstance(v, bool) else v for v in value]
    return value

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebooks", default="notebooks")
    ap.add_argument("--settings", default="settings")
    ap.add_argument("--set", nargs="*", default=[], help="NAME=value overrides for notebook constants")
    ap.add_argument("--sub", nargs="*", default=[], help="'old=>new' text substitutions in notebook code")
    ap.add_argument("--skip", nargs="*", default=[], help="notebook file names to skip")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()

    for f in glob.glob(os.path.join(a.settings, "*.yml")):
        if os.path.basename(f).startswith("dtypes"):
            continue
        data = yaml.safe_load(open(f, encoding="utf-8"))
        data = shrink(data, in_grid="grid" in os.path.basename(f))
        yaml.safe_dump(data, open(f, "w", encoding="utf-8"), sort_keys=False)
        print(f"shrunk {f}")

    overrides = dict(s.split("=", 1) for s in a.set)
    for nb in sorted(glob.glob(os.path.join(a.notebooks, "*.ipynb"))):
        name = os.path.basename(nb)
        if name.startswith("_ci_") or name in a.skip:
            continue
        doc = json.load(open(nb, encoding="utf-8"))
        for cell in doc["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            for k, v in overrides.items():
                src = re.sub(rf"^(\s*){k}\s*=\s*[^\n#]+", rf"\g<1>{k} = {v}  ", src, flags=re.M)
            for s in a.sub:
                old, new = s.split("=>", 1)
                src = src.replace(old, new)
            cell["source"] = src
            cell["outputs"], cell["execution_count"] = [], None
        tmp = os.path.join(a.notebooks, "_ci_" + name)
        json.dump(doc, open(tmp, "w", encoding="utf-8"))
        print(f"::group::{name}", flush=True)
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            f"--ExecutePreprocessor.timeout={a.timeout}", "--output-dir", "/tmp/ci_out", tmp])
        print("::endgroup::", flush=True)
        if r.returncode:
            print(f"::error::{name} failed"); sys.exit(1)
        print(f"ok {name}")

if __name__ == "__main__":
    main()
