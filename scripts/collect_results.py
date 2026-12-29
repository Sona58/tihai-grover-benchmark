"""Bundle everything I need into one file: results_bundle.zip (results/, logs/, exported configs, environment)."""
import os
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
out = os.path.join(HERE, "results_bundle.zip")
n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for folder in ("results", "logs"):
        for root, _, files in os.walk(os.path.join(HERE, folder)):
            for f in files:
                if f.endswith((".keep", ".done")):
                    continue
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, HERE))
                n += 1
    cfgdir = os.path.join(HERE, "config")
    for f in os.listdir(cfgdir):
        if f.startswith(("predicate_user", "user_")) and f.endswith(".json") and "TEMPLATE" not in f:
            z.write(os.path.join(cfgdir, f), os.path.join("config", f))
            n += 1
print(f"wrote {out} ({n} files, {os.path.getsize(out)/1024:.0f} KB)")
