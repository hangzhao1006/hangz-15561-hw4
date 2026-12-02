"""Step 1 - verify the dataset is complete and identical to the one used for
the reported results (SHA-256 of every file is compared to data_manifest.txt).

Output: results/data_summary.json
"""

import argparse
import collections
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har.data import TEST_SUBJECTS, TRAIN_SUBJECTS, load_dataset  # noqa: E402

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "data_manifest.txt")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/UTD-MHAD")
    ap.add_argument("--write_manifest", action="store_true")
    args = ap.parse_args()
    recs = load_dataset(args.data_root)
    hashes = {os.path.basename(r.path): sha(r.path) for r in recs}
    if args.write_manifest:
        with open(MANIFEST, "w") as f:
            f.writelines(f"{h}  {n}\n" for n, h in sorted(hashes.items()))
        print(f"wrote {MANIFEST}")
    elif os.path.exists(MANIFEST):
        ref = dict(line.split()[::-1] for line in open(MANIFEST))
        missing = sorted(set(ref) - set(hashes))
        changed = sorted(n for n in ref if n in hashes and ref[n] != hashes[n])
        if missing or changed:
            print(f"WARNING: {len(missing)} files missing, {len(changed)} differ from the manifest; "
                  "numbers may not match the webpage exactly.")
        else:
            print("All 861 files match data_manifest.txt")

    lens = np.array([len(r.x) for r in recs])
    per_subj = collections.Counter(r.subject for r in recs)
    per_class = collections.Counter(r.label for r in recs)
    summary = {
        "n_recordings": len(recs),
        "n_train": sum(r.subject in TRAIN_SUBJECTS for r in recs),
        "n_test": sum(r.subject in TEST_SUBJECTS for r in recs),
        "per_subject": dict(sorted(per_subj.items())),
        "per_class_min_max": [min(per_class.values()), max(per_class.values())],
        "length_samples": {"min": int(lens.min()), "median": float(np.median(lens)),
                           "max": int(lens.max())},
        "frac_longer_than_192": float((lens > 192).mean()),
    }
    print(json.dumps(summary, indent=1))
    os.makedirs("results", exist_ok=True)
    json.dump(summary, open("results/data_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
