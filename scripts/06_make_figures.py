"""Step 6 - regenerate every figure from the saved results (no training).

Outputs PNGs in figures/ and docs/data.json (the numbers the webpage shows).
"""

import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"cnn": "1-D CNN (deep learning)", "random_forest": "Random forest (classical ML)",
         "dtw_all": "DTW, all templates (non-AI)", "dtw_one_per_class": "DTW, 1 template/class (non-AI)",
         "majority_class": "Majority class"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(os.path.join("figures", name))
    plt.close(fig)


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("docs/figures", exist_ok=True)
    fin = json.load(open("results/final_results.json"))
    sel = json.load(open("results/model_selection.json"))
    leak = json.load(open("results/original_protocol.json"))
    rob = json.load(open("results/robustness.json"))
    data = json.load(open("results/data_summary.json"))
    preds = np.load("results/test_predictions.npz")
    actions = fin["actions"]
    M = fin["methods"]

    # 1. headline accuracy with 95% CI
    order = ["majority_class", "dtw_one_per_class", "dtw_all", "random_forest", "cnn"]
    fig, ax = plt.subplots(figsize=(7, 3))
    for i, k in enumerate(order):
        a, (lo, hi) = M[k]["accuracy"], M[k]["accuracy_ci95"]
        ax.barh(i, a, color=BLUE if k == "cnn" else "#9dc8f7", height=0.55)
        ax.errorbar(a, i, xerr=[[a - lo], [hi - a]], color=INK, capsize=3, lw=1)
        ax.text(hi + 0.01, i, f"{a:.1%}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Test accuracy (subjects 2,4,6,8; 430 recordings) with 95% bootstrap CI")
    ax.grid(axis="y", visible=False)
    save(fig, "accuracy_comparison.png")

    # 2. leakage: original protocol test curves
    fig, ax = plt.subplots(figsize=(7, 3))
    for r in leak["runs"]:
        ax.plot(range(1, 81), r["curve"], color="#9dc8f7", lw=1)
        ax.plot(r["best_epoch"], r["best_epoch_acc"], "o", color=ORANGE, ms=5)
        ax.plot(80, r["final_epoch_acc"], "o", color=BLUE, ms=5)
    ax.axhline(0.8233, color=INK2, ls="--", lw=1)
    ax.text(2, 0.8233 + 0.01, "82.3% reported in original project", color=INK2, fontsize=8)
    ax.set_ylim(0.3, 0.95)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Original protocol: picking the best epoch on the test set (orange) vs. "
                 "the last epoch (blue)", fontsize=9, color=INK)
    save(fig, "leakage_curves.png")

    # 3. per-class recall CNN vs RF vs DTW
    rc = np.array(M["cnn"]["per_class_recall"])
    rr = np.array(M["random_forest"]["per_class_recall"])
    rd = np.array(M["dtw_all"]["per_class_recall"])
    idx = np.argsort(rc)
    fig, ax = plt.subplots(figsize=(7, 7))
    y = np.arange(27)
    for v, c, lab, mk in [(rd, AQUA, NAMES["dtw_all"], "s"), (rr, ORANGE, NAMES["random_forest"], "D"),
                          (rc, BLUE, NAMES["cnn"], "o")]:
        ax.plot(v[idx], y, mk, color=c, label=lab, ms=6, mec="white", mew=1)
    ax.set_yticks(y, [actions[i] for i in idx], fontsize=8)
    ax.set_xlabel("Per-class recall on test subjects (16 recordings per class)")
    ax.set_xlim(-0.03, 1.03)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "per_class_recall.png")

    # 4. confusion matrix (CNN)
    C = np.array(M["cnn"]["confusion"], float)
    Cn = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(Cn, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1)
    ax.set_xticks(range(27), [a[:18] for a in actions], rotation=90, fontsize=7)
    ax.set_yticks(range(27), [a[:18] for a in actions], fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.grid(False)
    for i in range(27):
        for j in range(27):
            if C[i, j] and i != j:
                ax.text(j, i, int(C[i, j]), ha="center", va="center", fontsize=6, color=INK)
    save(fig, "confusion_cnn.png")

    # 5. robustness
    sc = rob["scenarios"]
    labels = ["clean" if s["kind"] == "clean" else f"{s['kind']}\n{s['level']}" for s in sc]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(sc))
    w = 0.27
    for o, (k, c) in enumerate([("cnn", BLUE), ("random_forest", ORANGE), ("dtw_all", AQUA)]):
        ax.bar(x + (o - 1) * w, [s[k] for s in sc], w * 0.92, color=c, label=NAMES[k])
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, "robustness.png")

    # 6. risk-coverage for CNN
    from har.metrics import risk_coverage  # noqa: E402
    fig, ax = plt.subplots(figsize=(5, 3))
    rc_out = {}
    for k, c in [("cnn", BLUE), ("random_forest", ORANGE)]:
        cov, acc, conf = risk_coverage(preds["y"], preds[k])
        ax.plot(cov, acc, color=c, lw=2, label=NAMES[k])
        rc_out[k] = {"coverage": cov[::5], "accuracy": acc[::5], "confidence": conf[::5]}
    ax.set_xlabel("Fraction of recordings the system answers (most confident first)")
    ax.set_ylabel("Accuracy on answered")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "risk_coverage.png")

    # 7. model-selection curves (CV on training subjects)
    fig, ax = plt.subplots(figsize=(7, 3))
    cols = {("crop", False): "#9dc8f7", ("crop", True): "#257de0",
            ("resample", False): "#f9b48f", ("resample", True): "#f47230"}
    for e in sel["cnn"]:
        cfg = e["config"]
        if cfg["epochs"] != 80:
            continue
        lab = f"{cfg['length_mode']}, {'aug' if cfg['augment'] else 'no aug'}"
        ax.plot(range(1, 81), e["mean_curve"], color=cols[(cfg["length_mode"], cfg["augment"])],
                lw=1.6, label=lab)
    ax.set_ylim(0.4, 1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean LOSO validation acc.")
    ax.set_title("CNN model selection (training subjects only, 80-epoch runs)", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "cv_selection_curves.png")

    for f in os.listdir("figures"):
        shutil.copy(os.path.join("figures", f), os.path.join("docs/figures", f))

    # numbers for the webpage
    web = {"data": data, "selection": {k: [{"config": e["config"], "mean_acc": e["mean_acc"],
                                            "fold_acc": e["fold_acc"]} for e in sel[k]]
                                       for k in ("cnn", "rf", "dtw")},
           "selected": sel["selected"], "leakage": {k: v for k, v in leak.items() if k != "runs"},
           "leak_runs": [{k: r[k] for k in ("seed", "best_epoch_acc", "best_epoch", "final_epoch_acc")}
                         for r in leak["runs"]],
           "methods": {k: {kk: v[kk] for kk in v if kk != "confusion"} for k, v in M.items()},
           "confusion_cnn": M["cnn"]["confusion"], "mcnemar": fin["mcnemar"],
           "oracle_cnn_or_rf": fin["oracle_cnn_or_rf"], "actions": actions,
           "robustness": rob, "risk_coverage": rc_out}
    json.dump(web, open("docs/data.json", "w"), indent=1)
    print("figures written:", sorted(os.listdir("figures")))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    main()
