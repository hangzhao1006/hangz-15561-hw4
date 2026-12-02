"""Step 7 - build docs/index.html from docs/template.html and results/*.json.

Every number on the webpage is computed here from the saved results, so the
page cannot drift from what the code produced. Also refreshes the results
block in README.md.

    python scripts/07_build_webpage.py [--repo_url URL] [--author NAME]
"""

import argparse
import datetime
import html
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from har.metrics import risk_coverage  # noqa: E402

DEFAULT_REPO = "https://github.com/hangzhao1006/hangz-15561-hw4"
NAMES = {"cnn": "1-D CNN", "random_forest": "Random forest", "dtw_all": "DTW, all templates",
         "dtw_one_per_class": "DTW, 1 template per class", "majority_class": "Always guess the most common class"}
KIND = {"cnn": "deep learning", "random_forest": "classical ML", "dtw_all": "non-AI",
        "dtw_one_per_class": "non-AI", "majority_class": "trivial reference"}
COLOR = {"cnn": "var(--cnn)", "random_forest": "var(--rf)", "dtw_all": "var(--dtw)",
         "dtw_one_per_class": "var(--dtw)", "majority_class": "var(--base)"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def pval(p):
    return "&lt; 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def example_trace(data_root="data/UTD-MHAD", cache="results/example_trace.json"):
    """Accel + gyro magnitude of one test-subject tennis serve, for the hero figure."""
    path = os.path.join(data_root, "Inertial", "a17_s2_t1_inertial.mat")
    if os.path.exists(path):
        from har.data import load_mat
        x = load_mat(path)
        tr = {"file": os.path.basename(path), "label": "tennis serve, test subject 2",
              "acc": np.linalg.norm(x[:, :3], axis=1).round(3).tolist(),
              "gyr": np.linalg.norm(x[:, 3:], axis=1).round(1).tolist()}
        json.dump(tr, open(cache, "w"))
    elif os.path.exists(cache):
        tr = json.load(open(cache))
    else:
        return ""
    acc, gyr = np.array(tr["acc"]), np.array(tr["gyr"])
    W, H, pad = 900, 150, 4
    n = len(acc)
    xs = np.linspace(pad, W - pad, n)

    def path_for(v, top, bottom):
        v = (v - v.min()) / (np.ptp(v) + 1e-9)
        ys = bottom - v * (bottom - top)
        return "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))

    secs = n / 50
    ticks = "".join(
        f'<line x1="{pad + (W - 2 * pad) * t / secs:.1f}" y1="{H - 14}" x2="{pad + (W - 2 * pad) * t / secs:.1f}" '
        f'y2="{H - 10}" stroke="var(--base)" stroke-width="1"/>' for t in range(int(secs) + 1))
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Acceleration and rotation magnitude of a '
           f'{secs:.1f}-second tennis serve recording">'
           f'<line x1="{pad}" y1="{H - 14}" x2="{W - pad}" y2="{H - 14}" stroke="var(--base)" stroke-width="1"/>{ticks}'
           f'<path d="{path_for(gyr, 10, H - 20)}" fill="none" stroke="var(--rf)" stroke-width="1.6" '
           f'stroke-linejoin="round" opacity="0.85"/>'
           f'<path d="{path_for(acc, 10, H - 20)}" fill="none" stroke="var(--cnn)" stroke-width="2" stroke-linejoin="round"/>'
           f'</svg>')
    return (f'<figure class="trace">{svg}<div class="cap"><span><span class="swatch" style="background:var(--cnn)"></span>'
            f'|acceleration| &nbsp; <span class="swatch" style="background:var(--rf)"></span>|rotation rate| '
            f'(each scaled to its own range)</span><span>{tr["file"]} · {tr["label"]} · {n} samples = {secs:.2f} s at 50 Hz</span>'
            f'</div></figure>')


def bars_html(M, order):
    rows = []
    for k in order:
        m = M[k]
        a, (lo, hi) = m["accuracy"], m["accuracy_ci95"]
        mean = np.mean(m["seed_accuracies"]) if "seed_accuracies" in m else a
        tip = (f"{NAMES[k]}: {pct(a)} (95% CI {pct(lo)}–{pct(hi)}), macro-F1 {m['macro_f1']:.3f}"
               + (f"; 5-seed mean {pct(mean)}" if "seed_accuracies" in m else ""))
        rows.append(
            f'<div class="bar" title="{html.escape(tip)}"><div class="lab">{NAMES[k]}<small>{KIND[k]}</small></div>'
            f'<div class="track"><div class="fill" style="width:{100 * a:.2f}%;background:{COLOR[k]}"></div>'
            f'<div class="ci" style="left:{100 * lo:.2f}%;width:{100 * (hi - lo):.2f}%"></div>'
            f'<div class="val" style="left:{100 * hi:.2f}%">{pct(a)}</div></div></div>')
    ticks = "".join(f'<span style="left:{t}%">{t}%</span>' for t in range(0, 101, 20))
    return (f'<figure><div class="bars" role="img" aria-label="Test accuracy by method">{"".join(rows)}'
            f'<div class="axis"><div></div><div class="ticks">{ticks}</div></div></div>'
            f'<figcaption>Test accuracy on subjects 2, 4, 6, 8 (430 recordings). Whiskers: 95% bootstrap '
            f'confidence interval. CNN and forest bars show the seed-0 model; the table gives the 5-seed mean. '
            f'Hover a bar for details.</figcaption></figure>')


def results_table(M, order):
    head = ("<tr><th>Method</th><th>Type</th><th class='r'>Accuracy</th><th class='r'>5-seed mean ± sd</th>"
            "<th class='r'>95% CI</th><th class='r'>Macro-F1</th><th class='r'>Top-3</th></tr>")
    body = []
    for k in order:
        m = M[k]
        seeds = (f"{pct(np.mean(m['seed_accuracies']))} ± {100 * np.std(m['seed_accuracies']):.1f}"
                 if "seed_accuracies" in m else "–")
        lo, hi = m["accuracy_ci95"]
        body.append(f"<tr{' class=hl' if k == 'random_forest' else ''}><td>{NAMES[k]}</td><td>{KIND[k]}</td>"
                    f"<td class='r'>{pct(m['accuracy'])}</td><td class='r'>{seeds}</td>"
                    f"<td class='r'>{pct(lo)}–{pct(hi)}</td><td class='r'>{m['macro_f1']:.3f}</td>"
                    f"<td class='r'>{pct(m['top3_accuracy'])}</td></tr>")
    return (f'<div class="tablebox"><table><thead>{head}</thead><tbody>{"".join(body)}</tbody></table></div>'
            '<p class="col" style="font-size:var(--step--1);color:var(--ink-2)">Accuracy, CI, macro-F1 and top-3 '
            'are for the seed-0 model; the highlighted row is the model chosen by cross-validation.</p>')


def cv_table(sel):
    rows = []
    best = sel["selected"]
    for e in sel["cnn"]:
        c = e["config"]
        chosen = c == best["cnn"]
        rows.append(("1-D CNN", f"{c['length_mode']}, {'augmentation' if c['augment'] else 'no augmentation'}, "
                     f"{c['epochs']} epochs", e, chosen))
    for e in sel["rf"]:
        c = e["config"]
        rows.append(("Random forest", f"features per split = {c['max_features']}, min leaf = {c['min_samples_leaf']}",
                     e, c == best["rf"]))
    for e in sel["dtw"]:
        c = e["config"]
        w = "none" if c["window"] is None else f"{int(100 * c['window'])}%"
        v = "1 template/class" if c["variant"] == "one_per_class" else "all templates"
        chosen = c in (best["dtw_one_per_class"], best["dtw_all"])
        rows.append(("DTW", f"{v}, warping window {w}", e, chosen))
    body = "".join(
        f"<tr{' class=hl' if ch else ''}><td>{m}</td><td>{d}</td><td class='r'>{pct(e['mean_acc'])}</td>"
        f"<td class='r'>{' / '.join(f'{100 * a:.0f}' for a in e['fold_acc'])}</td></tr>"
        for m, d, e, ch in rows)
    return ('<div class="tablebox"><table><thead><tr><th>Model</th><th>Setting</th><th class="r">Mean val. acc.</th>'
            '<th class="r">Folds (held-out subject 1/3/5/7)</th></tr></thead><tbody>' + body +
            '</tbody></table></div><p style="font-size:var(--step--1);color:var(--ink-2);margin-top:8px">'
            'Highlighted: chosen setting. Test subjects are not loaded in this step.</p>')


def invalid_table(rob):
    body = "".join(
        f"<tr><td>{html.escape(r['case'])}</td><td class='{'ok' if r['accepted'] else 'no'}'>"
        f"{'accepted' if r['accepted'] else 'rejected'}</td><td class='mono' style='font-size:0.82rem'>"
        f"{html.escape(r['message'].replace('input: ', ''))}</td></tr>" for r in rob["invalid_inputs"])
    return ('<div class="tablebox"><table><thead><tr><th>Input</th><th>Outcome</th><th>Message shown to the user</th>'
            '</tr></thead><tbody>' + body + '</tbody></table></div>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_url", default=DEFAULT_REPO)
    ap.add_argument("--author", default="Hang Zhao")
    args = ap.parse_args()

    fin = json.load(open("results/final_results.json"))
    sel = json.load(open("results/model_selection.json"))
    leak = json.load(open("results/original_protocol.json"))
    rob = json.load(open("results/robustness.json"))
    data = json.load(open("results/data_summary.json"))
    preds = np.load("results/test_predictions.npz")
    M, A, mc = fin["methods"], fin["actions"], fin["mcnemar"]
    order = ["random_forest", "cnn", "dtw_all", "dtw_one_per_class", "majority_class"]

    from har.cnn import IMUCNN
    n_params = sum(p.numel() for p in IMUCNN().parameters())

    C = np.array(M["cnn"]["confusion"])
    np.fill_diagonal(C, 0)
    top = np.dstack(np.unravel_index(np.argsort(-C.ravel())[:3], C.shape))[0]
    confs = ", ".join(f"{A[i]} → {A[j]} ({C[i, j]}×)" for i, j in top)

    cov, acc, _ = risk_coverage(preds["y"], preds["random_forest"])
    cov, acc = np.array(cov), np.array(acc)
    i80 = int(np.searchsorted(cov, 0.8))
    ok95 = np.where(acc >= 0.95)[0]

    thr = json.load(open("results/thresholds.json"))
    flag = {}
    for k in ("random_forest", "cnn"):
        p = preds[k]
        m = p.max(1) >= thr[k]["threshold"]
        ok = p.argmax(1) == preds["y"]
        flag[k] = ((~m).mean(), ok[~m].mean() if (~m).any() else float("nan"), ok[m].mean())
    sc = {(s["kind"], s["level"]): s for s in rob["scenarios"]}
    cv_cnn = {(e["config"]["length_mode"], e["config"]["augment"], e["config"]["epochs"]): e["mean_acc"]
              for e in sel["cnn"]}
    bc = sel["selected"]["cnn"]
    match = min(leak["runs"], key=lambda r: abs(r["best_epoch_acc"] - 0.8233))
    subj = lambda k: "–".join(pct(v, 0) for v in sorted(M[k]["per_subject_accuracy"].values())[::3])  # noqa: E731
    ci = A.index("right hand catch")
    sec = lambda v: f"{v / 50:.1f}"  # noqa: E731

    V = {
        "author": html.escape(args.author), "repo_url": args.repo_url,
        "repo_url_text": html.escape(args.repo_url.replace("https://", "")),
        "build_date": datetime.date.today().isoformat(),
        "trace_svg": example_trace(),
        "rf_acc_mean": pct(np.mean(M["random_forest"]["seed_accuracies"])),
        "cnn_acc_mean": pct(np.mean(M["cnn"]["seed_accuracies"])),
        "cnn_acc_mean_pm": f"{pct(np.mean(M['cnn']['seed_accuracies']))} ± {100 * np.std(M['cnn']['seed_accuracies']):.1f}",
        "rf_acc_seed0": pct(M["random_forest"]["accuracy"]), "cnn_acc_seed0": pct(M["cnn"]["accuracy"]),
        "dtw_acc": pct(M["dtw_all"]["accuracy"]), "dtw1_acc": pct(M["dtw_one_per_class"]["accuracy"]),
        "maj_acc": pct(M["majority_class"]["accuracy"]),
        "n_rec": str(data["n_recordings"]), "n_train": str(data["n_train"]), "n_test": str(data["n_test"]),
        "len_min_s": sec(data["length_samples"]["min"]), "len_max_s": sec(data["length_samples"]["max"]),
        "len_med_s": sec(data["length_samples"]["median"]),
        "cnn_params": f"{n_params / 1e6:.2f} M", "params_per_rec": f"{round(n_params / data['n_train'], -2):,.0f}",
        "cv_table": cv_table(sel), "bars": bars_html(M, order), "results_table": results_table(M, order),
        "invalid_table": invalid_table(rob),
        "rf_vs_dtw_gain": str(mc["random_forest_vs_dtw_all"]["only_a_correct"] - mc["random_forest_vs_dtw_all"]["only_b_correct"]),
        "cnn_vs_dtw_gain": str(mc["cnn_vs_dtw_all"]["only_a_correct"] - mc["cnn_vs_dtw_all"]["only_b_correct"]),
        "p_rf_dtw": pval(mc["random_forest_vs_dtw_all"]["p_value"]), "p_cnn_dtw": pval(mc["cnn_vs_dtw_all"]["p_value"]),
        "p_cnn_rf": pval(mc["cnn_vs_random_forest"]["p_value"]),
        "cnn_only": str(mc["cnn_vs_random_forest"]["only_a_correct"]), "rf_only": str(mc["cnn_vs_random_forest"]["only_b_correct"]),
        "cv_rf": pct(max(e["mean_acc"] for e in sel["rf"])), "cv_cnn": pct(max(e["mean_acc"] for e in sel["cnn"])),
        "oracle": pct(fin["oracle_cnn_or_rf"]),
        "rf_catch": pct(M["random_forest"]["per_class_recall"][ci], 0), "cnn_catch": pct(M["cnn"]["per_class_recall"][ci], 0),
        "top_confusions": confs, "cnn_subj_range": subj("cnn"), "rf_subj_range": subj("random_forest"),
        "cov80": pct(cov[i80], 0), "acc_at_cov80": pct(acc[i80]),
        "cov_at_95": pct(cov[ok95[-1]], 0) if len(ok95) else "none",
        "thr_rf": f"{thr['random_forest']['threshold']:.2f}", "thr_cnn": f"{thr['cnn']['threshold']:.2f}",
        "rf_flag_frac": pct(flag["random_forest"][0]), "rf_flag_acc": pct(flag["random_forest"][1], 0),
        "rf_ans_acc": pct(flag["random_forest"][2], 0), "cnn_flag_frac": pct(flag["cnn"][0]),
        "rob_clean_rf": pct(sc[("clean", None)]["random_forest"]),
        "rob_noise50_rf": pct(sc[("noise", 0.5)]["random_forest"]), "rob_noise50_cnn": pct(sc[("noise", 0.5)]["cnn"]),
        "rob_noise50_dtw": pct(sc[("noise", 0.5)]["dtw_all"]),
        "rob_trunc30_cnn": pct(sc[("truncate", 0.3)]["cnn"]), "rob_trunc30_rf": pct(sc[("truncate", 0.3)]["random_forest"]),
        "rob_trunc30_dtw": pct(sc[("truncate", 0.3)]["dtw_all"]), "rob_slow_cnn": pct(sc[("speed", 0.8)]["cnn"]),
        "leak_best": f"{pct(leak['best_epoch_mean'])} ± {100 * leak['best_epoch_std']:.1f}",
        "leak_final": f"{pct(leak['final_epoch_mean'])} ± {100 * leak['final_epoch_std']:.1f}",
        "leak_gap": f"{100 * (leak['best_epoch_mean'] - leak['final_epoch_mean']):.1f}",
        "leak_match_seed": str(match["seed"]), "leak_match_acc": pct(match["best_epoch_acc"], 2),
        "cv_cnn40": pct(cv_cnn[(bc["length_mode"], bc["augment"], 40)]),
        "cv_cnn80": pct(cv_cnn[(bc["length_mode"], bc["augment"], 80)]),
    }
    tpl = open("docs/template.html").read()
    missing = set(re.findall(r"{{(\w+)}}", tpl)) - set(V)
    if missing:
        raise SystemExit(f"template placeholders without values: {sorted(missing)}")
    for k, v in V.items():
        tpl = tpl.replace("{{" + k + "}}", v)
    open("docs/index.html", "w").write(tpl)
    open("docs/.nojekyll", "w").close()

    # README results block
    rows = "\n".join(
        f"| {NAMES[k]} | {KIND[k]} | {pct(M[k]['accuracy'])} | "
        + (f"{pct(np.mean(M[k]['seed_accuracies']))} ± {100 * np.std(M[k]['seed_accuracies']):.1f}" if "seed_accuracies" in M[k] else "–")
        + f" | {M[k]['macro_f1']:.3f} |" for k in order)
    block = ("<!-- RESULTS:START -->\n## Results (test subjects 2, 4, 6, 8)\n\n"
             "| Method | Type | Accuracy (seed 0) | 5-seed mean ± sd | Macro-F1 |\n|---|---|---|---|---|\n" + rows +
             f"\n\nCNN vs random forest: McNemar p = {mc['cnn_vs_random_forest']['p_value']:.2f} (tie). "
             f"Both beat DTW (p = {mc['cnn_vs_dtw_all']['p_value']:.3f} and {mc['random_forest_vs_dtw_all']['p_value']:.3f}).  \n"
             f"Original project's protocol (best epoch picked on test): {V['leak_best']}; last epoch: {V['leak_final']}.\n"
             "<!-- RESULTS:END -->")
    readme = open("README.md").read()
    readme = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", block, readme, flags=re.S)
    open("README.md", "w").write(readme)
    print("wrote docs/index.html and README results block")


if __name__ == "__main__":
    main()
