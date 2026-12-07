"""Aggregate experiment JSONs: mean±SD over seeds, McNemar and Wilcoxon tests."""
import json, glob, sys
import numpy as np
from scipy.stats import binomtest, wilcoxon

D = sys.argv[1] if len(sys.argv) > 1 else "ijcis"
MODELS = ["pd12_svm", "pd120desc_svm", "tdms_1nn", "sarnet", "sarnet_ca", "sarnet_rcm"]
PROP = "sarnet_rcm"


def merge(a, b):
    for t in ["carnatic", "hindustani"]:
        for k in ["pred", "acc", "f1"]:
            a[t][k].update(b[t][k])
    return a


def load(mode):
    if mode == "random":
        r0 = merge(json.load(open(f"{D}/ijcis_random_s0.json")), json.load(open(f"{D}/ijcis_random_s0_rcm.json")))
        rest = [json.load(open(f)) for f in sorted(glob.glob(f"{D}/ijcis_random_s[12]_main.json"))]
        return [r0] + rest
    return [json.load(open(f)) for f in sorted(glob.glob(f"{D}/ijcis_artist_s0_main.json"))]


def mcnemar(y, a, b):
    a, b = np.asarray(a) == y, np.asarray(b) == y
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)


def summary(runs):
    out = {}
    for trad in ["carnatic", "hindustani"]:
        rs = [r[trad] for r in runs if trad in r]
        if not rs:
            continue
        conds = runs[0]["conds"]
        acc = {m: {c: [r["acc"][m][c] for r in rs if m in r["acc"]] for c in conds} for m in MODELS + ["sarnet_rc"] if m in rs[0]["acc"]}
        f1 = {m: {c: [r["f1"][m][c] for r in rs if m in r["f1"]] for c in conds} for m in acc}
        y = np.array(rs[0]["y"])
        # McNemar: RC-SAR-Net vs each model, pooled over seeds and all non-clean conditions
        tests = {}
        for m in acc:
            if m == PROP:
                continue
            per = {}
            for c in conds:
                n10 = n01 = 0
                for r in rs:
                    if m not in r["pred"]:
                        continue
                    a, b, _ = mcnemar(np.array(r["y"]), r["pred"][PROP][c], r["pred"][m][c])
                    n10 += a; n01 += b
                per[c] = {"rc_only": n10, "other_only": n01,
                          "p": binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0}
            diffs = [np.mean(acc[PROP][c]) - np.mean(acc[m][c]) for c in conds]
            w = wilcoxon(diffs) if any(d != 0 for d in diffs) else None
            tests[m] = {"per_cond": per, "wilcoxon_p": float(w.pvalue) if w else 1.0,
                        "mean_diff": float(np.mean(diffs))}
        out[trad] = {"n_seeds": len(rs), "acc": acc, "f1": f1, "tests": tests,
                     "coverage": [r["coverage"] for r in rs], "n_artists": rs[0]["n_artists"]}
    return out


if __name__ == "__main__":
    res = {"random": summary(load("random"))}
    a = load("artist")
    if a:
        res["artist"] = summary(a)
    json.dump(res, open(f"{D}/summary.json", "w"), indent=1, default=float)
    for mode, S in res.items():
        for trad, s in S.items():
            print(f"== {mode} {trad} (seeds={s['n_seeds']})")
            conds = list(s["acc"]["sarnet"].keys())
            print("model".ljust(15) + "".join(c.rjust(14) for c in conds))
            for m in s["acc"]:
                print(m.ljust(15) + "".join(
                    f"{100*np.mean(s['acc'][m][c]):6.1f}±{100*np.std(s['acc'][m][c], ddof=1 if len(s['acc'][m][c]) > 1 else 0):4.1f}".rjust(14) for c in conds))
            for m, t in s["tests"].items():
                print("  RC vs", m, "wilcoxon p=%.4f meandiff=%.3f" % (t["wilcoxon_p"], t["mean_diff"]),
                      {c: round(v["p"], 4) for c, v in t["per_cond"].items()})
