"""Numerical check of the operator theory on every recording (Table 2 of the paper).
Usage: python theory_check.py <raga.npz> <out.csv>"""
import sys
import numpy as np, pandas as pd
import feats as F, deep as D
from data import load
from run_experiments import correct


def circ_w1(a, b):
    """W1 on the 1200-cent circle from 1-cent histograms."""
    ha = np.bincount(np.mod(a, 1200).astype(int), minlength=1200) / len(a)
    hb = np.bincount(np.mod(b, 1200).astype(int), minlength=1200) / len(b)
    d = np.cumsum(ha - hb)
    return np.abs(d - np.median(d)).sum()


def main(npz, out):
    recs, _, fps = load(npz); tz = np.load(npz)["tonics"]; fd = fps / D.DS; F.FPS = fd
    rows = []
    for r, f0 in zip(recs, tz):
        th = float(np.mod(-1200 * np.log2(f0 / 440) + 50, 100) - 50)
        c = r["contour"][::D.DS]; v = c[c != F.UNV].astype(float)
        n = np.round(v / 100); nth = np.round((v - th) / 100); dth = v - (nth * 100 + th)
        o = {"trad": r["trad"], "theta": th, "mad_th": np.abs(dth).mean(), "cross": float(np.mean(n != nth))}
        for a in [0.5, 1.0]:
            cc = correct(c, a, th, 0, fd); w = cc[cc != F.UNV]
            o[f"W1_{a}"] = circ_w1(np.round(v), w)
            o[f"TV12_{a}"] = 0.5 * np.abs(F.folded_hist(c, 12) - F.folded_hist(cc, 12)).sum()
        for tau in [0.05, 0.2]:
            cc = correct(c, 1.0, th, tau, fd); w = cc[cc != F.UNV]
            o[f"W1r_{tau}"] = circ_w1(np.round(v), w); o[f"app_{tau}"] = float(np.abs(v - w).mean())
            o[f"res_{tau}"] = float(np.abs(w - (np.round((w - th) / 100) * 100 + th)).mean())
        rows.append(o)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df.groupby("trad").mean(numeric_only=True).round(3).T)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
