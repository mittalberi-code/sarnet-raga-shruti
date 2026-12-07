"""Experiments: clean and corrected test conditions, three seeds, artist-disjoint folds.
- repeated (3-seed) cross-validation for classical baselines and SAR-Net variants
- realistic pitch correction: A440 concert grid (per-recording offset) and retune speed
- randomised-correction training (RC-SAR-Net)
- artist-disjoint (group) cross-validation
Usage: python run_experiments.py <raga.npz> <out_dir> <mode: random|artist> <seed> [models] [tag]
  models: comma list from sarnet, sarnet_ca, sarnet_rc, sarnet_rcm (default: first three); tag: file-name suffix
"""
import json, sys, time, os
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import feats as F
import deep as D
from data import load

UNV = F.UNV
ALPHAS_TR = [0.0, 0.25, 0.5, 0.75, 1.0]
TAUS_TR = [0.0, 0.02, 0.05, 0.1, 0.2]
# test conditions: (name, grid, alpha, retune time constant in s)
CONDS = [("clean", "T", 0.0, 0.0), ("T0.5", "T", 0.5, 0.0), ("T1", "T", 1.0, 0.0),
         ("A0.5", "A", 0.5, 0.0), ("A1", "A", 1.0, 0.0),
         ("A1_r20", "A", 1.0, 0.02), ("A1_r50", "A", 1.0, 0.05),
         ("A1_r100", "A", 1.0, 0.1), ("A1_r200", "A", 1.0, 0.2)]


def correct(c, alpha, theta=0.0, tau=0.0, fps=None):
    """Generalised correction Q_{alpha,theta,tau}: pull voiced frames towards the grid
    {100n + theta} (cents re tonic) by strength alpha; tau > 0 smooths the applied
    correction with a first-order filter (retune speed), reset at unvoiced frames."""
    if alpha <= 0:
        return c
    x = c.astype(np.float64); m = c != UNV
    d = np.zeros_like(x)
    d[m] = x[m] - (np.round((x[m] - theta) / 100.0) * 100.0 + theta)
    target = alpha * d
    if tau > 0:
        from scipy.signal import lfilter
        k = 1.0 - np.exp(-1.0 / (tau * fps))
        app = np.zeros_like(x)
        app[m] = lfilter([k], [1.0, -(1.0 - k)], target[m])  # smoothing over voiced frames
    else:
        app = target
    out = np.round(x - app); out[~m] = UNV
    return out.astype(np.int32)


def rec_feat(c):
    return np.concatenate([F.pd_feature(c, 120), F.shruti_descriptors(c)])


def svm():
    return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=False))


MODELS_RUN = ["sarnet", "sarnet_ca", "sarnet_rc"]


def main(npz, outdir, mode, seed):
    os.makedirs(outdir, exist_ok=True)
    recs, meta, fps = load(npz)
    tz = np.load(npz)["tonics"]
    for r, f0 in zip(recs, tz):  # A440 grid position in tonic-relative cents, in [-50, 50)
        r["theta"] = float(np.mod(-1200.0 * np.log2(f0 / 440.0) + 50.0, 100.0) - 50.0)
    fps_d = fps / D.DS; F.FPS = fps_d
    R = {"mode": mode, "seed": seed, "conds": [c[0] for c in CONDS]}
    for trad in ["carnatic", "hindustani"]:
        t0 = time.time()
        rr = [r for r in recs if r["trad"] == trad]
        labs = sorted(set(r["raga"] for r in rr)); y = np.array([labs.index(r["raga"]) for r in rr])
        art = np.array([r["artist"] for r in rr])
        C = [r["contour"][::D.DS] for r in rr]
        th_abs = np.array([r["theta"] for r in rr])
        # test-condition contours and features
        CC, RC, P12, TD = {}, {}, {}, {}
        for name, g, a, tau in CONDS:
            Cs = [correct(c, a, th if g == "A" else 0.0, tau, fps_d) for c, th in zip(C, th_abs)]
            CC[name] = Cs
            RC[name] = np.array([rec_feat(c) for c in Cs])
            P12[name] = np.array([F.pd_feature(c, 12) for c in Cs])
            TD[name] = np.sqrt(np.array([F.tdms(c) for c in Cs]))
        print(trad, "features", f"{time.time()-t0:.0f}s", flush=True)
        # randomised-correction training pool: 4 random versions per recording
        rng = np.random.default_rng(1000 + seed)
        pool = [(C, RC["clean"])]
        for k in range(4):
            Cs, Rs = [], []
            for c in C:
                a = ALPHAS_TR[rng.integers(1, 5)]; tau = TAUS_TR[rng.integers(0, 5)]
                th = rng.uniform(-50, 50)
                cc = correct(c, a, th, tau, fps_d); Cs.append(cc); Rs.append(rec_feat(cc))
            pool.append((Cs, np.array(Rs)))
        AUG_RC = {k: p for k, p in enumerate(pool)}
        # mixed pool (RC-SAR-Net, final): clean + 4 tonic-grid + 4 random-offset versions, random retune speed
        pool_m = [(C, RC["clean"])] + pool[1:]
        for a in [0.25, 0.5, 0.75, 1.0]:
            Cs, Rs = [], []
            for c in C:
                tau = TAUS_TR[rng.integers(0, 5)]
                cc = correct(c, a, 0.0, tau, fps_d); Cs.append(cc); Rs.append(rec_feat(cc))
            pool_m.append((Cs, np.array(Rs)))
        AUG_RCM = {k: p for k, p in enumerate(pool_m)}
        # tonic-grid correction-aware pool (original paper)
        AUG_T = {0.0: (C, RC["clean"])}
        for a in [0.25, 0.5, 0.75, 1.0]:
            Cs = [correct(c, a) for c in C]
            AUG_T[a] = (Cs, np.array([rec_feat(c) for c in Cs]))
        print(trad, "pools", f"{time.time()-t0:.0f}s", flush=True)

        if mode == "artist":
            spl = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, art)
        else:
            spl = StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
        folds = list(spl)
        # coverage: test recordings whose raga is absent from training
        cover = [float(np.mean([y[i] in set(y[tr]) for i in te])) for tr, te in folds]
        res = {"y": y.tolist(), "labels": labs, "coverage": cover,
               "n_artists": int(len(set(art)))}
        pred = {}
        # classical, trained on clean
        for mname, X in [("pd12_svm", P12), ("pd120desc_svm", RC)]:
            out = {n: np.zeros(len(y), int) for n in X}
            for tr, te in folds:
                mdl = svm().fit(X["clean"][tr], y[tr])
                for n in X:
                    out[n][te] = mdl.predict(X[n][te])
            pred[mname] = out
        out = {n: np.zeros(len(y), int) for n in TD}
        for tr, te in folds:
            for n in TD:
                out[n][te] = y[tr][np.argmax(TD[n][te] @ TD["clean"][tr].T, 1)]
        pred["tdms_1nn"] = out
        print(trad, "classical", f"{time.time()-t0:.0f}s", flush=True)
        # deep models
        test = {n: (CC[n], RC[n]) for n, *_ in CONDS if n != "clean"}
        allm = {"sarnet": None, "sarnet_ca": AUG_T, "sarnet_rc": AUG_RC, "sarnet_rcm": AUG_RCM}
        for mname in MODELS_RUN:
            aug = allm[mname]
            out = {n: np.zeros(len(y), int) for n in CC}
            for f, (tr, te) in enumerate(folds):
                o = D.train_eval(C, RC["clean"], y, tr, te, len(labs), True, True, epochs=20,
                                 seed=seed, test_C=test, aug=aug)
                for n, p in o.items():
                    out[n][te] = p.argmax(1)
                print(trad, mname, "fold", f, f"{time.time()-t0:.0f}s",
                      round(accuracy_score(y[te], o["clean"].argmax(1)), 3), flush=True)
            pred[mname] = out
        res["pred"] = {m: {n: v.tolist() for n, v in d.items()} for m, d in pred.items()}
        res["acc"] = {m: {n: float(accuracy_score(y, v)) for n, v in d.items()} for m, d in pred.items()}
        res["f1"] = {m: {n: float(f1_score(y, v, average="macro")) for n, v in d.items()} for m, d in pred.items()}
        print(trad, json.dumps({m: {n: round(a, 3) for n, a in d.items()} for m, d in res["acc"].items()}), flush=True)
        R[trad] = res
        json.dump(R, open(f"{outdir}/ijcis_{mode}_s{seed}{TAG}.json", "w"))
    print("DONE", flush=True)


TAG = ""
if __name__ == "__main__":
    if len(sys.argv) > 5:
        MODELS_RUN = sys.argv[5].split(","); TAG = "_" + sys.argv[6]
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
