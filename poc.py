"""Proof of concept: population vs per-patient (U-LiRA) auditing of
patient-level federated unlearning on the four-centre UCI Heart Disease data
(the FLamby Fed-Heart-Disease split).

Usage:
    python poc.py    # downloads the four UCI files into data/ on first run,
                     # then runs 80 federated runs x 5 arms and writes results/

Runtime is under a minute on a laptop CPU. Python 3.9+, numpy, pandas,
scipy and scikit-learn.
"""
import hashlib
import os
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "results")

# ---------------------------------------------------------------------------
# 0. Download the processed UCI files if they are not already in data/
#    Canonical source: UCI Machine Learning Repository, Heart Disease,
#    https://doi.org/10.24432/C52P4X. The files below are byte-identical
#    GitHub mirrors (SHA-256 prefixes checked).
# ---------------------------------------------------------------------------
MIRROR = {"cleveland": ("nyuvis/datasets/master/heart", "a74b7efa387b"),
          "hungarian": ("jeffheaton/proben1/master/heart", "d1ad108f7857"),
          "switzerland": ("nyuvis/datasets/master/heart", "834a405ccf5b"),
          "va": ("nyuvis/datasets/master/heart", "e7c93d8d0d2a")}
os.makedirs(DATA, exist_ok=True)
for _name, (_repo, _sha) in MIRROR.items():
    _path = os.path.join(DATA, f"processed.{_name}.data")
    if not os.path.exists(_path):
        _url = f"https://raw.githubusercontent.com/{_repo}/processed.{_name}.data"
        with urllib.request.urlopen(_url, timeout=30) as _r:
            open(_path, "wb").write(_r.read())
    _h = hashlib.sha256(open(_path, "rb").read()).hexdigest()[:12]
    if _h != _sha:
        print(f"warning: {_path} has SHA-256 {_h}, expected {_sha}")

# ---------------------------------------------------------------------------
# 1. Data: four centres, 10 features, binary outcome (num > 0)
# ---------------------------------------------------------------------------
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak", "slope", "ca", "thal", "num"]
SITES = ["cleveland", "hungarian", "switzerland", "va"]
FEAT = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
        "exang", "oldpeak"]

frames = []
for i, n in enumerate(SITES):
    df = pd.read_csv(os.path.join(DATA, f"processed.{n}.data"), header=None,
                     names=COLS, na_values="?")
    df["site"] = i
    frames.append(df)
raw = pd.concat(frames, ignore_index=True)
d = raw.drop(columns=["slope", "ca", "thal"]).dropna().reset_index(drop=True)
d["y"] = (d["num"] > 0).astype(int)

SEED = 20261218
rng0 = np.random.default_rng(SEED)
X = pd.get_dummies(d[FEAT], columns=["cp", "restecg"], dtype=float)
Xv = X.values.astype(float)
y = d["y"].values
site = d["site"].values
idx = np.arange(len(d))

# 70/30 split within each centre
tr_idx, te_idx = [], []
for s in range(4):
    ii = idx[site == s]
    strat = y[ii] if min(np.bincount(y[ii])) >= 2 else None
    a, b = train_test_split(ii, test_size=0.3, random_state=SEED + s, stratify=strat)
    tr_idx += list(a)
    te_idx += list(b)
tr_idx = np.array(tr_idx)
te_idx = np.array(te_idx)

# 20 candidate patients from the Cleveland training set; each gets a second,
# slightly perturbed record at the Hungarian site (a patient seen at two sites)
cle_tr = tr_idx[site[tr_idx] == 0]
pool = rng0.choice(cle_tr, 20, replace=False)
dup = d.loc[pool].copy()
dup["trestbps"] = dup["trestbps"] + np.round(rng0.normal(0, 3, 20))
dup["chol"] = dup["chol"] + np.round(rng0.normal(0, 10, 20))
dup["thalach"] = dup["thalach"] + np.round(rng0.normal(0, 3, 20))
dup["site"] = 1
Xdup = (pd.get_dummies(dup[FEAT], columns=["cp", "restecg"], dtype=float)
        .reindex(columns=X.columns, fill_value=0.0).values)
XA = np.vstack([Xv, Xdup])
yA = np.concatenate([y, dup["y"].values])
sA = np.concatenate([site, np.ones(20, int)])
dup_idx = np.arange(len(d), len(d) + 20)
base_tr = np.setdiff1d(tr_idx, pool)
allfit = np.concatenate([tr_idx, dup_idx])
mu = XA[allfit].mean(0)
sd = XA[allfit].std(0) + 1e-8
Z = (XA - mu) / sd
print("records", len(d), "train", len(tr_idx), "test", len(te_idx))

# ---------------------------------------------------------------------------
# 2. Model: one-hidden-layer MLP trained with FedAvg over four clients
# ---------------------------------------------------------------------------
H, L2 = 32, 1e-4


def init(rng):
    p = Z.shape[1]
    return {"W1": rng.normal(0, 1 / np.sqrt(p), (p, H)), "b1": np.zeros(H),
            "w2": rng.normal(0, 1 / np.sqrt(H), H), "b2": 0.0}


def fwd(th, Xb):
    h = np.tanh(Xb @ th["W1"] + th["b1"])
    return h, h @ th["w2"] + th["b2"]


def prob(th, ii):
    return 1 / (1 + np.exp(-fwd(th, Z[ii])[1]))


def grad(th, ii, sign=1.0):
    Xb, yb = Z[ii], yA[ii]
    h, z = fwd(th, Xb)
    p = 1 / (1 + np.exp(-z))
    g = (p - yb) / len(ii)
    gh = np.outer(g, th["w2"]) * (1 - h ** 2)
    G = {"W1": Xb.T @ gh, "b1": gh.sum(0), "w2": h.T @ g, "b2": g.sum()}
    return {k: sign * G[k] + (L2 * th[k] if k in ("W1", "w2") else 0) for k in G}


def copy(th):
    return {k: (v.copy() if hasattr(v, "copy") else v) for k, v in th.items()}


def local(th, ii, rng, epochs=2, lr=0.15, bs=16):
    th = copy(th)
    for _ in range(epochs):
        perm = rng.permutation(ii)
        for s in range(0, len(perm), bs):
            G = grad(th, perm[s:s + bs])
            for k in th:
                th[k] = th[k] - lr * G[k]
    return th


def fedavg(train_ii, rng, rounds=60, th=None):
    clients = [train_ii[sA[train_ii] == s] for s in range(4)]
    th = init(rng) if th is None else th
    for _ in range(rounds):
        ups = [(local(th, c, rng), len(c)) for c in clients if len(c) > 0]
        n = sum(w for _, w in ups)
        th = {k: sum(u[k] * w for u, w in ups) / n for k in th}
    return th


def approx_unlearn(th, forget_ii, retain_ii, rng, steps=10, lr=0.05, clip=1.0, repair=5):
    """Clipped gradient ascent on the forget set, then FedAvg repair rounds."""
    th = copy(th)
    for _ in range(steps):
        G = grad(th, forget_ii, sign=-1.0)
        nrm = np.sqrt(sum(np.sum(np.asarray(G[k]) ** 2) for k in G))
        f = min(1.0, clip / (nrm + 1e-12))
        for k in th:
            th[k] = th[k] - lr * f * G[k]
    return fedavg(retain_ii, rng, rounds=repair, th=th)


def score(th, k):
    """Patient-level score: mean logit of p(true label) over both records."""
    ii = np.array([pool[k], dup_idx[k]])
    p = np.clip(prob(th, ii), 1e-6, 1 - 1e-6)
    yt_ = yA[ii]
    pt = np.where(yt_ == 1, p, 1 - p)
    return np.mean(np.log(pt / (1 - pt)))


# ---------------------------------------------------------------------------
# 3. 80 runs; in each, a random 10 of the 20 patients are members
# ---------------------------------------------------------------------------
NR = 80
ARMS = ["orig", "exact", "exact_site", "approx", "approx_site"]
S = {a: np.zeros((NR, 20)) for a in ARMS}
M = np.zeros((NR, 20), bool)
Pte = {a: np.zeros((NR, len(te_idx))) for a in ARMS}
Pret = {a: [] for a in ARMS}
t0 = time.time()
for r in range(NR):
    rng = np.random.default_rng(1000 + r)
    inK = rng.choice(20, 10, replace=False)
    M[r, inK] = True
    F0, F1 = pool[inK], dup_idx[inK]
    th = {}
    th["orig"] = fedavg(np.concatenate([base_tr, F0, F1]), np.random.default_rng(5000 + r))
    th["exact"] = fedavg(base_tr, np.random.default_rng(6000 + r))
    th["exact_site"] = fedavg(np.concatenate([base_tr, F1]), np.random.default_rng(7000 + r))
    th["approx"] = approx_unlearn(th["orig"], np.concatenate([F0, F1]), base_tr,
                                  np.random.default_rng(8000 + r))
    th["approx_site"] = approx_unlearn(th["orig"], F0, np.concatenate([base_tr, F1]),
                                       np.random.default_rng(9000 + r))
    for a in ARMS:
        S[a][r] = [score(th[a], k) for k in range(20)]
        Pte[a][r] = prob(th[a], te_idx)
        Pret[a].append(prob(th[a], base_tr))
    if (r + 1) % 10 == 0:
        print(f"run {r + 1}/{NR}  {time.time() - t0:.0f} s")
for a in ARMS:
    Pret[a] = np.array(Pret[a])

# ---------------------------------------------------------------------------
# 4. Population attack vs per-example U-LiRA (64 shadow runs, 16 evaluation runs)
# ---------------------------------------------------------------------------
sh, ev = np.arange(64), np.arange(64, 80)


def ulira(Sa):
    LR = np.zeros((len(ev), 20))
    for k in range(20):
        si = Sa[sh, k][M[sh, k]]
        so = Sa[sh, k][~M[sh, k]]
        mi, vi = si.mean(), max(si.std(), 1e-3)
        mo, vo = so.mean(), max(so.std(), 1e-3)
        LR[:, k] = norm.logpdf(Sa[ev, k], mi, vi) - norm.logpdf(Sa[ev, k], mo, vo)
    return LR


def boot_auc(lab, sc, B=1000, seed=0):
    r = np.random.default_rng(seed)
    n = len(lab)
    v = []
    for _ in range(B):
        ii = r.integers(0, n, n)
        if lab[ii].min() == lab[ii].max():
            continue
        v.append(roc_auc_score(lab[ii], sc[ii]))
    return np.percentile(v, [2.5, 97.5])


rows, perpat = [], {}
lab = M[ev].ravel()
for a in ARMS:
    LR = ulira(S[a])
    pop = S[a][ev]
    ci_p = boot_auc(lab, pop.ravel())
    ci_u = boot_auc(lab, LR.ravel())
    pk = []
    for k in range(20):
        l = M[ev, k]
        pk.append(roc_auc_score(l, LR[:, k]) if 0 < l.sum() < len(l) else np.nan)
    pk = np.array(pk)
    perpat[a] = pk
    thr = np.quantile(LR.ravel()[~lab], 0.95)
    rows.append(dict(arm=a, pop_auc=roc_auc_score(lab, pop.ravel()), pop_lo=ci_p[0], pop_hi=ci_p[1],
                     ulira_auc=roc_auc_score(lab, LR.ravel()), u_lo=ci_u[0], u_hi=ci_u[1],
                     ulira_tpr_at5fpr=(LR.ravel()[lab] > thr).mean(),
                     n_pat_auc_ge_075=int(np.nansum(pk >= 0.75)), median_pat_auc=np.nanmedian(pk)))
res = pd.DataFrame(rows).round(3)

# ---------------------------------------------------------------------------
# 5. Clinical metrics on the held-out test set
# ---------------------------------------------------------------------------
yt = y[te_idx]
sext = d["sex"].values[te_idx]
aget = d["age"].values[te_idx]


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cal_slope(p):  # unpenalised logistic recalibration
    return LogisticRegression(C=1e10, max_iter=1000).fit(lg(p)[:, None], yt).coef_[0, 0]


def citl(p):  # calibration-in-the-large: intercept with the logit as offset
    o, a = lg(p), 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + o)))
        a += np.sum(yt - q) / np.sum(q * (1 - q))
    return a


def tpr(p, m):
    mm = m & (yt == 1)
    return (p[mm] >= 0.5).mean()


def metrics(p):
    return dict(auroc=roc_auc_score(yt, p), brier=np.mean((p - yt) ** 2), slope=cal_slope(p), citl=citl(p),
                auc_gap_sex=roc_auc_score(yt[sext == 1], p[sext == 1]) - roc_auc_score(yt[sext == 0], p[sext == 0]),
                eo_gap_sex=tpr(p, sext == 1) - tpr(p, sext == 0),
                eo_gap_age=tpr(p, aget >= 55) - tpr(p, aget < 55))


clin = {a: pd.DataFrame([metrics(Pte[a][r]) for r in range(NR)]) for a in ARMS}
tab = pd.DataFrame({a: clin[a].mean() for a in ARMS}).T
tsd = pd.DataFrame({a: clin[a].std() for a in ARMS}).T

# ---------------------------------------------------------------------------
# 6. Save result tables
# ---------------------------------------------------------------------------
NAMES = {"orig": "No removal (reference)",
         "exact": "Exact federated retraining without R_p",
         "exact_site": "Exact retraining, site A record only (linkage missed)",
         "approx": "Approximate: gradient ascent + 5 repair rounds, both sites",
         "approx_site": "Approximate, site A record only (linkage missed)"}
out = res.copy()
out.insert(1, "description", out.arm.map(NAMES))
for c in ["auroc", "brier", "slope", "citl", "auc_gap_sex", "eo_gap_sex", "eo_gap_age"]:
    out[c + "_mean"] = out.arm.map(tab[c]).round(3)
    out[c + "_sd"] = out.arm.map(tsd[c]).round(3)
out["retained_mean_abs_dp_vs_exact"] = [round(np.mean(np.abs(Pret[a] - Pret["exact"])), 4) for a in out.arm]
pp = pd.DataFrame({"k": range(20), "auc_approx": perpat["approx"], "auc_exact": perpat["exact"],
                   "auc_site": perpat["approx_site"], "label": yA[pool]})
os.makedirs(OUT, exist_ok=True)
out.to_csv(os.path.join(OUT, "poc_results_by_arm.csv"), index=False)
pp.round(3).to_csv(os.path.join(OUT, "poc_per_patient_ulira_auc.csv"), index=False)
print(out[["arm", "pop_auc", "ulira_auc", "auroc_mean", "slope_mean", "citl_mean"]].to_string(index=False))
print(f"done in {time.time() - t0:.0f} s; tables written to {OUT}")
