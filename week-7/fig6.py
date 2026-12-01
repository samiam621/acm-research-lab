# Reproduces the "faithfulness" experiment of LIME (Ribeiro et al. 2016, Sec 5.2, Figs 6-7):
# train classifiers that are interpretable by construction, then check what fraction of their truly
# used features each explainer recovers with a budget of K=10. Protocol follows the authors'
# lime-experiments/evaluate_explanations.py. Run: ./get_data.sh && python fig6.py [--n 15000]
import argparse
import random
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week-6"))
from lime_text import k_lasso, kernel_weights, sample_around  # my D3 implementation

warnings.filterwarnings("ignore", module="sklearn.linear_model")  # sklearn 1.8 penalty= deprecation notices
DATA = Path(__file__).with_name("data")
K = 10


def load(domain):
    """Same parsing and split as the authors' LoadMultiDomainDataset: unigrams only, each word repeated by count,
    shuffle with random.seed(1), 80/20 split -> 1600 train / 400 test."""
    def words(line):
        z = [tuple(x.split(":")) for x in re.findall(r"\w*?:\d", line)]
        return " ".join(" ".join([w] * int(c)) for w, c in z if "_" not in w)
    random.seed(1)
    pos = [words(l) for l in open(DATA / domain / "positive.review")]
    neg = [words(l) for l in open(DATA / domain / "negative.review")]
    random.shuffle(pos)
    random.shuffle(neg)
    sp, sn = int(len(pos) * .8), int(len(neg) * .8)
    return (pos[:sp] + neg[:sn], np.array([1] * sp + [0] * sn),
            pos[sp:] + neg[sn:], np.array([1] * (len(pos) - sp) + [0] * (len(neg) - sn)))


def train_l1(X, y):
    """Largest C (0.10, 0.09, ...) whose L1 logistic regression uses <= 10 features on every training instance."""
    for c in np.arange(.1, 0, -.01):
        clf = LogisticRegression(penalty="l1", C=c, solver="liblinear").fit(X, y)
        used = X[:, np.flatnonzero(clf.coef_[0])]
        if used.getnnz(axis=1).max() <= 10:
            return clf


def gold_l1(clf, x):
    return set(np.intersect1d(x.indices, np.flatnonzero(clf.coef_[0])))


def gold_tree(clf, x):
    """Features tested on x's root-to-leaf path that are present in x (authors' get_tree_explanation)."""
    nodes = clf.decision_path(x).indices
    f = clf.tree_.feature[nodes]
    return set(np.intersect1d(f[f >= 0], x.indices))


def perturbed(x, Z):
    """Rows of Z (N x d', over x's present features) mapped back to full sparse vectors."""
    idx = x.indices
    P = sparse.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), x.shape[1]))
    return sparse.csr_matrix(Z, dtype=float) @ P


def explain_lime(clf, x, n, rng, sigma=0.25, with_r2=False):
    d = len(x.indices)
    if d <= K:
        return (set(x.indices), 1.0) if with_r2 else set(x.indices)
    Z = sample_around(d, n, rng)
    y = clf.predict_proba(perturbed(x, Z))[:, 1]
    sel, _, _, r2 = k_lasso(Z, y, kernel_weights(Z, sigma=sigma), K)
    return (set(x.indices[sel]), r2) if with_r2 else set(x.indices[sel])


def explain_greedy(clf, x, rng):
    """Remove, one at a time, the present feature whose removal lowers the predicted class's probability most."""
    label = int(clf.predict(x)[0])
    keep = np.ones(len(x.indices), dtype=np.int8)
    picked = []
    for _ in range(min(K, len(keep))):
        cand = np.flatnonzero(keep)
        Z = np.repeat(keep[None], len(cand), axis=0)
        Z[np.arange(len(cand)), cand] = 0
        best = cand[np.argmin(clf.predict_proba(perturbed(x, Z))[:, label])]
        keep[best] = 0
        picked.append(best)
    return set(x.indices[picked])


def explain_random(clf, x, rng):
    return set(rng.choice(x.indices, size=min(K, len(x.indices)), replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15000, help="LIME samples per instance (paper: 15,000)")
    args = ap.parse_args()
    rows = []
    for domain in ["books", "dvd"]:
        tr, ytr, te, yte = load(domain)
        vec = CountVectorizer(lowercase=False, binary=True)
        Xtr, Xte = vec.fit_transform(tr), vec.transform(te)
        models = {"sparse LR": (train_l1(Xtr, ytr), gold_l1),
                  "decision tree": (DecisionTreeClassifier(random_state=1).fit(Xtr, ytr), gold_tree)}
        for name, (clf, gold_fn) in models.items():
            acc = (clf.predict(Xte) == yte).mean()
            golds = [gold_fn(clf, Xte[i]) for i in range(Xte.shape[0])]
            print(f"{domain} / {name}: test acc {acc:.3f}, gold features per instance mean {np.mean([len(g) for g in golds]):.1f}, "
                  f"max {max(len(g) for g in golds)}", flush=True)
            for ename, fn in [("random", lambda c, x, r: explain_random(c, x, r)),
                              ("greedy", lambda c, x, r: explain_greedy(c, x, r)),
                              ("LIME", lambda c, x, r: explain_lime(c, x, args.n, r))]:
                rng = np.random.default_rng(0)
                t0 = time.time()
                rec = [len(g & fn(clf, Xte[i], rng)) / len(g) for i, g in enumerate(golds) if g]
                rows.append((domain, name, ename, 100 * np.mean(rec)))
                print(f"    {ename:7s} recall {100 * np.mean(rec):5.1f}%  over {len(rec)} test instances  ({time.time() - t0:.0f}s)", flush=True)
    print("\n| dataset | classifier | explainer | my recall (%) |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.1f} |")


if __name__ == "__main__":
    main()
