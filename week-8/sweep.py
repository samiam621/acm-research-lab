# Extension sweep (see PLAN.md): LIME recall, seed stability and local fidelity vs kernel width sigma and samples N.
# First slice: python sweep.py --domain books --model tree --sigmas 0.1 0.25 0.5 --ns 2000 --seeds 1 --n-reviews 100
import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "week-7"))
import fig6  # reuses the week-7 data loading, gold features and LIME wrapper (data in week-7/data)


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="books", choices=["books", "dvd"])
    ap.add_argument("--model", default="tree", choices=["tree", "lr"])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--ns", type=int, nargs="+", default=[500, 2000, 5000, 15000])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-reviews", type=int, default=100)
    args = ap.parse_args()

    tr, ytr, te, yte = fig6.load(args.domain)
    vec = CountVectorizer(lowercase=False, binary=True)
    Xtr, Xte = vec.fit_transform(tr), vec.transform(te)
    if args.model == "tree":
        clf, gold_fn = DecisionTreeClassifier(random_state=1).fit(Xtr, ytr), fig6.gold_tree
    else:
        clf, gold_fn = fig6.train_l1(Xtr, ytr), fig6.gold_l1
    # fixed subset of test reviews that have at least one gold feature, same for every cell
    ids = [i for i in np.random.default_rng(0).permutation(Xte.shape[0]) if gold_fn(clf, Xte[i])][:args.n_reviews]
    print(f"{args.domain} / {args.model}: {len(ids)} test reviews, {args.seeds} seed(s), K={fig6.K}\n")
    print("| sigma | N | recall (%) | seed Jaccard | fidelity R2 | time (s) |\n|---|---|---|---|---|---|")
    for sigma, n in itertools.product(args.sigmas, args.ns):
        t0 = time.time()
        recalls, jacs, r2s = [], [], []
        for i in ids:
            x, gold = Xte[i], gold_fn(clf, Xte[i])
            runs = [fig6.explain_lime(clf, x, n, np.random.default_rng(s), sigma=sigma, with_r2=True) for s in range(args.seeds)]
            recalls += [len(gold & feats) / len(gold) for feats, _ in runs]
            r2s += [r2 for _, r2 in runs]
            if args.seeds > 1:
                jacs.append(np.mean([jaccard(a, b) for (a, _), (b, _) in itertools.combinations(runs, 2)]))
        jac = f"{np.mean(jacs):.2f}" if jacs else "n/a (1 seed)"
        print(f"| {sigma} | {n} | {100 * np.mean(recalls):.1f} | {jac} | {np.mean(r2s):.2f} | {time.time() - t0:.0f} |", flush=True)


if __name__ == "__main__":
    main()
