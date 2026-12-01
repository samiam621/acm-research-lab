# Trains the black box, then explains it with lime_text.py. Run: python run_experiment.py
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from lime_text import explain, submodular_pick

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.9 deprecates SVC(probability=True); fine here

DATA = Path(__file__).with_name("data")
CLASSES = ["atheism", "christianity"]  # label 0, 1
K, N = 6, 3000


def load(seed=0):
    rng = np.random.default_rng(seed)
    n = min(len(list((DATA / c).glob("*.txt"))) for c in CLASSES)  # the paper balances the classes (819 each)
    texts, labels = [], []
    for y, c in enumerate(CLASSES):
        files = sorted((DATA / c).glob("*.txt"), key=lambda p: int(p.stem))
        for i in rng.permutation(len(files))[:n]:
            texts.append(files[i].read_text(errors="ignore"))
            labels.append(y)
    return train_test_split(texts, labels, test_size=0.25, random_state=seed, stratify=labels)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


def main():
    Xtr, Xte, ytr, yte = load()
    clf = make_pipeline(CountVectorizer(binary=True, min_df=2), SVC(kernel="rbf", probability=True, random_state=0))
    clf.fit(Xtr, ytr)
    print(f"train {len(Xtr)} / test {len(Xte)} pages; SVM (RBF, unigrams) held-out accuracy = {accuracy_score(yte, clf.predict(Xte)):.3f}\n")

    # 1. explain a few predictions
    pred = clf.predict_proba(Xte)
    for i in range(4):
        label = int(pred[i].argmax())
        t0 = time.time()
        e = explain(Xte[i], clf.predict_proba, label=label, K=K, n_samples=N, seed=0)
        print(f"test page {i}: true={CLASSES[yte[i]]}, predicted={CLASSES[label]} (p={e.original_prob:.2f}), {len(e.words)} unique words, "
              f"local fidelity R2={e.score:.2f}, g(x')={e.local_prob:.2f}, {time.time() - t0:.1f}s")
        for w, v in e.selected:
            print(f"    {v:+.3f}  {w}")
        print()

    # 2. stability: same page, different random samples -> how much does the top-K change?
    print("stability of top-K words over 5 seeds (mean pairwise Jaccard), 10 test pages:")
    js = []
    for i in range(10):
        label = int(pred[i].argmax())
        tops = [[w for w, _ in explain(Xte[i], clf.predict_proba, label=label, K=K, n_samples=N, seed=s).selected] for s in range(5)]
        js.append(np.mean([jaccard(a, b) for a, b in itertools.combinations(tops, 2)]))
    print(f"    mean {np.mean(js):.2f}, min {np.min(js):.2f}, max {np.max(js):.2f}\n")

    # 3. SP-LIME: pick 5 pages out of 40 to show a user
    exps = [explain(Xte[i], clf.predict_proba, label=int(pred[i].argmax()), K=K, n_samples=1500, seed=0) for i in range(40)]
    picked = submodular_pick(exps, B=5)
    print("SP-LIME picked test pages", picked)
    for i in picked:
        print(f"    page {i}: {', '.join(w for w, _ in exps[i].selected)}")


if __name__ == "__main__":
    main()
