# checks LIME without any dataset or API call: python test_lime.py
import numpy as np
from lime_text import (explain, interpretable_words, kernel_weights, pick_from_matrix, remove_words, sample_around)

# 1. text <-> interpretable representation
assert interpretable_words("God, god and the Church! A church.") == ["god", "and", "the", "church"]  # 'A' is not a word for the model
assert remove_words("God and the Church, god", ["god"]) == " and the Church, "

# 2. sampler: row 0 is x', never an empty vector, reproducible with a seed
Z = sample_around(30, 200, np.random.default_rng(1))
assert Z[0].all() and Z.sum(axis=1).min() >= 1
assert (Z == sample_around(30, 200, np.random.default_rng(1))).all()
assert 1 <= (Z[1:] == 0).sum(axis=1).min() and (Z[1:] == 0).sum(axis=1).max() <= 29

# 3. kernel: x' itself has weight 1, fewer words kept -> smaller weight
pi = kernel_weights(Z)
assert pi[0] == 1.0 and (pi <= 1).all() and (pi > 0).all()
order = np.argsort(Z.sum(axis=1))
assert (np.diff(pi[order]) >= -1e-12).all()

# 4. planted black box: the probability depends on three known words, so LIME must find exactly those, with the right signs
def black_box(texts):
    p = []
    for t in texts:
        ws = set(interpretable_words(t))
        s = 0.5 + 0.25 * ("god" in ws) + 0.15 * ("church" in ws) - 0.2 * ("atheist" in ws)
        p.append([1 - s, s])
    return np.array(p)

doc = "god church atheist " + " ".join(f"filler{i}" for i in range(40))
e = explain(doc, black_box, label=1, K=3, n_samples=2000, seed=0)
got = dict(e.selected)
assert set(got) == {"god", "church", "atheist"}, got
assert got["god"] > got["church"] > 0 > got["atheist"], got
assert abs(got["god"] - 0.25) < 0.03 and abs(got["church"] - 0.15) < 0.03 and abs(got["atheist"] + 0.2) < 0.03, got
assert e.score > 0.99 and abs(e.local_prob - e.original_prob) < 0.03

# 5. K is a hard limit and fewer-than-K is fine
assert len(explain(doc, black_box, K=1, n_samples=1000).selected) == 1
assert len(explain("god church", black_box, K=6, n_samples=200).selected) <= 2

# 6. SP-LIME on the toy matrix of the paper's Fig. 5: f2 is most important, picking rows 2 and 5 covers all but f1
W = np.array([[1, 0, 0, 0, 0],
              [0, 1, 1, 0, 0],
              [0, 1, 0, 0, 0],
              [0, 0, 0, 1, 0],
              [0, 0, 0, 1, 1]])
assert sorted(pick_from_matrix(W, 2)) == [1, 4]
print("ok")
