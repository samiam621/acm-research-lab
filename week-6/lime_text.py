"""LIME for text, written from scratch from Ribeiro, Singh & Guestrin (2016),
"Why Should I Trust You?" (arXiv:1602.04938). Section references are to the paper.

Pieces:
  - interpretable representation x' : binary vector over the document's unique words (Sec 3.1)
  - sample_around                   : perturb x' by switching words off (Sec 3.3)
  - kernel_weights                  : pi_x(z) = exp(-D(x,z)^2 / sigma^2), D = cosine distance (Sec 3.4)
  - explain                         : Algorithm 1, sparse linear explanation via K-LASSO (Sec 3.4)
  - pick_from_matrix / submodular_pick : Algorithm 2, SP-LIME (Sec 4)
Only numpy and sklearn's generic lars_path/Ridge are used. The `lime` package is not used.
"""
import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge, lars_path

# same word definition as sklearn's CountVectorizer default, so a removed word is really invisible to the model
WORD = re.compile(r"\b\w\w+\b")


def interpretable_words(text):
    """Unique lowercase words of `text`, in order of first appearance. These are the d' components of x'."""
    seen = {}
    for w in WORD.findall(text):
        seen.setdefault(w.lower(), None)
    return list(seen)


def remove_words(text, words_to_remove):
    """Rebuild the text with every occurrence of the given words deleted. This maps z' back to the original space z."""
    drop = set(words_to_remove)
    return WORD.sub(lambda m: "" if m.group(0).lower() in drop else m.group(0), text)


def sample_around(d, n_samples, rng):
    """Draw N perturbed binary vectors z' around x' = all ones.
    For each sample the number of words to switch off is itself uniform on 1..d-1 (Sec 3.3),
    so samples range from nearly x' to nearly empty. Row 0 is x' itself."""
    Z = np.ones((n_samples, d), dtype=np.int8)
    if d < 2:
        return Z
    for i in range(1, n_samples):
        k = rng.integers(1, d)  # 1 .. d-1 words removed, never all of them
        Z[i, rng.choice(d, size=k, replace=False)] = 0
    return Z


def kernel_weights(Z, sigma=0.25):
    """pi_x(z') = exp(-D^2 / sigma^2) with D the cosine distance between z' and x' = ones.
    For binary vectors cos(z', x') = sqrt(|z'| / d'), so D = 1 - sqrt(|z'| / d')."""
    d = Z.shape[1]
    cos = np.sqrt(Z.sum(axis=1) / d)
    D = 1.0 - cos
    return np.exp(-(D ** 2) / sigma ** 2)


def k_lasso(Z, y, weights, K):
    """K-LASSO (Sec 3.4): choose K features with the Lasso regularization path, then fit weighted least squares
    on just those features. Returns (selected column ids, coefficients, intercept, weighted R^2)."""
    X = Z.astype(float)
    w = weights / weights.sum()
    xm = w @ X
    ym = w @ y
    sw = np.sqrt(w)[:, None]
    Xc = (X - xm) * sw  # weighted, centered design matrix
    yc = (y - ym) * sw[:, 0]
    _, _, coefs = lars_path(Xc, yc, method="lasso", max_iter=min(X.shape[1], 4 * K + 20))
    nnz = (coefs != 0).sum(axis=0)
    ok = np.where(nnz <= K)[0]
    selected = np.flatnonzero(coefs[:, ok[-1]])  # the last point on the path that still has <= K features
    if len(selected) == 0:
        return selected, np.array([]), float(ym), 0.0
    ridge = Ridge(alpha=1e-6)  # essentially unpenalised weighted least squares
    ridge.fit(X[:, selected], y, sample_weight=weights)
    r2 = ridge.score(X[:, selected], y, sample_weight=weights)
    return selected, ridge.coef_, float(ridge.intercept_), float(r2)


@dataclass
class Explanation:
    words: list           # all d' interpretable words of the instance
    selected: list        # (word, weight) for the K chosen features, largest |weight| first
    intercept: float
    score: float          # weighted R^2 of g on the samples: local fidelity (1 = g matches f around x)
    original_prob: float  # f(x)
    local_prob: float     # g(x') = g at all-ones
    n_samples: int = 0
    sigma: float = 0.0
    weights_by_word: dict = field(default_factory=dict)


def explain(text, predict_fn, label=1, K=6, n_samples=3000, sigma=0.25, seed=0):
    """Algorithm 1. `predict_fn(list_of_texts) -> (n, n_classes)` probabilities; `label` is the class to explain."""
    rng = np.random.default_rng(seed)
    words = interpretable_words(text)
    d = len(words)
    Z = sample_around(d, n_samples, rng)
    texts = [text] + [remove_words(text, [words[j] for j in np.flatnonzero(Z[i] == 0)]) for i in range(1, n_samples)]
    y = np.asarray(predict_fn(texts))[:, label]  # f(z) is the label for g
    pi = kernel_weights(Z, sigma)
    sel, coef, b, r2 = k_lasso(Z, y, pi, K)
    order = np.argsort(-np.abs(coef))
    chosen = [(words[sel[j]], float(coef[j])) for j in order]
    return Explanation(words=words, selected=chosen, intercept=b, score=r2, original_prob=float(y[0]),
                       local_prob=float(b + coef.sum()), n_samples=n_samples, sigma=sigma,
                       weights_by_word=dict(chosen))


def pick_from_matrix(W, B):
    """Algorithm 2 on an explanation matrix W (n instances x d' features, |weights|).
    I_j = sqrt(sum_i W_ij); greedily add the row with the largest gain in coverage c(V) = sum of I_j over
    features present in at least one picked row (Eq. 3). Greedy is a (1-1/e) approximation (Sec 4)."""
    W = np.abs(np.asarray(W, dtype=float))
    I = np.sqrt(W.sum(axis=0))
    covered = np.zeros(W.shape[1], dtype=bool)
    picked = []
    for _ in range(min(B, W.shape[0])):
        gains = [(I * ((W[i] > 0) & ~covered)).sum() if i not in picked else -1.0 for i in range(W.shape[0])]
        best = int(np.argmax(gains))
        picked.append(best)
        covered |= W[best] > 0
    return picked


def submodular_pick(explanations, B):
    """SP-LIME over a list of Explanation objects. Returns indices of the B instances to show a user."""
    vocab = {}
    for e in explanations:
        for w in e.weights_by_word:
            vocab.setdefault(w, len(vocab))
    W = np.zeros((len(explanations), len(vocab)))
    for i, e in enumerate(explanations):
        for w, v in e.weights_by_word.items():
            W[i, vocab[w]] = abs(v)
    return pick_from_matrix(W, B)
