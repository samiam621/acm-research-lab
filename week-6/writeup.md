# Samantha An — Week 6

## What I did

I implemented LIME for text from scratch, following Algorithm 1 of Ribeiro, Singh & Guestrin (2016), in `lime_text.py` (about 130 lines, numpy plus sklearn's generic `lars_path` and `Ridge`; the `lime` package is not used). The steps are:

1. **Interpretable representation.** A page becomes a binary vector over its unique words.
2. **Perturb.** Switch off a uniformly random number of words (1 to d'−1) chosen uniformly at random, then delete those words from the text to get z.
3. **Label.** Run the black box on each z and keep the probability of the class being explained.
4. **Weight.** π(z) = exp(−D²/σ²) with D the cosine distance between z' and x'.
5. **K-LASSO.** Pick K=6 features from the Lasso path on the weighted samples, then refit weighted least squares on just those. The coefficients are the explanation.

I also wrote SP-LIME (Algorithm 2) as `submodular_pick`. The black box is an RBF SVM on unigram counts, trained on the authors' Christianity vs Atheism web page dataset (819 pages per class, a random 25% held out for testing).

## Results

- `python test_lime.py` passes. The key test plants a black box that depends on three known words (+0.25, +0.15, −0.20). LIME picks exactly those three, with the right signs and weights within 0.03, and local R² above 0.99. Another test checks SP-LIME against the toy matrix in the paper's Figure 5 and picks the same rows (2 and 5).
- On the real data, the SVM gets **89.8%** held-out accuracy (full output in `output.txt`).
- The explanations are much weaker on long pages. With K=6 and N=3000 samples, local fidelity (weighted R²) was 0.64 for a 44-word page but only 0.25–0.43 for pages of 600–2,500 unique words, and the top words carry weights around 0.01. Six words cannot describe a model that depends on hundreds.
- The top-6 words also change with the random seed: mean pairwise Jaccard across 5 seeds was 0.58 over 10 pages (min 0.12, max 0.89).
- It is slow on long pages: 1.7 s for the 44-word page, 39 s for the 2,562-word page.
- Some explanations look sensible (`church, christ, faith, god` → Christianity; `atheist, secular, science, humanist` → Atheism). One test page (a Christian page predicted as atheism) is explained mostly by words like `so, want, no, like, not, think`, but its fidelity is only 0.43, so I would not read much into it yet.

## Stuck on or unsure about

- The paper does not give σ for text. I used 0.25 and did not tune it, so I do not know how much the instability above depends on it.
- I could not reproduce the paper's own datasets here (20 newsgroups and the books/DVD reviews were not reachable), so the 89.8% is not comparable to the paper's 94%.
- Is a K=6 explanation of a 2,000-word page still a faithful explanation? Fidelity says no, and I want to know what the lab expects for Week 7.
