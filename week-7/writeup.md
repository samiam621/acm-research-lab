# Samantha An — Week 7

## What I did

I reproduced the faithfulness experiment from Section 5.2 of the LIME paper (Figures 6 and 7). Two classifiers are interpretable by construction: an L1 logistic regression and a decision tree, each using at most 10 features per instance. For each of the 400 test reviews, I asked each explainer for its K=10 most important words. I then measured recall: the fraction of the words the classifier actually used that the explainer returned. The data is the paper's Books and DVDs review sets, 2,000 reviews each, split 1,600/400 with the authors' own parsing and shuffle. The original JHU link is down, so I used a Hugging Face mirror of the same files. LIME is my Week 6 implementation (`week-6/lime_text.py`) with N=15,000 samples, the paper's setting. Code is in `fig6.py`, and the full output is in `output.txt`.

## Results

| Dataset | Classifier | Random | Greedy | **LIME (mine)** | **LIME (paper)** |
|---|---|---|---|---|---|
| Books | Sparse LR | 21.3 | 87.4 | **93.9** | >90 |
| Books | Decision tree | 21.3 | 54.2 | **88.4** | >90 |
| DVDs | Sparse LR | 24.2 | 74.0 | **91.3** | >90 |
| DVDs | Decision tree | 22.2 | 57.3 | **87.2** | >90 |

Recall is in %. The paper's text only states that "LIME consistently provides >90% recall for both classifiers on both datasets". Its exact bar heights are only in the Figure 6/7 images, so I compare against that claim. *(TODO: read the random/greedy bar values off Figs 6–7 and add them as a "paper" row.)*

- **How close:** the sparse-LR results match the claim (91–94%). The decision-tree results fall 2–3 points short (87–88%). The ordering matches the paper: random ≪ greedy < LIME. Greedy also does much worse on trees than on LR, which is the effect the paper describes.
- **Why the numbers differ:**
  1. *Kernel.* The paper doesn't give its text kernel width. I used exp(−D²/σ²) with σ=0.25 on cosine distance. The authors' code uses ρ=25 on a ×100 distance and takes the square root of the weights, which is not the same weighting.
  2. *Sampling.* The sample count changes the result in an unexpected direction. With N=2,000, sparse-LR recall was 100% on both datasets. With N=15,000 it dropped to 91–94%. I haven't explained this yet.
  3. *Trees.* A tree is a step function, and some of the words on a decision path only matter together with others, so a linear surrogate can miss them. My trees also come from a newer sklearn, so they are not the authors' trees.
  4. *Not run:* the Parzen baseline, which needs a per-dataset tuned σ and cross-validated labels.
- Capping the logistic regression at 10 features makes it a weak classifier: 58% test accuracy on Books and 65% on DVDs. The paper doesn't report these, so I can't compare.

## Extension ideas

1. **Sensitivity to σ and N.** Sweep the kernel width and the sample count, and plot recall and seed stability against them. Why does recall drop as N grows? Week 6 also found that top-6 words change across seeds (mean Jaccard 0.58).
2. **Faithfulness on a real black box.** Gold features only exist for interpretable models. On the Week 6 RBF SVM, local fidelity R² was only 0.25–0.43 on long pages. One option is to plant known features in an opaque model, or to vary K against document length, and test whether LIME still finds the features.
3. **LIME on an LLM classifier.** Use an OpenRouter model as the sentiment black box and check whether LIME's top words agree with the model's own stated reasons. This fits the lab's AI-safety theme.

## Stuck on or unsure about

- Why does more sampling lower recall for sparse LR?
- Is the ">90%" claim enough of a target, or should I read the bars off the figure image?
