# Week 8 extension plan: how much do LIME's results depend on its two free settings?

LIME has two settings the paper never pins down for text: the kernel width **σ**, which sets how "local" the explanation is, and the number of perturbation samples **N**. Our replication turned up three warning signs:

- Sparse-LR recall *dropped* from 100% to 91–94% when N went from 2,000 to 15,000 (`week-7/output.txt`).
- On trees, recall was 87–88%, just under the paper's >90%.
- On a real black box (an RBF SVM, week 6), the top-6 words changed across random seeds (mean Jaccard 0.58), and local fidelity R² was only 0.25–0.43.

We used σ = 0.25 throughout without tuning it. This extension measures how much the conclusions move when σ and N change.

## Hypothesis

1. **σ matters more than N for faithfulness.** A narrow kernel (small σ) weights only copies close to the original, where the black box is nearly linear, so the surrogate should recover the true features better. We expect tree recall to cross 90% at some σ < 0.25. A very narrow kernel leaves too few samples with real weight, so we expect recall to rise and then fall as σ shrinks.
2. **N mainly drives stability.** More samples should make the top-K words agree more across seeds, because the lasso path is fitted on less noisy data. We expect Jaccard to rise steadily with N and to level off well before 15,000.
3. **The recall drop at large N comes from the kernel, not from chance.** At σ = 0.25, a large N adds many distant, low-weight samples that together still pull the fit toward the logistic curve's saturated region. We expect the drop to disappear at smaller σ.

## Method

We reuse `week-6/lime_text.py` and `week-7/fig6.py` and add no new explainer.

- Add `--sigma` and `--seeds` arguments to `fig6.py`, and pass σ through to `kernel_weights`.
- Sweep a grid: σ ∈ {0.05, 0.1, 0.25, 0.5, 1.0} × N ∈ {500, 2,000, 5,000, 15,000}, with 5 seeds per cell.
- Use a fixed random subset of 100 test reviews per dataset (`week-8/sweep.py`). The first run took 2–4 s per cell at N = 2,000 with 1 seed, so the full grid (5 seeds) should take well under an hour per dataset and model on one laptop. The team can split it by dataset and model.
- Record three numbers per cell:
  - **recall** of the true features (gold features exist only for the interpretable models)
  - **stability**: the mean pairwise Jaccard of the top-K words across the 5 seeds
  - **local fidelity**: the weighted R² of the surrogate
- Repeat the stability and fidelity sweep on the week-6 RBF SVM (Christianity vs Atheism pages). This shows whether the trends hold on a model with no gold features. Use 20 pages, since long pages are slow.

## Data and models

| Data | Models | What it gives us |
|---|---|---|
| Books and DVDs reviews (Blitzer et al. 2007), 1,600 train / 400 test, the paper's split (`week-7/get_data.sh`) | L1 logistic regression (≤10 features per instance), decision tree | Recall against known true features, as in the paper's Figs 6–7 |
| Christianity vs Atheism web pages, the authors' dataset (`week-6/get_data.sh`) | RBF SVM on unigrams | Stability and fidelity on a real black box |

No API keys are needed. Everything runs on CPU with numpy and scikit-learn.

## Success criteria

The extension counts as working if the sweep runs to completion and the results answer each hypothesis one way or the other. Specifically:

- **H1 supported** if at least one σ gives ≥ 90% tree recall on both datasets, and recall varies more across σ (at fixed N = 5,000) than across N (at fixed σ = 0.25). **Refuted** if no σ beats 0.25 by more than 2 points.
- **H2 supported** if mean Jaccard rises with N for every model, and the gain from 5,000 to 15,000 is under half the gain from 500 to 5,000.
- **H3 supported** if the drop in sparse-LR recall from N = 2,000 to 15,000 is under 2 points at the best σ from H1.
- In every case, the deliverable is a plot per metric (σ on the x-axis, one line per N, error bars across seeds) plus a recommended default (σ, N) for text, with its recall, stability and fidelity.

A null result also counts as a finding. If σ barely matters, that's evidence that LIME's text results are robust to the setting the paper left out.

## First run (this week)

Run one slice of the grid: σ ∈ {0.1, 0.25, 0.5} at N = 2,000, decision tree on Books, 100 reviews, 1 seed. Save the output in `week-8/output.txt`. This checks the plumbing and gives a first look at H1.

```
python sweep.py --domain books --model tree --sigmas 0.1 0.25 0.5 --ns 2000 --seeds 1 --n-reviews 100
```

| σ | recall (%) | fidelity R² |
|---|---|---|
| 0.1 | 84.0 | 0.53 |
| 0.25 | 86.8 | 0.52 |
| 0.5 | 87.3 | 0.52 |

- **Plumbing check passed:** at σ = 0.25, recall is 86.8%, close to week 7's 87.2% on all 379 Books reviews with the same N.
- **Early hint against H1:** the narrower kernel did *worse*, not better, and recall barely moved between 0.25 and 0.5. This is one seed and 100 reviews, so it is not a result yet. The full grid, including σ = 1.0 and the other N values, will tell. If it holds, H1 is refuted and the more interesting question becomes why the tree misses ~13% of its features at every σ.
