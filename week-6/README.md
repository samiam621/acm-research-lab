# Week 6: LIME from scratch

Implementation of LIME for text (Ribeiro, Singh & Guestrin 2016, arXiv:1602.04938) and SP-LIME.

| File | What it is |
| --- | --- |
| `lime_text.py` | The implementation: sampling, kernel, K-LASSO (`explain`), SP-LIME (`submodular_pick`) |
| `test_lime.py` | Checks on a planted black box and the paper's Fig. 5 toy example. No dataset needed |
| `run_experiment.py` | Trains an RBF SVM on the Christianity vs Atheism pages, explains test pages, checks stability, runs SP-LIME |
| `get_data.sh` | Downloads the authors' dataset into `data/` (not committed) |
| `output.txt` | Output of `run_experiment.py` |
| `writeup.md` | The one-page writeup |

## Run it

```
pip install -r requirements.txt
python test_lime.py          # about a second
./get_data.sh
python run_experiment.py     # about 10 minutes (long web pages are slow to explain)
```

No API key is needed for this week.
