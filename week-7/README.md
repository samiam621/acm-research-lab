# Week 7: reproducing LIME's faithfulness experiment (Figs 6–7)

| File | What it is |
| --- | --- |
| `fig6.py` | Trains a sparse LR and a decision tree on Books and DVDs, measures recall of their true features for random, greedy and LIME explanations |
| `get_data.sh` | Downloads the Books/DVD reviews into `data/` (not committed) |
| `output.txt` | Output of `fig6.py` at N=15,000 |
| `writeup.md` | One-page writeup with the comparison table and gap analysis |

LIME itself is imported from `../week-6/lime_text.py`.

## Run it

```
pip install -r ../week-6/requirements.txt
./get_data.sh
python fig6.py            # about 4 minutes; --n 2000 for a 40-second run
```
