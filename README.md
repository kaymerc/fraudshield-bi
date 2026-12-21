# FraudShield BI: What False Positives Really Cost

**Kay Yeboah** · M.S. capstone project in Data Analytics, Colorado State University Global, 2026

A fraud model can look accurate and still be expensive to use. This project compares two fraud
detection models on simulated card transactions, then asks what each decision threshold costs in
missed fraud, false alarms and manual review.

![Dashboard overview](dashboard/executive_overview.png)

## Results at the 0.50 threshold

Models were trained on 1,296,675 transactions and tested on 555,719 later ones.

| Test-set metric | Logistic regression (baseline) | Gradient boosting |
|---|---:|---:|
| Precision | 2.31% | **91.14%** |
| Recall | 74.08% | **78.18%** |
| PR-AUC | 0.121 | **0.891** |
| False positives | 67,204 | **163** |
| Missed fraud cases | 556 | **468** |
| Missed fraud dollars | **$20,114** | $102,655 |

Gradient boosting raised far fewer false alarms and caught 88 more fraud cases. The cases it missed
were larger, so it let more fraud dollars through at this threshold. That is why the threshold has to
be chosen on cost, not on accuracy.

## What each threshold costs

Costs are assumptions: $5, $15 or $30 per false positive, and 1.0, 1.5 or 2.0 times the missed fraud amount.

| Scenario | Lowest cost in the capstone (thresholds 0.1 to 0.9) | Lowest cost with finer steps |
|---|---:|---:|
| Low | $56,397 at 0.10 | $35,361 at 0.02 |
| Moderate | $93,392 at 0.10 | $72,745 at 0.045 |
| High | $136,253 at 0.10 | $119,030 at 0.07 |

The capstone chose 0.10, which was the lowest threshold it tested. A later check with finer steps found
cheaper thresholds below it. Both columns were selected on the test set, so they are optimistic.

## Data

| Split | Transactions | Fraud | Fraud rate |
|---|---:|---:|---:|
| Training | 1,296,675 | 7,506 | 0.5789% |
| Test | 555,719 | 2,145 | 0.3860% |
| Total | 1,852,394 | 9,651 | 0.5210% |

The data is fully simulated, public and released under CC0. See [data/README.md](data/README.md).

## Limitations

- **Simulated data.** Performance on real transactions would probably differ.
- **No separate validation set.** Thresholds were chosen and scored on the same test data.
- **Shared cards.** 908 of the 924 test cards also appear in training. The split is by time, not by cardholder.
- **Uneven baseline.** The logistic model is class-weighted, so 0.50 does not mean the same thing for both models.
  At equal recall (78.18%), logistic regression produces 121,690 false positives against 163.
- **Segment analysis uses the baseline.** False-positive rates by category and hour come from logistic
  regression at 0.70, not from gradient boosting.
- **Sensitive features.** Gender and age were model inputs. Real use would need fairness testing and
  probably their removal.
- **Assumed costs.** Lost sales and customer attrition are not included.

Method details are in [docs/methodology.md](docs/methodology.md).

## Reproduce it

Tested with Python 3.13. Download the two data files into `data/`, then run:

```bash
pip install -r requirements.txt
python src/evaluate.py
```

The script retrains both models, writes tables to `outputs/verification/` and fails if a published
figure does not reproduce.

## What's here

| Folder | Contents |
|---|---|
| `notebooks/` | Capstone analysis with saved output |
| `src/` | Reproduction and checking script |
| `outputs/tables/`, `outputs/charts/` | Capstone results |
| `outputs/verification/` | Recomputed results |
| `dashboard/` | Power BI dashboard screenshots |

## About this version

This is a portfolio edition of my capstone. The original academic submission is kept separately and
unchanged. In this edition, the notebook's author line uses my professional name. The reproduction
script, finer threshold check and documentation were added afterwards with help from an AI coding assistant.

This project contains no employer data, customer records or internal fraud rules.
