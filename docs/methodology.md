# Methodology

**Split.** The dataset's own time-based split. No transaction IDs appear in both files.

**Features.** Amount, hour, customer age, city population, customer-to-merchant distance, category and gender.
Names, card numbers and addresses were not used.

**Models**
- Logistic regression: class-weighted, standardized numeric features, `liblinear`.
- Histogram gradient boosting: learning rate 0.08, 150 iterations, 31 leaf nodes, L2 of 1.0.
- Both use random seed 42. Neither was extensively tuned.

**Metrics.** Precision, recall and PR-AUC lead because fraud is rare. Predicting "no fraud" every time
would be 99.6% accurate on the test set.

**Cost.** False positives × cost per alert, plus missed fraud dollars × a multiplier.

**Statistical tests.** Mann-Whitney U for amounts and chi-square for category and hour. With samples this
large, small differences can be significant, so effect sizes matter more than p-values.

**Label note.** The notebook prints "Overall fraud rate: 0.5789%". That is the training rate. The rate
across both files is 0.5210%.
