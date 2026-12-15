# Project 9: random forest vs gradient boosting, with a linear baseline

Data: OpenIntro's loans_full_schema, 10,000 Lending Club loans issued January to March 2018, from the openintro R package (GPL-3 licence), mirrored by Rdatasets. pipeline.py downloads it automatically, so an internet connection is needed. Target: interest_rate in percentage points. Preprocessing is Project 4's pipeline, reused unchanged.

Seeds: random_state 42 for the train/test split, the 5-fold KFold shared by every baseline and both searches, the 5 x 5 RepeatedKFold for the paired comparison, both RandomizedSearchCV runs (20 candidates each), the decision tree, the random forest, gradient boosting (which also fixes its early-stopping validation split and row subsampling), the held-out split and permutations for importance, and the from-scratch forest (seed 43 only for the second sklearn forest used to show seed-to-seed variation).

To run: install numpy, pandas, scipy, matplotlib and scikit-learn 1.4 or newer, keep pipeline.py and common.py in this folder, run comparison.ipynb first (about 11 minutes on a 2-core machine; it writes tuned.json), then scratch.ipynb (about 1 minute; it reads tuned.json).

Files: comparison.ipynb has the audit, deployment, baselines, forest size, both searches, the paired comparison, one test evaluation, importance and cost; scratch.ipynb has gradient boosting and a random forest built from single trees, with the boosting match asserted and an out-of-bag estimate; decision.md has the decision and the comparison's limitations; common.py has the shared data, split, folds and search spaces.
