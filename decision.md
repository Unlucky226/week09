# Project 9: the decision

**Deployment (from comparison.ipynb, written before any fit).** Lending Club's pre-qualification page shows each visitor an estimated interest rate from their application details. That means about 20,000 estimates a day, each needed in under 100 ms. The model is retrained monthly as pricing changes, reviewed by compliance before each release, and its estimates have to be explainable by customer service. **Primary metric:** RMSE in percentage points (pp), because one large surprise costs more than several small ones.

| On the same 25 paired folds | Ridge (baseline) | Forest | Boosting |
|---|---|---|---|
| CV RMSE (pp) | 3.984 | 3.917 | 3.787 |
| Test RMSE (pp), scored once | 4.063 | 3.945 | 3.799 |
| Test estimates off by more than 6 pp, per 2,000 | 246 | 225 | 211 |
| Stored | 102 numbers | 263,346 nodes | 9,482 nodes |
| Work per estimate | 101 multiply-adds | about 3,447 node visits | about 2,076 node visits |

## The decision

**WE CHOOSE** gradient boosting: learning rate 0.038, depth 4, minimum leaf 44, 76% row subsampling, 418 rounds picked by early stopping.

**BECAUSE**
- **Against the linear baseline:** boosting has lower RMSE on all 25 paired folds. The mean gap is 0.197 pp (sd 0.041, about 5% of Ridge's error), and with the correction for overlapping folds t = 9.0. On the test set it was 3.80 against 4.06. In the deployment's terms, estimates off by more than 6 points fall from 246 to 211 per 2,000 quotes. At 20,000 quotes a day that is roughly 350 fewer large surprises every day, the error this metric was chosen to reduce.
- **Against the forest:** boosting is lower on all 25 folds, by 0.130 pp (sd 0.030, corrected t = 8.1), and stores 28 times fewer nodes. The forest earned a clear but small lead over Ridge (0.067 pp, 23 of 25 folds), a third of boosting's.
- **The cost fits the deployment.** About 2,076 node visits per estimate is microseconds against a 100 ms budget.
- **It suits the monthly retrain.** All 20 of boosting's search candidates scored within one fold sd of the best, and early stopping sets the number of rounds itself, so a monthly retrain is unlikely to land on a bad configuration.
- **It relies on sensible inputs.** Its largest permutation importances (loan term, total debit limit, debt-to-income, total credit limit, income verification) are the same inputs that lead Ridge's coefficients. As a group, the correlated credit-account counts matter 2.4 times as much as any one of them, so compliance can review the inputs it depends on, with uncertainty, before each release.

**WE GIVE UP**
- **From Ridge:**
  - An exact, additive reason for every single estimate. Ridge's estimate for loan #1537 is 16.10 plus terms customer service could read out: +2.74 for cards carrying a balance, +2.74 for a 60-month term, +1.26 for verified income.
  - 102 numbers that compliance can read line by line.
  - Boosting can only say it started at the 12.42 mean and 418 small trees nudged it to 19.71. Per-quote reasons would need an extra explanation tool, which this project has not built or tested.
- **From the forest:** a built-in measure of disagreement, the spread of its 300 trees (9.95 to 24.91 for loan #1537), which could have been shown as a rate range. Also fully parallel training, which does not matter for a monthly retrain.
- **From the pruned tree:** a four-question explanation anyone can follow. But its 4.30 CV RMSE is worse than Ridge's.

**WE WOULD RECONSIDER IF**
1. **At a monthly retrain, boosting's lead over Ridge stops being clear.** Re-run the 5 x 5 paired comparison on the new month's training data (one cell in comparison.ipynb). If boosting's mean lead falls below the sd of the paired differences, or it is ahead on fewer than 20 of 25 folds, we switch to Ridge. The ensemble would then no longer earn its loss of readability.
2. **Compliance or customer service needs exact per-quote reasons.** If they require each quote's reasons as exact per-feature amounts that add up to the estimate, and will not accept explanations computed after the fact for boosting, we choose Ridge. That accepts about 0.2 pp more RMSE and about 35 more 6-point misses per 2,000 quotes, and both numbers should be put in front of them when they decide.

**What would make an ensemble not worth it:** the gap here comes from non-linear structure Ridge cannot represent: the residual curvature Project 5 found, and interactions between inputs (the pruned tree, for example, only asks about credit limits after it has asked about term). If pricing became a near-additive scorecard, for example if Lending Club published a linear pricing rule, that structure would disappear, the paired gap would shrink towards zero, and condition 1 would fire.

## The limitations of the paired comparison

**Reuse of tuning data.** The forest and boosting were tuned on the same training rows that the paired folds are cut from, so their paired scores are optimistic, while Ridge used its default and was not tuned at all. The comparison is therefore tilted towards the ensembles. A fair size for the tilt is the spread among each search's best few candidates: about 0.015 pp for boosting's top five and 0.03 pp for the forest's. Against boosting's 0.197 pp lead over Ridge that cannot matter. Against the forest's 0.067 pp lead it could matter, which is one more reason not to choose the forest. The test set, scored once, kept the same order: boosting 3.80, forest 3.94, Ridge 4.06.

**Overlapping repeated folds.** The 25 differences share most of their training rows, so they are not independent and their sd understates the real uncertainty. The Nadeau-Bengio correction allows for that and still gives t = 3.2 (Ridge vs forest), 9.0 (Ridge vs boosting) and 8.1 (forest vs boosting). All three verdicts survive. Ridge vs forest is the only one close enough to doubt.
