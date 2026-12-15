"""
Shared by comparison.ipynb and scratch.ipynb: data, split, fold objects and the model builders.
Nothing is fitted at import time.
"""
import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, RepeatedKFold, train_test_split

import pipeline as P                    # Project 4 preprocessing, unchanged

SEED = 42
N_ITER = 20                             # search candidates, identical for both ensembles
SCORING = "neg_root_mean_squared_error"


def load():
    df = P.load_data()
    X, y = P.split_xy(df)               # target: interest_rate (percentage points); leaky columns already dropped
    return df, X, y


def split(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def search_folds():
    """The ONE fold object for both searches and every baseline."""
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def paired_folds():
    """The repeated folds for the paired comparison: 5 folds x 5 repeats."""
    return RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)


def forest(n_trees):
    return P.build_pipeline(RandomForestRegressor(n_estimators=n_trees, random_state=SEED, n_jobs=1))


def boosting():
    # rounds are NOT searched: up to 3,000, stopped when 10% of the training fold, held out inside fit,
    # has not improved for 20 rounds
    return P.build_pipeline(GradientBoostingRegressor(n_estimators=3000, n_iter_no_change=20,
                                                      validation_fraction=0.1, random_state=SEED))


FOREST_SPACE = {"model__max_features": loguniform(0.05, 1.0),
                "model__min_samples_leaf": randint(1, 41),
                "model__max_depth": [None, 8, 16, 32]}
BOOSTING_SPACE = {"model__learning_rate": loguniform(0.02, 0.3),
                  "model__max_depth": randint(2, 7),
                  "model__subsample": uniform(0.5, 0.5),
                  "model__min_samples_leaf": randint(1, 51)}
