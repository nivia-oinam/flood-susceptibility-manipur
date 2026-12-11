"""
Flood susceptibility - Extreme Gradient Boosting (XGBoost)
"""
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV
import common

data = common.load_data()
cv = common.cv_splitter(n_splits=5, n_repeats=1)
# 5-fold cross-validation: data split into 5 parts, each part used once for validation


def xgb(**params):
    return XGBClassifier(random_state=common.SEED, eval_metric="logloss", n_jobs=-1, **params)
    # **params passes any settings given, e.g. xgb(max_depth=6)
    # eval_metric = "logloss" is the error measure used while the trees are built


# ---- Step 1: grid search with 5-fold cross-validation ----
grid = {
    "n_estimators":     [200, 210],
    # nrounds = number of boosting rounds (trees)
    "max_depth":        [6, 18, 22],
    # maximum depth of each tree
    "learning_rate":    [0.05, 0.3, 1],
    # eta = how much each new tree corrects the previous ones
    "gamma":            [0, 0.01, 0.1],
    # minimum loss reduction needed to make a further split
    "colsample_bytree": [0.75, 1],
    # share of factors used to build each tree
    "min_child_weight": [0, 1, 2],
    # minimum weight of points needed in a node
    "subsample":        [0.5, 1],
    # share of training points used to build each tree
}
search = GridSearchCV(xgb(), grid, cv=cv, scoring="accuracy", n_jobs=-1, verbose=1)
# tests every combination (432) with cross-validation; this step takes the longest
search.fit(data["Xtr"], data["ytr"])
print(f"Grid search: best settings = {search.best_params_}   (CV accuracy = {search.best_score_:.4f})")

common.OUT_DIR.mkdir(parents=True, exist_ok=True)
(pd.DataFrame(search.cv_results_)
   .sort_values("mean_test_score", ascending=False)
   .to_csv(common.OUT_DIR / "XGBoost_grid_search.csv", index=False))
# saves all tested combinations, best first

# ---- Step 2: final model ----
final_params = dict(colsample_bytree=1, learning_rate=0.3, gamma=0, max_depth=6,
                    min_child_weight=1, n_estimators=200, subsample=1)
# colsample_bytree = 1, eta = 0.3, gamma = 0, max depth = 6,
# min_child_weight = 1, nrounds = 200, subsample = 1
xgb_final = xgb(**final_params).fit(data["Xtr"], data["ytr"])
common.evaluate(xgb_final, data, "XGBoost")

# ---- Step 3: final model on all points -> flood probability map ----
xgb_all = common.fit_on_all_points(xgb(**final_params), data)
common.make_probability_map(xgb_all, data, "XGBoost")
