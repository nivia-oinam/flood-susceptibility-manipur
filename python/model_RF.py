"""
Flood susceptibility - Random Forest (RF)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import common

data = common.load_data()
cv = common.cv_splitter(n_splits=5, n_repeats=1)
# 5-fold cross-validation: data split into 5 parts, each part used once for validation
n_features = len(data["features"])

# ---- Step 1: mtry tuning - grid search with 5-fold cross-validation ----
search = GridSearchCV(
    RandomForestClassifier(n_estimators=500, min_samples_leaf=14,
                           random_state=common.SEED, n_jobs=-1),
    {"max_features": list(range(1, n_features + 1))},
    cv=cv, scoring="accuracy", n_jobs=-1)
# n_estimators (ntree) = number of trees; min_samples_leaf (nodesize) = minimum points in a final node
# max_features (mtry) = number of factors tried at each split; every value from 1 to all is tested
search.fit(data["Xtr"], data["ytr"])
print(f"\nGrid search: best mtry = {search.best_params_['max_features']}"
      f"   (CV accuracy = {search.best_score_:.4f})")

# ---- Step 2: final model (nodesize = 14, mtry = 12, ntree = 500) ----
rf_final = RandomForestClassifier(n_estimators=500, max_features=12, min_samples_leaf=14,
                                  random_state=common.SEED, n_jobs=-1)
rf_final.fit(data["Xtr"], data["ytr"])
common.evaluate(rf_final, data, "RF")

# ---- Step 3: final model on all points -> flood probability map ----
rf_all = common.fit_on_all_points(rf_final, data)
common.make_probability_map(rf_all, data, "RF")
