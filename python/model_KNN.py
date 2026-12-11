"""
Flood susceptibility - k-Nearest Neighbours (KNN)
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
import common

data = common.load_data()
cv = common.cv_splitter(n_splits=10, n_repeats=3)
# repeated 10-fold cross-validation, repeated 3 times

# ---- Step 1: default tuning (k = 5, 7, 9) ----
search = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [5, 7, 9]},
                      cv=cv, scoring="accuracy", n_jobs=-1)
# k = number of nearest points that vote on the class
search.fit(data["Xtr"], data["ytr"])
for k, acc in zip([5, 7, 9], search.cv_results_["mean_test_score"]):
    print(f"k = {k}   CV accuracy = {acc:.4f}")

# ---- Step 2: final model (k = 5) ----
knn_final = KNeighborsClassifier(n_neighbors=5).fit(data["Xtr"], data["ytr"])
common.evaluate(knn_final, data, "KNN")

# ---- Step 3: final model on all points -> flood probability map ----
knn_all = common.fit_on_all_points(KNeighborsClassifier(n_neighbors=5), data)
common.make_probability_map(knn_all, data, "KNN")
