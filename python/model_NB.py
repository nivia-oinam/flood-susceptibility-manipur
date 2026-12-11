"""
Flood susceptibility - Naive Bayes (NB)
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GridSearchCV, cross_val_score
import common


class KernelNaiveBayes(ClassifierMixin, BaseEstimator):
    """Naive Bayes with kernel density estimates for each factor."""
    N_GRID = 512
    MIN_DENSITY = 1e-6

    def __init__(self, adjust=1.0):
        self.adjust = adjust
        # adjust = multiplies the kernel bandwidth (bigger = smoother density curves)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.log_prior_ = np.log([np.mean(y == c) for c in self.classes_])
        # prior = share of flood and non-flood points; logs are used to avoid tiny numbers
        lo, hi = X.min(axis=0), X.max(axis=0)
        self.grids_, self.log_dens_ = [], []
        for j in range(X.shape[1]):
            pad = 0.1 * (hi[j] - lo[j]) + 1e-6
            grid = np.linspace(lo[j] - pad, hi[j] + pad, self.N_GRID)
            # 512 evenly spaced values covering the range of the factor
            per_class = []
            for c in self.classes_:
                col = X[y == c, j]
                sd = col.std(ddof=1)
                iqr = np.subtract(*np.percentile(col, [75, 25]))
                spread = min(sd, iqr / 1.34) if iqr > 0 else sd
                bw = max(0.9 * spread * len(col) ** -0.2 * self.adjust, 1e-3)
                # bandwidth from Silverman's rule of thumb, multiplied by adjust
                kde = KernelDensity(bandwidth=bw).fit(col[:, None])
                dens = np.exp(kde.score_samples(grid[:, None]))
                # density curve of this factor for this class, calculated on the 512 values
                per_class.append(np.log(np.maximum(dens, self.MIN_DENSITY)))
                # a minimum density stops one factor from forcing a probability of exactly 0
            self.grids_.append(grid)
            self.log_dens_.append(per_class)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        log_post = np.tile(self.log_prior_, (X.shape[0], 1))
        for j, grid in enumerate(self.grids_):
            for i in range(len(self.classes_)):
                log_post[:, i] += np.interp(X[:, j], grid, self.log_dens_[j][i])
                # reads the density of each value from the curve and adds it (naive Bayes:
                # factors are treated as independent, so their log densities are summed)
        log_post -= log_post.max(axis=1, keepdims=True)
        p = np.exp(log_post)
        return p / p.sum(axis=1, keepdims=True)
        # converts the scores into probabilities that add up to 1

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


data = common.load_data()
cv = common.cv_splitter(n_splits=20, n_repeats=8)
# repeated 20-fold cross-validation, repeated 8 times

# ---- Step 1: grid search ----
search = GridSearchCV(KernelNaiveBayes(), {"adjust": [0.5, 1.0]},
                      cv=cv, scoring="accuracy", n_jobs=-1)
# adjust = bandwidth adjustment; fL (Laplace correction) only affects categorical
# factors, and all factors here are numeric, so it is fixed at 0
search.fit(data["Xtr"], data["ytr"])
for a, acc in zip([0.5, 1.0], search.cv_results_["mean_test_score"]):
    print(f"adjust = {a}   CV accuracy = {acc:.4f}")

# ---- Step 2: final model (fL = 0, usekernel = TRUE, adjust = 1.0) ----
nb_final = KernelNaiveBayes(adjust=1.0).fit(data["Xtr"], data["ytr"])
common.evaluate(nb_final, data, "NB")

# ---- Step 3: final model on all points -> flood probability map ----
nb_all = common.fit_on_all_points(KernelNaiveBayes(adjust=1.0), data)
common.make_probability_map(nb_all, data, "NB")
