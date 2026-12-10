"""Exploratory diagnostics on inner validation subjects, never outer test."""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors


def mmd2(real, synthetic, reference):
    # Biased nonnegative MMD, reference bandwidth only from permitted training.
    distances = pdist(reference, metric='sqeuclidean')
    width = max(float(np.median(distances[distances > 0])), 1e-8)
    kernel = lambda a, b: np.exp(-cdist(a, b, 'sqeuclidean') / (2 * width))
    return float(kernel(real, real).mean() + kernel(synthetic, synthetic).mean() - 2 * kernel(real, synthetic).mean())


def diagnostics(train, real, synthetic, shuffled_synthetic, subjects):
    eeg = 153
    nn = NearestNeighbors(n_neighbors=1).fit(train[:, :eeg])
    real_distance = nn.kneighbors(real[:, :eeg])[0][:, 0]
    syn_distance = nn.kneighbors(synthetic[:, :eeg])[0][:, 0]
    # The same parent stays on one side: hold out one complete validation person.
    x = np.concatenate([real, synthetic]); y = np.r_[np.zeros(len(real)), np.ones(len(real))]
    groups = np.r_[subjects, subjects]; aucs = []
    for subject in sorted(set(subjects)):
        test = groups == subject
        estimator = LogisticRegression(C=1, max_iter=2000, random_state=42).fit(x[~test], y[~test])
        aucs.append(float(roc_auc_score(y[test], estimator.predict_proba(x[test])[:, 1])))
    regressor = Ridge(alpha=10).fit(train[:, :eeg], train[:, eeg:])
    mse = lambda a: float(np.mean((regressor.predict(a[:, :eeg]) - real[:, eeg:]) ** 2))
    return {'mmd2_eeg': mmd2(real[:, :eeg], synthetic[:, :eeg], train[:, :eeg]),
            'mmd2_joint': mmd2(real, synthetic, train),
            'mmd2_joint_shuffled_eye': mmd2(real, shuffled_synthetic, train),
            'c2st_auc_subject_held_out': float(np.mean(aucs)), 'c2st_auc_folds': aucs,
            'eye_regression_real_mse': mse(real), 'eye_regression_synthetic_mse': mse(synthetic),
            'eye_regression_shuffled_mse': mse(shuffled_synthetic),
            'nn_real_median': float(np.median(real_distance)), 'nn_synthetic_median': float(np.median(syn_distance)),
            'nn_synthetic_real_ratio': float(np.median(syn_distance) / max(np.median(real_distance), 1e-12)),
            'nn_near_copy_fraction': float((syn_distance < 1e-6).mean())}


def training_anchor_memorization(train, synthetic):
    nn = NearestNeighbors(n_neighbors=2).fit(train[:, :153])
    reference = nn.kneighbors(train[:, :153])[0][:, 1]
    generated = nn.kneighbors(synthetic[:, :153], n_neighbors=1)[0][:, 0]
    return {'training_anchor_nn_median': float(np.median(generated)),
            'training_leave_one_out_nn_median': float(np.median(reference)),
            'training_anchor_near_copy_fraction': float((generated < 1e-6).mean())}
