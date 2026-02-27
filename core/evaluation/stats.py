import numpy as np


def cohen_d(x, y):
    # Calculate the means of the two samples
    mean_x = np.mean(x)
    mean_y = np.mean(y)

    # Calculate the variances of the two samples
    var_x = np.var(x, ddof=1)
    var_y = np.var(y, ddof=1)

    # Calculate the sample sizes
    n_x = len(x)
    n_y = len(y)

    # Calculate the pooled standard deviation
    pooled_std = np.sqrt(((n_x - 1) * var_x + (n_y - 1) * var_y) / (n_x + n_y - 2))

    # Calculate Cohen's d
    d = (mean_x - mean_y) / pooled_std

    return d


def cohen_d_2d(x, y):
    assert x.shape[1] == y.shape[1]

    F = x.shape[1]
    d = np.zeros(F)
    for j in range(F):
        d[j] = cohen_d(x[:, j], y[:, j])
    return d
