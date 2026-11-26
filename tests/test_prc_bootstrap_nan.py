import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stamp.statistics.prc import _plot_bootstrapped_pr_curve


def test_bootstrapped_pr_curve_ignores_single_class_resamples() -> None:
    # With 1 positive in 10 samples, ~35% of bootstrap draws have only class 0
    # and are skipped, leaving NaN rows in interp_prcs.
    y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])

    fig, ax = plt.subplots()
    try:
        auprc, lower, upper = _plot_bootstrapped_pr_curve(
            ax=ax,
            y_true=y_true,
            y_score=y_score,
            n_bootstrap_samples=200,
        )
        assert np.isfinite(auprc)
        assert np.isfinite(lower)
        assert np.isfinite(upper)
        assert len(ax.collections) == 1
        paths = ax.collections[0].get_paths()
        assert len(paths) > 0
        assert np.all(np.isfinite(paths[0].vertices))
    finally:
        plt.close(fig)
