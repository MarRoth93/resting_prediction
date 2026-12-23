"""
Unit tests: matrix shape contracts through the pipeline.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.alignment.rest_preprocessing import compute_rest_connectivity
from src.alignment.utils import (
    compute_svd_basis,
    procrustes_align,
    procrustes_align_with_fallback,
)
from src.evaluation.metrics import (
    noise_ceiling_split_half,
    pattern_correlation,
    split_half_reliability,
    voxelwise_correlation,
)
from src.models.encoding import SharedSpaceEncoder
from src.pipelines.predict_subject import _compute_noise_ceiling_and_reliability_metrics


class TestSVDBasis:
    def test_parcellation_shape(self):
        """P has shape (V, k_actual) with k_actual <= min(R, n_components)."""
        V, R, k = 1000, 25, 50
        C = np.random.randn(R, V).astype(np.float32)
        P = compute_svd_basis(C, n_components=k, min_k=5)
        assert P.shape[0] == V
        assert P.shape[1] <= min(k, R - 1)  # rank-limited
        assert P.shape[1] == 24  # R=25 → max rank 24

    def test_voxel_correlation_shape(self):
        """P from V×V has k_actual = n_components (no rank limit for large V)."""
        V, k = 200, 20
        C = np.random.randn(V, V).astype(np.float32)
        C = (C + C.T) / 2  # symmetric
        P = compute_svd_basis(C, n_components=k, min_k=5)
        assert P.shape == (V, k)

    def test_min_k_raises(self):
        """Fail-fast when k_actual < min_k."""
        V, R = 1000, 5
        C = np.random.randn(R, V).astype(np.float32)
        with pytest.raises(ValueError, match="min_k"):
            compute_svd_basis(C, n_components=50, min_k=10)

    def test_basis_orthogonal_columns(self):
        """Columns of P should be approximately orthonormal."""
        V, R = 1000, 30
        C = np.random.randn(R, V).astype(np.float32)
        P = compute_svd_basis(C, n_components=20, min_k=5)
        # P.T @ P should be close to identity
        PtP = P.T @ P
        np.testing.assert_allclose(PtP, np.eye(P.shape[1]), atol=1e-4)


    def test_logged_explained_variance_counts_dropped_components(self, caplog):
        """With equal singular values, 10 of 40 kept components explain 1/40 each."""
        C = np.linalg.qr(np.random.RandomState(0).randn(200, 40))[0].T
        with caplog.at_level("INFO", logger="src.alignment.utils"):
            compute_svd_basis(C, n_components=10, min_k=5)
        assert "explained variance ratio top-3: [0.025 0.025 0.025]" in caplog.text


class TestProcrustes:
    def test_rotation_orthogonal(self):
        """R @ R.T ≈ I."""
        k = 20
        source = np.random.randn(100, k).astype(np.float32)
        target = np.random.randn(100, k).astype(np.float32)
        R = procrustes_align(source, target)
        assert R.shape == (k, k)
        np.testing.assert_allclose(R @ R.T, np.eye(k), atol=1e-4)

    def test_nan_raises(self):
        """NaN input should raise."""
        source = np.array([[1, 2], [np.nan, 4]], dtype=np.float32)
        target = np.random.randn(2, 2).astype(np.float32)
        with pytest.raises(ValueError, match="NaN"):
            procrustes_align(source, target)

    def test_constant_column_raises(self):
        """Near-constant column should raise."""
        source = np.ones((100, 2), dtype=np.float32)
        target = np.random.randn(100, 2).astype(np.float32)
        with pytest.raises(ValueError, match="constant"):
            procrustes_align(source, target)


class TestProcrustesFewRows:
    """k = 20 components; the fallback pair stands in for the REST fingerprint."""

    k = 20

    def _data(self, n_rows, noise=0.0, seed=0):
        rng = np.random.RandomState(seed)
        R_true = np.linalg.qr(rng.randn(self.k, self.k))[0]
        source = rng.randn(n_rows, self.k)
        target = source @ R_true + noise * rng.randn(n_rows, self.k)
        fb_source = rng.randn(60, self.k)
        fb_target = fb_source @ R_true + noise * rng.randn(60, self.k)
        return source, target, fb_source, fb_target, R_true

    def test_enough_rows_matches_plain_procrustes(self):
        source, target, fb_source, fb_target, _ = self._data(self.k + 1, noise=0.5)
        np.testing.assert_array_equal(
            procrustes_align_with_fallback(source, target, fb_source, fb_target),
            procrustes_align(source, target),
        )

    @pytest.mark.parametrize("n_rows", [1, 2, 10, 20])
    def test_too_few_rows_recovers_rotation(self, n_rows):
        source, target, fb_source, fb_target, R_true = self._data(n_rows)
        R = procrustes_align_with_fallback(source, target, fb_source, fb_target)
        np.testing.assert_allclose(R @ R.T, np.eye(self.k), atol=1e-5)
        np.testing.assert_allclose(R, R_true, atol=1e-5)

    def test_too_few_rows_is_stable_under_tiny_changes(self):
        source, target, fb_source, fb_target, _ = self._data(10, noise=0.3)
        jitter = 1e-6 * np.random.RandomState(1).randn(*source.shape)

        plain = np.linalg.norm(
            procrustes_align(source, target) - procrustes_align(source + jitter, target)
        )
        fixed = np.linalg.norm(
            procrustes_align_with_fallback(source, target, fb_source, fb_target)
            - procrustes_align_with_fallback(source + jitter, target, fb_source, fb_target)
        )
        assert plain > 1.0
        assert fixed < 1e-3


class TestConnectivity:
    def test_parcellation_output_shape(self, synthetic_subject):
        """Parcellation connectivity is (R, V)."""
        d = synthetic_subject
        C = compute_rest_connectivity(
            d["rest_runs"],
            mode="parcellation",
            atlas_masked=d["atlas_masked"],
            n_parcels=d["R"],
        )
        assert C.shape == (d["R"], d["V"])

    def test_voxel_correlation_output_shape(self, synthetic_subject):
        """Voxel connectivity is (V, V)."""
        d = synthetic_subject
        C = compute_rest_connectivity(d["rest_runs"], mode="voxel_correlation")
        assert C.shape == (d["V"], d["V"])


class TestEncoder:
    def test_fit_predict_shapes(self):
        """Encoder input/output shapes."""
        N, F, k = 100, 64, 20
        X = np.random.randn(N, F).astype(np.float32)
        Z = np.random.randn(N, k).astype(np.float32)

        enc = SharedSpaceEncoder(alpha=1.0)
        enc.fit(X, Z)

        assert enc.W.shape == (F, k)
        assert enc.b.shape == (k,)

        Z_pred = enc.predict(X)
        assert Z_pred.shape == (N, k)

    def test_predict_voxels_shape(self):
        """predict_voxels returns (N, V)."""
        N, F, k, V = 50, 64, 20, 500
        X = np.random.randn(N, F).astype(np.float32)
        Z = np.random.randn(N, k).astype(np.float32)
        P = np.random.randn(V, k).astype(np.float32)
        R = np.eye(k, dtype=np.float32)

        enc = SharedSpaceEncoder(alpha=1.0)
        enc.fit(X, Z)

        Y_pred = enc.predict_voxels(X, P, R)
        assert Y_pred.shape == (N, V)


class TestMetrics:
    def test_voxelwise_correlation_shape(self):
        """Returns (V,)."""
        N, V = 50, 100
        Y_true = np.random.randn(N, V).astype(np.float32)
        Y_pred = np.random.randn(N, V).astype(np.float32)
        corrs = voxelwise_correlation(Y_true, Y_pred)
        assert corrs.shape == (V,)
        assert np.all(np.isfinite(corrs))

    def test_voxelwise_perfect_correlation(self):
        """Identical inputs → r = 1."""
        N, V = 50, 10
        Y = np.random.randn(N, V).astype(np.float32)
        corrs = voxelwise_correlation(Y, Y)
        np.testing.assert_allclose(corrs, 1.0, atol=1e-5)

    def test_zero_variance_voxel(self):
        """Zero-variance voxels should return 0, not NaN."""
        N, V = 50, 10
        Y_true = np.random.randn(N, V).astype(np.float32)
        Y_pred = np.random.randn(N, V).astype(np.float32)
        Y_true[:, 0] = 5.0  # constant
        corrs = voxelwise_correlation(Y_true, Y_pred)
        assert corrs[0] == 0.0
        assert np.all(np.isfinite(corrs))

    def test_pattern_correlation_shape(self):
        """Returns (N,)."""
        N, V = 50, 100
        Y_true = np.random.randn(N, V).astype(np.float32)
        Y_pred = np.random.randn(N, V).astype(np.float32)
        corrs = pattern_correlation(Y_true, Y_pred)
        assert corrs.shape == (N,)

    def test_noise_ceiling_shape(self):
        """Returns (V,) with values in [0, 1]."""
        V = 100
        N_trials = 150
        N_stim = 50
        trial_fmri = np.random.randn(N_trials, V).astype(np.float32)
        trial_labels = np.repeat(np.arange(N_stim), 3)  # 3 reps each
        nc = noise_ceiling_split_half(trial_fmri, trial_labels)
        assert nc.shape == (V,)
        assert np.all(nc >= 0)
        assert np.all(nc <= 1)

    def test_noise_ceiling_matches_perfect_model(self):
        """The ceiling is the r a perfect model reaches, not the reliability."""
        rng = np.random.RandomState(0)
        n_stim, n_trials, V = 1000, 4, 300
        signal = rng.randn(n_stim, V)
        labels = np.repeat(np.arange(n_stim), n_trials)
        trials = (signal[labels] + 2.5 * rng.randn(n_stim * n_trials, V)).astype(np.float32)
        averaged = trials.reshape(n_stim, n_trials, V).mean(axis=1)

        perfect_r = np.median(voxelwise_correlation(averaged, signal))
        ceiling = np.median(noise_ceiling_split_half(trials, labels))
        reliability = np.median(split_half_reliability(trials, labels))

        assert ceiling == pytest.approx(perfect_r, abs=0.02)
        assert reliability == pytest.approx(perfect_r**2, abs=0.02)

    def test_reliability_thresholds_apply_to_reliability(self):
        """Ceiling is reported in r units; voxel subsets are cut on reliability."""
        rng = np.random.RandomState(1)
        n_stim, V = 200, 80
        signal = rng.randn(n_stim, V)
        labels = np.repeat(np.arange(n_stim), 4)
        noise = np.linspace(0.5, 6.0, V)
        trials = (signal[labels] + noise * rng.randn(n_stim * 4, V)).astype(np.float32)
        subject = SimpleNamespace(test_fmri_trials=trials, test_trial_labels=labels)

        out = _compute_noise_ceiling_and_reliability_metrics(
            subject, np.zeros(V, dtype=np.float32), [0.0, 0.3]
        )

        reliability = split_half_reliability(trials, labels)
        assert out["n_voxels_nc_ge_0_3"] == int((reliability >= 0.3).sum())
        assert 0 < out["n_voxels_nc_ge_0_3"] < V
        assert out["noise_ceiling_median"] == pytest.approx(np.median(np.sqrt(reliability)))
