#B"H
import numpy as np
import pytest
from my_non_sensitvity import MyNonSensitivity
from tests.test_my_non_sensitivity import DummyModel, SensitiveModel, make_metric


# -------------------------------------------------------------
# 1️⃣ Test invalid feature step assertion in custom_preprocess
# -------------------------------------------------------------
def test_invalid_features_in_step_triggers_assert():
    metric = MyNonSensitivity(features_in_step=99999, disable_warnings=True)
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    with pytest.raises(AssertionError):
        metric.custom_preprocess(x_batch)


# -------------------------------------------------------------
# 2️⃣ Test full call pipeline (__call__)
# -------------------------------------------------------------
def test_full_call_pipeline_runs():
    metric = MyNonSensitivity(disable_warnings=True, features_in_step=2)
    model = DummyModel()
    B, C, H, W = 2, 1, 4, 4
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0, 1])
    a_batch = np.random.rand(B, C, H, W)
    scores = metric(model=model, x_batch=x_batch, y_batch=y_batch, a_batch=a_batch)
    assert isinstance(scores, (np.ndarray, list))
    assert len(scores) == B


# -------------------------------------------------------------
# 3️⃣ Test all perturb_baseline branches
# -------------------------------------------------------------
@pytest.mark.parametrize("baseline", ["black", "white", "mean"])
def test_different_perturb_baselines(baseline):
    metric = MyNonSensitivity(
        eps=1e-5,
        features_in_step=1,
        perturb_baseline=baseline,
        disable_warnings=True
    )
    model = DummyModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.random.rand(B, C, H, W)
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert np.all(np.isfinite(scores))


# -------------------------------------------------------------
# 4️⃣ Test warning emission when disable_warnings=False
# -------------------------------------------------------------
def test_warning_message_emits_when_enabled(capsys):
    _ = MyNonSensitivity(disable_warnings=False)
    out, _ = capsys.readouterr()
    assert "Nguyen" in out or "parameterisation" in out


# -------------------------------------------------------------
# 5️⃣ Test metric with abs and normalisation flags toggled
# -------------------------------------------------------------
def test_metric_with_abs_and_normalisation():
    metric = MyNonSensitivity(abs=False, normalise=False, disable_warnings=True)
    model = DummyModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.random.rand(B, C, H, W)
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert np.all(scores >= 0)


# -------------------------------------------------------------
# 6️⃣ Edge case: no non-feature pixels (all important)
# -------------------------------------------------------------
def test_no_nonfeature_pixels():
    metric = make_metric(features_in_step=1)
    model = SensitiveModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.ones((B, C, H, W))  # all > eps
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert scores.shape == (B,)
    assert np.all(scores >= 0)


# -------------------------------------------------------------
# 7️⃣ Edge case: no feature pixels (all below eps)
# -------------------------------------------------------------
def test_no_feature_pixels():
    metric = make_metric(features_in_step=1)
    model = SensitiveModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.zeros((B, C, H, W))  # all < eps
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert scores.shape == (B,)
    assert np.all(scores >= 0)
import numpy as np
import pytest
from my_non_sensitvity import MyNonSensitivity
from tests.test_my_non_sensitivity import DummyModel, SensitiveModel, make_metric


# -------------------------------------------------------------
# 1️⃣ Test invalid feature step assertion in custom_preprocess
# -------------------------------------------------------------
def test_invalid_features_in_step_triggers_assert():
    metric = MyNonSensitivity(features_in_step=99999, disable_warnings=True)
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    with pytest.raises(AssertionError):
        metric.custom_preprocess(x_batch)


# -------------------------------------------------------------
# 2️⃣ Test full call pipeline (__call__)
# -------------------------------------------------------------
def test_full_call_pipeline_runs():
    metric = MyNonSensitivity(disable_warnings=True, features_in_step=2)
    model = DummyModel()
    B, C, H, W = 2, 1, 4, 4
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0, 1])
    a_batch = np.random.rand(B, C, H, W)
    scores = metric(model=model, x_batch=x_batch, y_batch=y_batch, a_batch=a_batch)
    assert isinstance(scores, (np.ndarray, list))
    assert len(scores) == B


# -------------------------------------------------------------
# 3️⃣ Test all perturb_baseline branches
# -------------------------------------------------------------
@pytest.mark.parametrize("baseline", ["black", "white", "mean"])
def test_different_perturb_baselines(baseline):
    metric = MyNonSensitivity(
        eps=1e-5,
        features_in_step=1,
        perturb_baseline=baseline,
        disable_warnings=True
    )
    model = DummyModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.random.rand(B, C, H, W)
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert np.all(np.isfinite(scores))


# -------------------------------------------------------------
# 4️⃣ Test warning emission when disable_warnings=False
# -------------------------------------------------------------
def test_warning_message_emits_when_enabled(capsys):
    _ = MyNonSensitivity(disable_warnings=False)
    out, _ = capsys.readouterr()
    assert "Nguyen" in out or "parameterisation" in out


# -------------------------------------------------------------
# 5️⃣ Test metric with abs and normalisation flags toggled
# -------------------------------------------------------------
def test_metric_with_abs_and_normalisation():
    metric = MyNonSensitivity(abs=False, normalise=False, disable_warnings=True)
    model = DummyModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.random.rand(B, C, H, W)
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert np.all(scores >= 0)


# -------------------------------------------------------------
# 6️⃣ Edge case: no non-feature pixels (all important)
# -------------------------------------------------------------
def test_no_nonfeature_pixels():
    metric = make_metric(features_in_step=1)
    model = SensitiveModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.ones((B, C, H, W))  # all > eps
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert scores.shape == (B,)
    assert np.all(scores >= 0)


# -------------------------------------------------------------
# 7️⃣ Edge case: no feature pixels (all below eps)
# -------------------------------------------------------------
def test_no_feature_pixels():
    metric = make_metric(features_in_step=1)
    model = SensitiveModel()
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])
    a_batch = np.zeros((B, C, H, W))  # all < eps
    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert scores.shape == (B,)
    assert np.all(scores >= 0)
