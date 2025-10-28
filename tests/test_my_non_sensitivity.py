#B"H
import numpy as np
import pytest
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


from my_non_sensitvity import MyNonSensitivity



import numpy as np
import pytest
from my_non_sensitvity import MyNonSensitivity
import torch
import torch.nn as nn


class SensitiveModel(nn.Module):
    """
    Model where prediction is the sum of all pixels.
    So: changing any pixel changes prediction strongly.
    Output shape: (B, 1) so we can still index with y_batch=0.
    """
    def shape_input(self, x, shape, channel_first=True, batched=True):
        return x

    def predict(self, x):
        # x shape: (B, C, H, W)
        summed = x.sum(axis=(1, 2, 3), keepdims=False)  # (B,)
        return summed[:, None]  # (B,1)


class InsensitiveModel(nn.Module):
    """
    Model that always returns constant prediction 100.0 for every sample.
    So: changing pixels does not change prediction at all.
    """
    def shape_input(self, x, shape, channel_first=True, batched=True):
        return x

    def predict(self, x):
        B = x.shape[0]
        return np.ones((B, 1), dtype=float) * 100.0


def make_metric(features_in_step=2, eps=1e-5):
    return MyNonSensitivity(
        eps=eps,
        features_in_step=features_in_step,
        disable_warnings=True,
        perturb_baseline="uniform",
    )


def test_all_good_zero_violations():
    """
    Build a case where:
    - Pixels marked high attribution really DO matter.
    - Pixels marked low attribution really DON'T matter.
    Expect: 0 violations.
    """
    metric = make_metric(features_in_step=2, eps=1e-5)

    # Tiny batch: 1 image, 1 channel, 2x2.
    B, C, H, W = 1, 1, 2, 2
    x_batch = np.array([[[[1.0, 2.0],
                          [3.0, 4.0]]]], dtype=float)

    # y_batch indexes column 0 in predict output
    y_batch = np.array([0], dtype=int)

    # Attributions:
    # high values (>= eps) -> model should be sensitive
    # low values (<  eps) -> model should be insensitive
    # We'll match this with choice of model.
    a_batch = np.array([[[[10.0, 10.0],
                          [0.0,  0.0 ]]]], dtype=float)

    # Model that is *only sensitive to high pixels*?
    # We can't easily do per-pixel custom sensitivity without editing metric loop,
    # BUT: we can fake "insensitive pixels" by setting them to 0.0 already.
    # Then perturbing them with "black" baseline does almost nothing.

    class SemiSensitiveModel(nn.Module):
        # Output = sum of ONLY the top row pixels (positions [0,0] and [0,1])
        def shape_input(self, x, shape, channel_first=True, batched=True):
            return x

        def forward(self, x):
                top_sum = x[:, :, 0, :].sum(axis=(1, 2))
                print("top_sum:", top_sum)
                print("of x:", x)
                print("top_sum[:, None]:", top_sum[:, None])
                return top_sum[:, None]  # shape (B,1)

        def predict(self, x):
            """Return NumPy predictions just like Quantus expects."""
            with torch.no_grad():
                out = self.forward(x)
                # Make sure shape is (B, N_classes) or (B, 1)
                if isinstance(out, torch.Tensor):
                    out = out.detach().cpu().numpy()
            return out
    model = SemiSensitiveModel()
    model.eval()
    scores = metric(model, x_batch, y_batch, a_batch,softmax=False)
    # scores shape is (B,) or (B,?) depending on your last return.
    # In your code it's (batch,) after .sum(-1)
    print("Scores:", scores)
    print("type:", type(scores))
    print("dtype:", getattr(scores, "dtype", None))
    print("values == 0:", scores == 0)
    # We expect 0 violations: explanation is consistent with model behavior.
    assert np.all(scores == 0), f"Expected 0 violations, got {scores}"


def test_low_attr_high_prediction_change():
    """
    Case:
    - All attributions are tiny (< eps) -> explanation says 'nothing matters'.
    - Model is sensitive to EVERYTHING -> prediction changes a lot.
    Expect: high violation count ~ number of pixels.
    """
    metric = make_metric(features_in_step=2, eps=1e-5)

    B, C, H, W = 1, 1, 2, 2
    x_batch = np.array([[[[5.0, 5.0],
                          [5.0, 5.0]]]], dtype=float)
    y_batch = np.array([0], dtype=int)

    # a_batch all tiny -> marks all pixels as "non-features"
    a_batch = np.zeros((B, C, H, W), dtype=float) + 1e-6

    # highly sensitive model: any perturbation changes prediction
    model = SensitiveModel()

    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)

    # In worst case, every pixel violates non-sensitivity.
    # Your return is (preds_differences ^ non_features).sum(-1),
    # so for one image we expect one number equal to #pixels if EVERY pixel is inconsistent.
    num_pixels = C * H * W
    assert scores.shape == (B,), f"Expected per-sample scores (B,), got {scores.shape}"
    assert scores[0] > 0, "Should detect violations > 0"
    assert scores[0] <= num_pixels, "Can't violate more pixels than exist"
    # If your metric is strict and everything misbehaves, this may be == num_pixels:
    # assert scores[0] == num_pixels


def test_high_attr_low_prediction_change():
    """
    Case:
    - All attributions are high (> eps) -> explanation says 'everything matters'.
    - Model is insensitive to perturbations -> prediction barely changes.
    Expect: high violation count ~ number of pixels.
    """
    metric = MyNonSensitivity(
        eps=1e-5,
        features_in_step=2,
        perturb_baseline="uniform",  # ensure perturbations differ
        perturb_func_kwargs={"uniform_low": -1.0, "uniform_high": 1.0},
        disable_warnings=True
    )

    # Small image batch
    B, C, H, W = 1, 1, 4, 4
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0])

    # High attributions everywhere — model says “everything is important”
    a_batch = np.ones((B, C, H, W))

    # Insensitive model — always predicts the same output
    class InsensitiveDummyModel:
        def shape_input(self, x, shape, channel_first=True, batched=True):
            return x
        def predict(self, x):
            # always returns the same constant
            return np.ones((x.shape[0], 1)) * 0.5

    model = InsensitiveDummyModel()

    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    num_pixels = C * H * W

    # --- Expectations ---
    # The model never changes, so every pixel labeled as "important" violates the axiom.
    assert scores.shape == (B,), f"Expected per-sample scores (B,), got {scores.shape}"
    assert scores[0] > 0, "Expected non-sensitivity violations due to high attributions with no effect"
    assert scores[0] >= num_pixels / 2, f"Expected high violation count, got {scores[0]}"

def test_half_good_half_bad():
    """
    Mix behavior:
    - First half pixels: explanation & behavior agree.
    - Second half pixels: explanation & behavior disagree.
    Expect: violations == number of 'bad' pixels.
    """
    metric = make_metric(features_in_step=1, eps=1e-5)

    B, C, H, W = 1, 1, 2, 2
    # We'll label:
    # [0,0] and [0,1] as 'important'
    # [1,0] and [1,1] as 'not important'
    a_batch = np.array([[[[10.0, 10.0],
                          [0.0,  0.0 ]]]], dtype=float)

    x_batch = np.array([[[[1.0, 2.0],
                          [3.0, 4.0]]]], dtype=float)
    y_batch = np.array([0], dtype=int)

    class TrickModel:
        """
        Predict uses ONLY bottom row -> means actually [1,0],[1,1] are important,
        which CONTRADICTS the attribution (which said top row is important).
        """
        def shape_input(self, x, shape, channel_first=True, batched=True):
            return x
        def predict(self, x):
            bottom_sum = x[:, :, 1, :].sum(axis=(1, 2))
            return bottom_sum[:, None]

    model = TrickModel()

    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    # We expect >0, because attribution lies about importance.
    assert scores[0] == 4, "Expected some violations since attribution and behavior disagree"


def test_batch_two_samples_independent():
    """
    Make sure batch of size 2 returns 2 scores,
    and they are allowed to differ.
    """
    metric = make_metric(features_in_step=2, eps=1e-5)

    B, C, H, W = 2, 1, 2, 2
    x_batch = np.array([
        [[[5.0, 5.0],
          [5.0, 5.0]]],
        [[[9.0, 9.0],
          [9.0, 9.0]]],
    ], dtype=float)

    y_batch = np.array([0, 0], dtype=int)

    # First sample: says everything important
    # Second sample: says nothing important
    a_batch = np.array([
        [[[1.0, 1.0],
          [1.0, 1.0]]],
        [[[0.0, 0.0],
          [0.0, 0.0]]],
    ], dtype=float)

    model = SensitiveModel()

    scores = metric.evaluate_batch(model, x_batch, y_batch, a_batch)

    assert scores.shape == (2,), f"Expected one score per sample. Got {scores.shape}"
    # They don't have to be equal, but they must be finite and >=0
    assert np.all(np.isfinite(scores)), "Scores must be finite"
    assert np.all(scores >= 0), "Scores must be non-negative"
    assert scores[0] == 0, "First sample should have 0 violations"
    assert scores[1] == 4, "Second sample should have max violations"


# ---- Dummy model for testing ----
class DummyModel:
    def shape_input(self, x, shape, channel_first=True, batched=True):
        return x

    def predict(self, x):
        # Return random "probabilities"
        return np.random.rand(x.shape[0], 10)


# ---- Test cases ----

def test_run_no_errors():
    metric = MyNonSensitivity(
        eps=1e-5,
        features_in_step=10,
        disable_warnings=True
    )

    # Create fake data
    B, C, H, W = 2, 1, 8, 8
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0, 1])
    a_batch = np.random.rand(B, C, H, W)

    model = DummyModel()

    # Should not crash
    result = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    assert result is not None
test_all_good_zero_violations()