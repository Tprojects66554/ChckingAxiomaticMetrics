#B"H

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import quantus

from my_non_sensitvity import MyNonSensitivity


# model = models.resnet18(weights=None)
# model.eval()
# model = model.to(torch.device("cpu"))
# # Adjust this path.
# path_to_files = "../Quantus/Quantus/tutorials/assets/imagenet_samples"

# def choose_device() -> str:
#     if torch.cuda.is_available():
#         return "cuda:0"
#     if hasattr(torch.backends, "mps"):
#         if torch.backends.mps.is_available():
#             return "mps"
#     return "cpu"


# device = torch.device(choose_device())

# # Load test data and make loaders.
# x_batch = torch.load(f'{path_to_files}/x_batch.pt')
# y_batch = torch.load(f'{path_to_files}/y_batch.pt')
# s_batch = torch.load(f'{path_to_files}/s_batch.pt')
# x_batch, s_batch, y_batch = x_batch.to(device), s_batch.to(device), y_batch.to(device)
# print(f"{len(x_batch)} matches found.")



# # Generate Integrated Gradients attributions of the first batch of the test set.
# a_batch = quantus.explain(model, x_batch, y_batch, method="IntegratedGradients")

# # Save x_batch and y_batch as numpy arrays that will be used to call metric instances.
# x_batch, s_batch, y_batch = x_batch.cpu().numpy(), s_batch.cpu().numpy(), y_batch.cpu().numpy()

# # Make sure s_batch is of correct shape.
# s_batch = s_batch.reshape(len(x_batch), 1, 224, 224)

# # Quick assert.
# assert [isinstance(obj, np.ndarray) for obj in [x_batch, y_batch, s_batch, a_batch]]


# metric = MyNonSensitivity(
#     eps=5e-4,
#     features_in_step=6272,
#     perturb_baseline="black",
#     abs=True,
#     normalise=True,
#     return_aggregate=False
# )

# scores = metric(
#     model=model,
#    x_batch=x_batch,
#    y_batch=y_batch,
#     a_batch=a_batch 
# )

# print("Non-Sensitivity scores per sample:", scores)
# print("Mean score:", np.mean(scores))
# metric(model, x_batch, y_batch, a_batch)
class DummyModel:
    def shape_input(self, x, shape, channel_first=True, batched=True):
        return x

    def predict(self, x):
        # Return random "probabilities"
        return np.random.rand(x.shape[0], 10)

def test_evaluate_batch_output_values():
    metric = MyNonSensitivity(
        eps=0.5,
        features_in_step=10,
        disable_warnings=True,
        abs=True,
        normalise=True,
        return_aggregate=False
    )

    # Create fake data
    B, C, H, W = 2, 1, 8, 8
    x_batch = np.random.rand(B, C, H, W)
    y_batch = np.array([0, 1])
    a_batch = np.random.rand(B, C, H, W)

    model = DummyModel()

    result = metric.evaluate_batch(model, x_batch, y_batch, a_batch)
    print(result)
    # Check that all values are between 0 and 1
    # assert np.all(result >= 0) and np.all(result <= 1), "All output values should be between 0 and 1"



def test_all_bad_all_violations():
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


class SensitiveModel:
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

def make_metric(features_in_step=2, eps=1e-5):
    return MyNonSensitivity(
        eps=eps,
        features_in_step=features_in_step,
        disable_warnings=True,
        perturb_baseline="uniform",
    )

# test_evaluate_batch_output_values()
test_all_bad_all_violations()

