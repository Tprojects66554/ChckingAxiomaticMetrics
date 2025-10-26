#B"H

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import quantus

from my_non_sensitvity import MyNonSensitivity


model = models.resnet18(weights=None)
model.eval()
model = model.to(torch.device("cpu"))
# Adjust this path.
path_to_files = "../Quantus/Quantus/tutorials/assets/imagenet_samples"

def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps"):
        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


device = torch.device(choose_device())

# Load test data and make loaders.
x_batch = torch.load(f'{path_to_files}/x_batch.pt')
y_batch = torch.load(f'{path_to_files}/y_batch.pt')
s_batch = torch.load(f'{path_to_files}/s_batch.pt')
x_batch, s_batch, y_batch = x_batch.to(device), s_batch.to(device), y_batch.to(device)
print(f"{len(x_batch)} matches found.")



# Generate Integrated Gradients attributions of the first batch of the test set.
a_batch = quantus.explain(model, x_batch, y_batch, method="IntegratedGradients")

# Save x_batch and y_batch as numpy arrays that will be used to call metric instances.
x_batch, s_batch, y_batch = x_batch.cpu().numpy(), s_batch.cpu().numpy(), y_batch.cpu().numpy()

# Make sure s_batch is of correct shape.
s_batch = s_batch.reshape(len(x_batch), 1, 224, 224)

# Quick assert.
assert [isinstance(obj, np.ndarray) for obj in [x_batch, y_batch, s_batch, a_batch]]


metric = MyNonSensitivity(
    eps=5e-4,
    features_in_step=6272,
    perturb_baseline="black",
    abs=True,
    normalise=True,
    return_aggregate=False
)

scores = metric(
    model=model,
   x_batch=x_batch,
   y_batch=y_batch,
    a_batch=a_batch 
)

print("Non-Sensitivity scores per sample:", scores)
print("Mean score:", np.mean(scores))
metric(model, x_batch, y_batch, a_batch)