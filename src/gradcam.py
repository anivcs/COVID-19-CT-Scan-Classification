from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from preprocessing import IMAGENET_MEAN, IMAGENET_STD
except ImportError:
    from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD


class GradCAM:
    """
    Metal (MPS), CUDA, and CPU compatible Grad-CAM implementation.

    Attaches a tensor gradient hook directly to the forward activation tensor
    instead of `register_full_backward_hook` so `inplace=True` ReLU layers
    elsewhere in the network never trigger view/inplace autograd errors.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Compute normalized [H, W] Grad-CAM heatmap in [0, 1] for a single [1, 3, H, W] input.

        Returns:
            cam_map: np.ndarray of shape (H, W) in [0.0, 1.0]
            probs: np.ndarray of shape (num_classes,) softmax probabilities
            resolved_target: integer class index used for Grad-CAM backpropagation
        """
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if input_tensor.size(0) != 1:
            raise ValueError("GradCAM.generate expects a single image batch of shape [1, C, H, W].")

        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None

        # Ensure input requires grad only if backbone weights were frozen
        x = input_tensor.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1)
            resolved_target = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
            score = logits[0, resolved_target]

            self.model.zero_grad(set_to_none=True)
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("GradCAM hooks failed to capture activations or gradients.")

        # Global-average-pool gradients over spatial dimensions -> channel importance weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # [1, 1, h, w]
        cam = F.relu(cam)

        target_hw = (input_tensor.shape[-2], input_tensor.shape[-1])
        cam_up = F.interpolate(cam, size=target_hw, mode="bilinear", align_corners=False)
        cam_np = cam_up.squeeze().detach().cpu().numpy().astype(np.float32)

        cam_min = float(cam_np.min())
        cam_max = float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        if was_training:
            self.model.train()

        return cam_np, probs.squeeze(0).detach().cpu().numpy(), resolved_target

    def close(self) -> None:
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def denormalize_ct_tensor(tensor_3chw: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized [3, H, W] tensor back into a [H, W] grayscale float image in [0, 1]."""
    img = tensor_3chw.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN, dtype=img.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=img.dtype).view(3, 1, 1)
    img = torch.clamp(img * std + mean, 0.0, 1.0)
    return img.mean(dim=0).numpy()
