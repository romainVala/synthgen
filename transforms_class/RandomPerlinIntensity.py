import logging
import random
from typing import List, Tuple, Union
import numpy as np

import torch
import torchio as tio
from transforms_class.LabelTransform import LabelTransform
from transforms_class.tio_base import IntensityTransform
from transforms_class.utils.perlin_utils import generate_perlin_map
from utils.logger import BLUE, RED, RESET, configure_logging
import SimpleITK as sitk
from utils.random import random_probability

logger = logging.getLogger(__name__)

class RandomPerlinIntensity(IntensityTransform):
    def __init__(
        self,
        label_image_name: str,
        labels_to_target: List[int],
        scale: float,
        alpha: Union[float, List[float]] = 0.8,
        octaves: int = 4,
        lacunarity: float = 2.0,
        threshold: Union[float, List[float]] = None,
        p_gradient: float = 0.0,
        verbose_dev: bool = False,
        seed: int = None,
        **kwargs,
    ):
        super().__init__(
            **kwargs,
        )
        
        configure_logging(dev_mode=verbose_dev, module_name=__name__)

        self.labels_to_target = labels_to_target
        self.scale = scale
        self.alpha = alpha
        self.octaves = octaves
        self.lacunarity = lacunarity
        self.threshold = threshold
        self.label_image_name = label_image_name
        self.p_gradient = p_gradient
        self.seed = seed
        
        self.args_names = [
            "labels_to_target",
            "label_image_name",
            "scale",
            "alpha",
            "octaves",
            "lacunarity",
            "threshold",
            "p_gradient"
        ]
        
        self.anatomy_args = [
            "labels_to_target",
        ]

    @staticmethod
    def create_gradient_mask_from_tensor(mask_tensor: torch.Tensor, spacing=(1.0, 1.0, 1.0)) -> torch.Tensor:
        """Normalised distance to the mask border (0 at the border, 1 deepest), lightly blurred.

        A mask without inside depth (isolated voxels, e.g. punctate calcifications) gives a
        constant map: the gradient is then 1 everywhere (no 0/0 -> NaN)."""
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        mask = mask_tensor.reshape(mask_tensor.shape[-3:]).detach().cpu().numpy().astype(bool)
        dist = distance_transform_edt(mask, sampling=spacing).astype(np.float32)
        dist = gaussian_filter(dist, sigma=0.5)
        rng = float(dist.max() - dist.min())
        if not np.isfinite(rng) or rng < 1e-6:
            return torch.ones(mask.shape, dtype=torch.float32)
        return torch.from_numpy((dist - dist.min()) / rng)

    def resolve_anatomy(self, name_map: dict[str, int]) -> None:
        """
        Resolve the anatomy labels to their corresponding integer IDs.

        Parameters
        ----------
        name_map : dict[str, int]
            A mapping from string labels to integer IDs.
        """
        for anatomy_arg in self.anatomy_args:
            if hasattr(self, anatomy_arg) and getattr(self, anatomy_arg) is not None:
                current_value = getattr(self, anatomy_arg)

                # Resolve the value
                setattr(self, anatomy_arg, LabelTransform.resolve_value(
                    getattr(self, anatomy_arg), name_map
                ))

    def resolve_random_value(self, value: Union[float, Tuple[float, float]]) -> float:
        if value is None:
            return None
        if isinstance(value, (tuple, list)):
            value = round(random.uniform(value[0], value[1]), 2)
            return value

        if isinstance(value, (float, int)):
            return value

    def transform_subject(self, subject: tio.Subject) -> tio.Subject:
        if self.labels_to_target is None or not any(label in torch.unique(subject[self.label_image_name].data) for label in self.labels_to_target):
            logger.info(f"Skipping RandomPerlinIntensity as none of the labels {self.labels_to_target} are present in the label image {self.label_image_name}.")
            return subject
        
        alpha = self.resolve_random_value(self.alpha)
        threshold = self.resolve_random_value(self.threshold)
        p_gradient = random_probability(self.p_gradient)
        logger.info(f"{BLUE}[RandomPerlinIntensity]{RESET} alpha = {BLUE}{alpha}{RESET}")
        logger.info(f"{BLUE}[RandomPerlinIntensity]{RESET} threshold = {BLUE}{threshold}{RESET}")
        logger.info(f"{BLUE}[RandomPerlinIntensity]{RESET} p_gradient = {BLUE}{p_gradient}{RESET}")

        # drawn parameters (the history only keeps the ranges): used by the sample metrics
        subject["applied_params"] = list(subject.get("applied_params", [])) + [{
            "name": "RandomPerlinIntensity", "alpha": alpha, "threshold": threshold, "p_gradient": bool(p_gradient),
            "labels": [int(l) for l in self.labels_to_target if (subject[self.label_image_name].data == l).any()],
            "scale": self.scale, "octaves": self.octaves}]
        for image_name, image in self.get_images_dict(subject).items():
            if not isinstance(image, tio.ScalarImage):
                continue
            logger.info(f"{BLUE}[RandomPerlinIntensity]{RESET} Apply on RandomPerlinIntensity to image: {image_name} with labels: {self.labels_to_target}")
            spatial_shape = tuple(image.data.shape[1:])

            device = image.data.device
            label_data = subject[self.label_image_name].data
            spacing = tuple(float(v) for v in image.spacing)
            margin = int(np.ceil(self.scale))
            for label in self.labels_to_target:
                mask = (label_data == label).reshape(spatial_shape)
                if not mask.any():
                    continue
                # seed of the noise (one draw of the python stream per label, as before)
                base = random.randint(0, 2 ** 31 - 1) if self.seed is None else self.seed
                # noise computed only on the bounding box of the label (+ one period)
                nz = [torch.nonzero(mask.any(dim=tuple(d for d in range(3) if d != k))).flatten() for k in range(3)]
                box = tuple(slice(max(0, int(i.min()) - margin), min(n, int(i.max()) + margin + 1))
                            for i, n in zip(nz, spatial_shape))
                m = mask[box]
                perlin = generate_perlin_map(
                    tuple(m.shape), scale=self.scale, octaves=self.octaves, lacunarity=self.lacunarity,
                    base=base, threshold=threshold, normalize=True,
                ).to(device)
                if p_gradient:
                    perlin = perlin * self.create_gradient_mask_from_tensor(m, spacing).to(device)
                values = perlin[m.to(device)]
                values = (values - values.mean()) * alpha
                crop = image.data[0][box]
                crop[m] = (crop[m] + values.to(crop.dtype)).clamp_(0, 1)
                image.data[0][box] = crop

        return subject