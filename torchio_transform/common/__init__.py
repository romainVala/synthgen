"""Pure-torch building blocks shared by the synthgen transforms."""
from .fields import default_device, set_device, gaussian_blur, gaussian_random_field, signed_distance, surface_normals
from .warp import (
    WarpGrid, compose, exp_velocity, jacobian_determinant, field_stats, bspline_evaluate,
    control_point_velocity, anchored_velocity, surface_velocity, mass_effect_velocity,
    fixed_region_weight, moving_region_weight, border_weight, finalize, apply_to_labels, apply_to_image,
)
from .deferred import DeferredState, Layer
