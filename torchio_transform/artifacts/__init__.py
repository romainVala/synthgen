"""MRI acquisition artefact transforms (pure torch, CPU or GPU), usable by name in the generate.py JSON configs."""
from .kspace_motion import KSpaceMotion

ARTIFACT_TRANSFORMS = {c.__name__: c for c in (KSpaceMotion,)}
