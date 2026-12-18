"""Registration transforms (pure torch, CPU or GPU), usable by name in the generate.py JSON configs."""
from .coregister import ElastixCoregister

REGISTRATION_TRANSFORMS = {c.__name__: c for c in (ElastixCoregister,)}
