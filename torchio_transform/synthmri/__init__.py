"""Anomaly transforms (pure torch), usable by name in the generate.py JSON configs."""
from .pushing import PushingAnomaly
from .ms import MSLesions
from .periventricular import PeriventricularLesions
from .stroke import StrokeLesion
from .wmh import WMHyperintensities
from .deform import DeformTissue

ANOMALY_TRANSFORMS = {c.__name__: c for c in (PushingAnomaly, MSLesions, PeriventricularLesions,
                                              StrokeLesion, WMHyperintensities, DeformTissue)}
