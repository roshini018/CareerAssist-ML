"""Single, shared input schema for training and inference."""
import math
from collections import OrderedDict
import pandas as pd

FIELDS = OrderedDict([
    ("CGPA", ("CGPA", 0, 10, 0.01, 7.7)),
    ("Internships", ("Internships", 0, 20, 1, 1)),
    ("Projects", ("Projects", 0, 50, 1, 2)),
    ("Workshops/Certifications", ("Workshops / certifications", 0, 50, 1, 1)),
    ("AptitudeTestScore", ("Aptitude score", 0, 100, 1, 80)),
    ("SoftSkillsRating", ("Soft skills (out of 5)", 1, 5, 0.1, 4.4)),
    ("ExtracurricularActivities", ("Extracurricular activities", 0, 1, 1, 1)),
    ("PlacementTraining", ("Placement training", 0, 1, 1, 1)),
    ("SSC_Marks", ("10th marks (%)", 0, 100, 1, 70)),
    ("HSC_Marks", ("12th marks (%)", 0, 100, 1, 75)),
])
FEATURES = list(FIELDS)
BINARY = {"ExtracurricularActivities", "PlacementTraining"}
TARGET = "PlacementStatus"

def parse_profile(values):
    profile = {}
    for key, (label, low, high, step, default) in FIELDS.items():
        try:
            value = float(values[key])
        except (KeyError, ValueError, TypeError):
            raise ValueError(f"{label}: enter a valid value.") from None
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{label}: must be between {low} and {high}.")
        if step == 1 and not value.is_integer():
            raise ValueError(f"{label}: use a whole number.")
        profile[key] = int(value) if step == 1 else round(value, 3)
    return profile

def frame(profile):
    return pd.DataFrame([[profile[k] for k in FEATURES]], columns=FEATURES)

def load_data(path):
    data = pd.read_csv(path)
    for key in BINARY:
        data[key] = data[key].map({"Yes": 1, "No": 0})
    data[TARGET] = data[TARGET].map({"Placed": 1, "NotPlaced": 0})
    if data[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError("Dataset has missing or unrecognized input/target values.")
    raw_count = len(data)
    clean = data[FEATURES + [TARGET]].drop_duplicates().reset_index(drop=True)
    return clean, raw_count
