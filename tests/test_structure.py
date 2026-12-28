"""Check that every module imports and every data file loads."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).resolve().parents[1] / "data"
MODULES = ["segment", "embed", "classify", "profile", "score", "explain", "vocab", "intake", "filters", "therapist_profile", "match"]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(f"matcher.{name}")


@pytest.mark.parametrize(
    ("path", "version"),
    [
        ("taxonomy/areas_v2.json", "2.0"),
        ("therapists/therapists_v1.json", "1.2"),
        ("vocab/approaches_v1.json", "1.0"),
        ("vocab/patient_wording_v1.json", "1.1"),
        ("artifacts/thresholds_v1.json", 1),
    ],
)
def test_json_loads(path, version):
    assert json.loads((DATA / path).read_text(encoding="utf-8"))["version"] == version


def test_prototypes_load():
    assert np.load(DATA / "artifacts/prototypes_v1.npy").ndim == 2
