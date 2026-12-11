import numpy as np

import api


def test_low_confidence_is_review():
    probs = np.array([0.55, 0.45])
    assert api._from_probs(probs, ["hpc", "bigdata"], 0.7) == ("revisar", 0.55)


def test_high_confidence_keeps_class():
    probs = np.array([0.1, 0.9])
    assert api._from_probs(probs, ["hpc", "bigdata"], 0.7) == ("bigdata", 0.9)
