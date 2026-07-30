import numpy as np
import pandas as pd

from src.features.build_features import compute_georisk_index


def test_compute_georisk_index():
    row = pd.Series({
        'total_fatalities': 50,
        'conflict_event_count': 10,
        'avg_goldstein': -5,
        'avg_tone': -4
    })

    score = compute_georisk_index(row)

    # fatality = min(50/10, 40) = 5
    # conflict = min(10/5, 30) = 2
    # instability = 5/10 * 20 = 10
    # tone = 4/10 * 10 = 4
    # sum = 21
    assert np.isclose(score, 21.0)

    # Check max bound
    row_max = pd.Series({
        'total_fatalities': 500, # 40
        'conflict_event_count': 200, # 30
        'avg_goldstein': -15, # >20 maxes out or just linearly scales: 15/10*20 = 30
        'avg_tone': -12 # 12/10*10 = 12
    })
    score_max = compute_georisk_index(row_max)
    assert score_max <= 100.0

def test_no_negative_risk():
    row = pd.Series({
        'total_fatalities': 0,
        'conflict_event_count': 0,
        'avg_goldstein': 5, # positive goldstein should contribute 0
        'avg_tone': 2
    })
    score = compute_georisk_index(row)
    assert score == 0.0

