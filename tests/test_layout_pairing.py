import numpy as np

from ecgdigit.layout.yolo import Box, pair_names_to_leads, pair_pulses_to_leads


def _b(cls, x0, y0, x1, y1):
    return Box(cls, np.array([x0, y0, x1, y1], float), 0.9)


def test_names_pair_with_the_trace_they_start():
    # two rows of two leads; names sit just below the start of each trace
    leads = [_b("lead", 100, 100, 500, 160), _b("lead", 500, 100, 900, 160),
             _b("lead", 100, 300, 500, 360), _b("lead", 500, 300, 900, 360)]
    names = [_b("name", 505, 165, 530, 185), _b("name", 102, 365, 120, 385),
             _b("name", 101, 165, 115, 185), _b("name", 503, 365, 540, 385)]
    assert pair_names_to_leads(leads, names) == {1: 0, 2: 1, 0: 2, 3: 3}


def test_far_names_are_not_paired():
    leads = [_b("lead", 100, 100, 500, 160)]
    names = [_b("name", 800, 600, 820, 620)]
    assert pair_names_to_leads(leads, names) == {}


def test_pulse_pairs_with_first_trace_in_its_row():
    leads = [_b("lead", 120, 100, 500, 160), _b("lead", 500, 100, 900, 160), _b("lead", 120, 300, 500, 360)]
    pulses = [_b("pulse", 80, 90, 118, 150), _b("pulse", 80, 290, 117, 350)]
    assert pair_pulses_to_leads(leads, pulses) == {0: 0, 2: 1}
