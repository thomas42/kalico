import pytest

from klippy.extras.eddy_tap_fit import analyze_pullback

SPS = 250.0
HALT_Z = -0.150
SPEED = 5.0
THRESHOLD = 2000.0
LIFT_TIME = 10.0
START = LIFT_TIME - 0.010
END = LIFT_TIME + 0.150
CONTACT_Z = HALT_Z + 0.120
CONTACT_FREQ = 3_200_000.0


def _pullback(
    *, contact_z=CONTACT_Z, slope=-40_000.0, curvature=2500.0, noise=0.0
):
    acceleration = 300.0
    ramp_duration = SPEED / acceleration
    samples = []
    for i in range(40):
        time = START + (i + 0.5) / SPS
        elapsed = max(0.0, time - LIFT_TIME)
        lift = 0.5 * acceleration * min(elapsed, ramp_duration) ** 2
        lift += SPEED * max(0.0, elapsed - ramp_duration)
        z = HALT_Z + round(lift / 0.0025) * 0.0025
        dz = z - contact_z
        freq = CONTACT_FREQ + (
            -600.0 * dz if dz <= 0.0 else slope * dz + curvature * dz**2
        )
        freq += noise * (i * 13 % 7 - 3)
        samples.append((time, z, freq))
    return samples


def test_synthetic_tap_pullback():
    coeffs = analyze_pullback(
        _pullback(),
        HALT_Z,
        SPEED,
        SPS,
        THRESHOLD,
        start_time=START,
        end_time=END,
    )
    assert coeffs[0] == pytest.approx(CONTACT_Z, abs=0.00005)
    assert coeffs[1] == pytest.approx(CONTACT_FREQ, abs=0.5)
    assert coeffs[2:] == pytest.approx((-600.0, -40_000.0, 2500.0), abs=5.0)


@pytest.mark.parametrize(
    ("curvature", "expected"),
    [
        (
            2500.0,
            (
                -0.030181046,
                3200005.132478428,
                -555.221683804,
                -39993.624363616,
                2499.454858895,
            ),
        ),
        (
            -200.0,
            (
                -0.029861755,
                3200004.594845780,
                -558.746636089,
                -40112.334859296,
                0.0,
            ),
        ),
    ],
)
def test_fit_matches_pinned_klipper(curvature, expected):
    # EddyTap._analyze_pullback output from Klipper 57330fa with a pivoted solver.
    data = _pullback(curvature=curvature, noise=5.0)
    coeffs = analyze_pullback(data, HALT_Z, SPEED, SPS, THRESHOLD)
    assert coeffs == pytest.approx(expected, rel=0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("empty", "Unable to obtain"),
        ("missing_sample", "Gaps in the data"),
        ("short_cycle", "CLKIN frequency too low"),
        ("short_lift", "insufficient lift"),
        ("nonfinite_sample", "Invalid eddy tap input"),
        ("reversed_z", "nondecreasing"),
    ],
)
def test_invalid_pullback_samples(case, message):
    data = _pullback()
    if case == "empty":
        data = []
    elif case == "missing_sample":
        del data[10]
    elif case == "short_cycle":
        data[0] = (data[1][0] - 0.5 / SPS, *data[0][1:])
    elif case == "short_lift":
        data = data[:15]
    elif case == "nonfinite_sample":
        data[4] = (*data[4][:2], float("nan"))
    elif case == "reversed_z":
        data[10] = (data[10][0], HALT_Z, data[10][2])
    with pytest.raises(ValueError, match=message) as error:
        analyze_pullback(data, HALT_Z, SPEED, SPS, THRESHOLD)
    assert error.value.coeffs is None


@pytest.mark.parametrize("leading", [True, False])
def test_pullback_checks_sample_window_edges(leading):
    window = (
        {"start_time": START - 1.0 / SPS, "end_time": END}
        if leading
        else {"start_time": START, "end_time": END + 1.0 / SPS}
    )
    with pytest.raises(ValueError, match="Gaps in the data"):
        analyze_pullback(_pullback(), HALT_Z, SPEED, SPS, THRESHOLD, **window)


@pytest.mark.parametrize(
    ("min_z", "threshold", "slope", "reason"),
    [
        (HALT_Z, 60_000.0, -40_000.0, "no contact"),
        (HALT_Z, THRESHOLD, 1000.0, "invalid free air slope"),
        (CONTACT_Z - 0.020, THRESHOLD, -40_000.0, "invalid depress distance"),
        (CONTACT_Z - 0.260, THRESHOLD, -40_000.0, "invalid depress distance"),
    ],
)
def test_failed_fit_preserves_coefficients(min_z, threshold, slope, reason):
    data = _pullback(slope=slope)
    if slope > 0.0:
        data = [
            (time, z, freq + 8000.0 * min(0.0, z - CONTACT_Z))
            for time, z, freq in data
        ]
    with pytest.raises(ValueError, match=reason) as error:
        analyze_pullback(data, min_z, SPEED, SPS, threshold)
    assert error.value.coeffs[0] == pytest.approx(CONTACT_Z, abs=0.00005)
