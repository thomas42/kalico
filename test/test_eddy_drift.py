import configparser
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from klippy_testing import PrinterShim, Restart

from klippy import mcu, reactor
from klippy.configfile import PrinterConfig
from klippy.extras.ldc1612 import LDC1612
from klippy.extras.probe_eddy_current import EddyCalibration, EddyEndstopWrapper
from klippy.extras.temperature_probe import EddyDriftCompensation
from klippy.gcode import CommandError
from klippy.printer import Printer

Z_SECTION = "probe_eddy_current eddy"
TEMP_SECTION = "temperature_probe eddy"
CAL_TEMP = 20.0
COIL_TEMP = 50.0
HEIGHTS = [0.05 + 0.5 * index for index in range(9)]


def _frequency(height, temp):
    return (
        3_200_000
        - 40_000 * height
        + 5 * temp
        + height * (2 * temp + 0.25 * temp**2)
    )


CURVES = [
    f"{3_200_000 - 40_000 * height}, {5 + 2 * height}, {0.25 * height}"
    for height in HEIGHTS
]


@pytest.fixture
def calibration_config(tmp_path):
    path = tmp_path / "printer.cfg"
    loop = reactor.Reactor()
    printer = Printer(
        loop, None, {"config_file": str(path), "debuginput": True}
    )
    configfile = PrinterConfig(printer)
    printer.add_object("configfile", configfile)

    def load(**temp_options):
        config = configparser.RawConfigParser()
        config[Z_SECTION] = {
            "calibrate": ", ".join(
                f"{height}:{_frequency(height, CAL_TEMP)}" for height in HEIGHTS
            )
        }
        config[TEMP_SECTION] = temp_options
        with path.open("w") as cfg:
            config.write(cfg)
        return configfile.read_main_config()

    try:
        yield load
    finally:
        loop.finalize()


def _compensation(config):
    sensor = SimpleNamespace(get_temp=lambda: (COIL_TEMP, 0.0))
    return EddyDriftCompensation(config.getsection(TEMP_SECTION), sensor)


def _enable_command(config, value):
    gcode = config.get_printer().lookup_object("gcode")
    command = "TEMPERATURE_PROBE_ENABLE"
    return gcode.create_gcode_command(
        command, f"{command} ENABLE={value}", {"ENABLE": str(value)}
    )


@pytest.mark.parametrize("height", [0.05, 0.30, 2.55, 3.80])
def test_thermal_drift_interpolates_in_both_directions(
    calibration_config, height
):
    comp = _compensation(
        calibration_config(
            drift_calibration="\n".join(CURVES), calibration_temp=CAL_TEMP
        )
    )
    cold = _frequency(height, CAL_TEMP)
    hot = _frequency(height, COIL_TEMP)
    assert comp.adjust_freq(hot) == pytest.approx(cold, abs=1e-6)
    assert comp.unadjust_freq(cold) == pytest.approx(hot, abs=1e-6)


def test_thermal_drift_leaves_out_of_range_frequency_alone(calibration_config):
    comp = _compensation(
        calibration_config(
            drift_calibration="\n".join(CURVES), calibration_temp=CAL_TEMP
        )
    )
    # This frequency falls between the cold and hot lowest curves.
    sample = _frequency(HEIGHTS[-1], COIL_TEMP) - 100
    assert comp.adjust_freq(sample) == sample
    sample = _frequency(HEIGHTS[-1], CAL_TEMP) - 100
    assert comp.unadjust_freq(sample) == sample


@pytest.mark.parametrize("mode", ["enabled", "disabled", "absent"])
def test_eddy_calibration_preserves_raw_frequency(calibration_config, mode):
    temp_options = (
        {"drift_calibration": "\n".join(CURVES), "calibration_temp": CAL_TEMP}
        if mode != "absent"
        else {}
    )
    config = calibration_config(**temp_options)
    calibration = EddyCalibration(config.getsection(Z_SECTION))
    if mode != "absent":
        comp = _compensation(config)
        if mode == "disabled":
            comp.set_enabled(_enable_command(config, 0))
        calibration.register_drift_compensation(comp)

    height = 1.30
    freq = calibration.height_to_freq(height)
    expected_temp = COIL_TEMP if mode == "enabled" else CAL_TEMP
    assert freq == pytest.approx(_frequency(height, expected_temp), abs=1e-6)
    samples = [(1.0, freq, 0.0)]
    calibration.apply_calibration(samples)
    assert samples == [(1.0, freq, height)]


@pytest.mark.parametrize(
    "curves",
    [
        pytest.param(["3200000, 5", *CURVES[1:]], id="incomplete-polynomial"),
        pytest.param(CURVES[:-1], id="missing-polynomial"),
        pytest.param(["nan, 5, 0", *CURVES[1:]], id="nonfinite"),
        pytest.param(
            ["3200000, 0, 0", "3190698, 610, -10", *CURVES[2:]],
            id="overlap-only-between-integers",
        ),
        pytest.param(
            ["3200000, 0, 0", "3192000, 600, -10", *CURVES[2:]],
            id="overlap-at-intermediate-temperature",
        ),
    ],
)
def test_thermal_drift_rejects_invalid_curves(calibration_config, curves):
    config = calibration_config(
        drift_calibration="\n".join(curves), calibration_temp=CAL_TEMP
    )
    with pytest.raises(configparser.Error):
        _compensation(config)


@pytest.mark.parametrize(
    "temp_options",
    [
        pytest.param({"calibration_temp": CAL_TEMP}, id="missing-curves"),
        pytest.param(
            {"drift_calibration": "\n".join(CURVES)}, id="missing-z-temperature"
        ),
    ],
)
def test_thermal_drift_requires_complete_calibration(
    calibration_config, temp_options
):
    config = calibration_config(**temp_options)
    comp = _compensation(config)
    assert not comp.is_enabled()
    with pytest.raises(CommandError, match="temperature"):
        comp.set_enabled(_enable_command(config, 1))
    assert not comp.is_enabled()
    sample = _frequency(1.3, COIL_TEMP)
    assert comp.adjust_freq(sample) == sample
    assert comp.unadjust_freq(sample) == sample


def test_fitted_drift_curves_survive_save_config(tmp_path):
    path = tmp_path / "printer.cfg"
    path.write_text(f"[{TEMP_SECTION}]\ncalibration_temp: {CAL_TEMP}\n")
    args = {"config_file": str(path)}
    with PrinterShim(args) as printer:
        comp = _compensation(printer.load_config())
        comp.start_calibration()
        temps = (16.0, 27.0, 45.0, 53.0)
        for height, samples in zip(HEIGHTS, comp.calibration_samples):
            samples.extend((temp, _frequency(height, temp)) for temp in temps)
        comp.finish_calibration(True)
        with pytest.raises(Restart):
            printer.call("SAVE_CONFIG")
    with PrinterShim(args) as printer:
        loaded = _compensation(printer.load_config())
    assert loaded.dc_min_temp == temps[0]
    height = 2.8
    adjusted = loaded.adjust_freq(_frequency(height, COIL_TEMP))
    assert adjusted == pytest.approx(_frequency(height, CAL_TEMP), abs=0.005)


def test_failed_fit_preserves_active_calibration(calibration_config):
    config = calibration_config(
        drift_calibration="\n".join(CURVES), calibration_temp=CAL_TEMP
    )
    comp = _compensation(config)
    comp.start_calibration()
    for samples in comp.calibration_samples:
        samples.extend([(20.0, 3200000.0)] * 3)
    with pytest.raises(CommandError, match="fit"):
        comp.finish_calibration(True)
    assert comp.is_enabled()
    assert (
        not config.get_printer().lookup_object("configfile").save_config_pending
    )


def test_temperature_loss_fails_homing_and_recovers_raw_stream(
    calibration_config,
):
    config = calibration_config(
        drift_calibration="\n".join(CURVES), calibration_temp=CAL_TEMP
    )
    comp = _compensation(config)
    calibration = EddyCalibration(config.getsection(Z_SECTION))
    calibration.register_drift_compensation(comp)
    wrapper = EddyEndstopWrapper.__new__(EddyEndstopWrapper)
    wrapper._printer = config.get_printer()
    wrapper._calibration = calibration
    wrapper._z_offset = 2.5
    wrapper._mcu = SimpleNamespace(is_fileoutput=lambda: False)
    wrapper._sensor_helper = Mock()
    wrapper._dispatch = Mock()
    wrapper._dispatch.stop.return_value = mcu.MCU_trsync.REASON_ENDSTOP_HIT
    wrapper._is_sampling = False
    wrapper.home_start(1.0, 0.0, 0, 0.0)
    freq = _frequency(2.5, COIL_TEMP)
    assert wrapper._sensor_helper.setup_home.call_args.args[1] == pytest.approx(
        freq
    )
    comp.temp_sensor.get_temp = lambda: (0.0, 0.0)
    with pytest.raises(CommandError, match="temperature"):
        wrapper.home_wait(10.0)
    with pytest.raises(CommandError, match="temperature"):
        wrapper.home_start(11.0, 0.0, 0, 0.0)
    wrapper._dispatch.start.assert_called_once()
    samples = [(11.0, freq, 0.0)]
    calibration.apply_calibration(samples)
    assert samples == [(11.0, freq, 99.9)]
    comp.temp_sensor.get_temp = lambda: (COIL_TEMP, 0.0)
    calibration.apply_calibration(samples)
    assert samples == [(11.0, freq, 2.5)]


def test_invalid_extrapolation_blocks_homing(calibration_config):
    # At 65 C these first two curves cross beyond the 60 C validation range.
    config = calibration_config(
        drift_calibration="\n".join(
            ["3200000,0,0", "3187000,200,0", *CURVES[2:]]
        ),
        calibration_temp=CAL_TEMP,
    )
    comp = _compensation(config)
    comp.temp_sensor.get_temp = lambda: (66.0, 0.0)
    with pytest.raises(CommandError, match="invalid drift"):
        comp.unadjust_freq(3195000.0)


@pytest.mark.parametrize("threshold", [0.49, 0x0FFFFFFF - 0.5, float("nan")])
def test_unreachable_ldc_threshold_rejected(threshold):
    ldc = LDC1612.__new__(LDC1612)
    ldc.printer = SimpleNamespace(command_error=CommandError)
    ldc.freq_conv = 0.125
    with pytest.raises(CommandError, match="homing frequency"):
        ldc.check_home_frequency(ldc.freq_conv * threshold)
