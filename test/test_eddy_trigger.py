from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from klippy.extras.ldc1612 import (
    CONFIG_ACTIVE,
    CONFIG_SLEEP_MODE_EN,
    LDC1612,
    LDC1612_DEV_ID,
    LDC1612_MANUF_ID,
    NORMAL_SAMPLE_RATE,
    REG_CONFIG,
    REG_RCOUNT0,
)
from klippy.extras.trigger_analog import (
    MAX_VALID_RAW_VALUE,
    TAP_SAMPLE_RATE,
    LDC1612TapTrigger,
)
from klippy.gcode import CommandError


def test_legacy_mcu_keeps_ordinary_config_and_rejects_tap():
    mcu = Mock()
    mcu.get_printer.return_value.command_error = CommandError
    mcu.get_name.return_value = "eddy"
    mcu.try_lookup_command.return_value = None
    sensor = SimpleNamespace(get_mcu=lambda: mcu)
    tap = LDC1612TapTrigger(sensor, Mock())
    tap._build_config()
    assert not tap.is_supported()
    mcu.create_oid.assert_not_called()
    mcu.add_config_cmd.assert_not_called()
    with pytest.raises(CommandError, match="Tap support on MCU 'eddy'"):
        tap.prepare(2.0, 1000)


def test_tap_peak_drop_uses_millihertz_per_sample():
    mcu = Mock()
    mcu.get_printer.return_value.command_error = CommandError
    tap = LDC1612TapTrigger(SimpleNamespace(get_mcu=lambda: mcu), Mock())
    tap._home_cmd = Mock()
    tap.prepare(2.0, 1000)
    assert tap._trigger_value == 5000
    with pytest.raises(
        CommandError, match="Invalid Eddy Tap threshold or speed"
    ):
        tap.prepare(2.0, float("inf"))


def test_tap_arms_only_during_sampling_and_disarms_on_fault():
    mcu = Mock()
    mcu.get_printer.return_value.command_error = CommandError
    mcu.create_oid.side_effect = [1, 2]
    mcu.get_enumerations.return_value = {
        "trigger_analog_error:": {"MONITOR": 2}
    }
    mcu.print_time_to_clock.return_value = 12000000
    mcu.seconds_to_clock.return_value = 30000
    mcu.lookup_command.side_effect = lambda *a, **k: Mock()
    dispatch = Mock()
    dispatch.get_oid.return_value = 3
    sensor = Mock(oid=4, freq_conv=24000000 / (1 << 28))
    sensor.get_mcu.return_value = mcu
    tap = LDC1612TapTrigger(sensor, dispatch)
    tap._build_config()
    tap.prepare(5.0, 2000)
    sensor.is_tap_sampling.return_value = False
    with pytest.raises(CommandError, match="sampling has not started"):
        tap.home_start(1.0, 0, 0, 0)
    dispatch.start.assert_not_called()
    sensor.is_tap_sampling.return_value = True
    tap.home_start(1.0, 0, 0, 0)
    tap._set_scale_cmd.send.assert_called_once_with([1, 0, 93750000, 20, 1])
    tap._set_trigger_cmd.send.assert_called_once_with(
        [2, "diff_peak_gt", 25000]
    )
    dispatch.stop.return_value = tap.REASON_TRIGGER_ANALOG + 2
    with pytest.raises(CommandError, match="MONITOR"):
        tap.home_wait(1.8)
    tap._home_cmd.send.assert_called_with([2, 0, 0, 0, 0, 0, 0])
    tap._query_state_cmd.send.assert_not_called()


@pytest.fixture
def sensor():
    sensor = LDC1612.__new__(LDC1612)
    sensor.data_rate = NORMAL_SAMPLE_RATE
    sensor._tap_trigger = Mock()
    sensor._tap_clients = set()
    sensor._sampling_lock = Lock()
    sensor.ffreader = Mock()
    sensor.clock_freq = 12_000_000
    sensor.set_reg = Mock()
    sensor._stop_sampling = Mock()
    sensor._start_sampling = Mock()
    sensor.batch_bulk = Mock(is_started=True)
    return sensor


def test_tap_clients_share_rate_and_last_cancellation_restores_normal(sensor):
    callback = Mock(return_value=True)
    cancel1 = sensor.add_tap_client(callback)
    cancel2 = sensor.add_tap_client(Mock(return_value=True))
    assert sensor.is_tap_sampling()
    assert sensor.data_rate == TAP_SAMPLE_RATE
    msg = {"data": [(42.125, 3_192_100.0, 999.9)]}
    forward = sensor.batch_bulk.add_client.call_args_list[0].args[0]
    assert forward(msg)
    callback.assert_called_once_with(msg)

    cancel1()
    assert not forward(msg)
    assert sensor.is_tap_sampling()
    cancel2()
    cancel2()
    assert sensor.data_rate == NORMAL_SAMPLE_RATE
    assert not sensor.is_tap_sampling()
    assert sensor._start_sampling.call_count == 2
    assert sensor._stop_sampling.call_count == 2
    assert sensor.set_reg.call_args_list == [
        call(REG_CONFIG, CONFIG_ACTIVE | CONFIG_SLEEP_MODE_EN),
        call(REG_RCOUNT0, 1875),
        call(REG_CONFIG, CONFIG_ACTIVE),
        call(REG_CONFIG, CONFIG_ACTIVE | CONFIG_SLEEP_MODE_EN),
        call(REG_RCOUNT0, 3000),
        call(REG_CONFIG, CONFIG_ACTIVE),
    ]


def test_first_tap_stream_wakes_at_new_rate_before_polling(sensor):
    sensor.batch_bulk.is_started = False
    sensor.batch_bulk.add_client.side_effect = lambda _: (
        sensor._start_measurements()
    )
    sensor.read_reg = Mock(side_effect=[LDC1612_MANUF_ID, LDC1612_DEV_ID])
    sensor.mcu = Mock()
    sensor.dccal = Mock()
    sensor.dccal.get_drive_current.return_value = 15
    sensor.sensor_div = 2
    sensor.error_mask_amplitude = 0
    sensor.name = "eddy"
    commands = Mock()
    commands.attach_mock(sensor.set_reg, "set_reg")
    commands.attach_mock(sensor._start_sampling, "start_sampling")

    sensor.add_tap_client(Mock())
    assert sensor.is_tap_sampling()
    assert commands.mock_calls[:2] == [
        call.set_reg(REG_CONFIG, CONFIG_ACTIVE | CONFIG_SLEEP_MODE_EN),
        call.set_reg(REG_RCOUNT0, 1875),
    ]
    assert commands.mock_calls[-2:] == [
        call.set_reg(REG_CONFIG, CONFIG_ACTIVE),
        call.start_sampling(),
    ]


@pytest.mark.parametrize("overflows", [0, 1])
def test_tap_drops_one_leading_zero_only_when_followed_by_data(
    sensor, overflows
):
    sensor.add_tap_client(Mock())
    sensor.last_error_count = 0
    sensor.freq_conv = 24_000_000 / (1 << 28)
    sensor.calibration = None
    sensor.ffreader.get_total_overflows.return_value = overflows
    raw = 35_783_936
    sensor.ffreader.pull_samples.side_effect = [
        ([], 0),
        ([(1.0, 0), (1.0025, raw), (1.005, raw)], overflows),
        ([(1.0075, 0), (1.010, raw)], 0),
    ]
    assert sensor._process_batch(1.0) == {}
    first = sensor._process_batch(1.1)
    assert first["errors"] == 0
    assert first["overflows"] == overflows
    assert [s[0] for s in first["data"]] == [1.0025, 1.005]
    assert sensor._process_batch(1.2)["errors"] == 1


@pytest.mark.parametrize(
    "values", [(0,), (0, 0, 100), (100, 0), (0x10000000, 100)]
)
def test_tap_start_still_rejects_sensor_faults(sensor, values):
    sensor.add_tap_client(Mock())
    sensor.last_error_count = 0
    sensor.freq_conv = 0.125
    sensor.calibration = None
    sensor.ffreader.get_total_overflows.return_value = 0
    sensor.ffreader.pull_samples.return_value = (
        [(1.0 + i / TAP_SAMPLE_RATE, val) for i, val in enumerate(values)],
        0,
    )
    assert sensor._process_batch(1.1)["errors"] > 0


def test_tap_reports_an_all_invalid_batch(sensor):
    sensor.add_tap_client(Mock())
    sensor.last_error_count = 0
    sensor.freq_conv = 0.125
    sensor.calibration = None
    sensor.ffreader.pull_samples.return_value = (
        [(1.0, 0), (1.0025, MAX_VALID_RAW_VALUE + 1)],
        0,
    )
    sensor.ffreader.get_total_overflows.return_value = 0
    assert sensor._process_batch(1.1) == {
        "data": [],
        "errors": 2,
        "overflows": 0,
    }

    sensor.ffreader.pull_samples.return_value = (
        [(1.005, 26_000_000)],
        0,
    )
    assert sensor._process_batch(1.2)["data"] == [(1.005, 3_250_000.0, 999.9)]
