"""Exercise the actual Kalico command paths against synthetic step history."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_axis_twist_compensation
import test_manual_probe

from klippy.extras.eddy_tap import EddyTap
from klippy.extras.probe import PrinterProbe, ProbePointsHelper
from klippy.extras.z_calibration import ZCalibrationHelper
from klippy.gcode import CommandError

CALIBRATE = "PROBE_EDDY_CURRENT_TAP_CALIBRATE"
context = test_manual_probe.context
thermal_eddy = test_manual_probe.thermal_eddy


@pytest.fixture
def rig(context, thermal_eddy):
    printer, config, _, gcode, _ = context
    temp, positions, saved = thermal_eddy
    toolhead = printer.lookup_object("toolhead")
    calibration = temp.eddy.calibration
    calibration.load_calibration(
        [
            (z, 3200000 - 40000 * z + 2000 * z**2)
            for z in (0.05, 0.1, 0.4, 0.7, 3)
        ]
    )
    config.fileconfig.read_dict(
        {
            calibration.name: {
                "z_offset": "2.5",
                "y_offset": "25.25",
                "samples": "3",
                "tap_z_offset": "0.025",
                "tap_threshold": "5000",
            },
            "stepper_z": {"position_min": "-3"},
        }
    )
    section = config.getsection(calibration.name)
    wrapper = SimpleNamespace(_calibration=calibration)
    owner = calibration.pprobe = PrinterProbe(section, wrapper)
    trigger = Mock()
    sensor = SimpleNamespace(
        setup_tap=lambda dispatch: trigger,
        get_tap_sample_rate=lambda: 400,
        get_mcu=lambda: SimpleNamespace(estimated_print_time=lambda now: 0.0),
    )
    tap = owner.tap_probe = EddyTap(section, owner, sensor, None)
    state = SimpleNamespace(
        printer=printer,
        toolhead=toolhead,
        run=gcode.run_script,
        config=config,
        temp=temp,
        positions=positions,
        saved=saved,
        owner=owner,
        tap=tap,
        trigger=trigger,
        sensor=sensor,
        contacts=[],
        clients=0,
        error=None,
        contact_z=-0.12,
        home=[],
    )

    def subscribe(callback):
        state.clients += 1
        state.callback = callback
        callback({"data": [(-1.0, 3150000, 0.0)], "errors": 0, "overflows": 0})

        def cancel():
            state.clients -= 1
            state.callback = None

        return cancel

    def probe_move(endstop, pos, speed, gcmd):
        assert endstop is trigger and pos[2] == -3.0
        assert state.clients == 1
        state.contacts.append(toolhead.position[:3])
        if state.error == "trigger":
            raise CommandError("Bad trigger")
        if state.error == "scatter":
            state.contact_z += 0.12
        # Actual halt is below contact. Neither the halt nor trig_pos is Z0.
        toolhead.position[2] = state.contact_z - 0.10
        return [pos[0], pos[1], state.contact_z - 0.05]

    original_move = toolhead.manual_move
    history = {}

    def move(pos, speed):
        if state.clients and pos[2] is not None:
            data = []
            lift = toolhead.get_last_move_time()
            for i in range(-4, 62):
                dt = (i + 0.5) / 400
                z = toolhead.position[2] + max(dt, 0) * speed
                history[lift + dt] = z
                dz = z - state.contact_z
                freq = (
                    3200000
                    - (500 if dz <= 0 else 40000) * dz
                    + 500 * max(0, dz) ** 2
                )
                # The calibrated distance is deliberately unusable.
                data.append((lift + dt, freq, 99.9))
            if state.error == "gap":
                del data[15]
            state.callback(
                {
                    "data": data,
                    "errors": int(state.error == "sensor"),
                    "overflows": 0,
                }
            )
        original_move(pos, speed)

    def home(pos, homing_axes):
        state.home.append((pos[2], homing_axes))

    stepper = SimpleNamespace(
        get_name=lambda: "z",
        get_past_mcu_position=history.__getitem__,
        mcu_to_commanded_position=lambda value: value,
        get_commanded_position=lambda: toolhead.position[2],
    )
    toolhead.get_status = lambda now: {
        "homed_axes": "xyz",
        "axis_maximum": (245, 190, 200),
    }
    toolhead.get_max_velocity = lambda: (150.0, 1000.0)
    toolhead.get_kinematics = lambda: SimpleNamespace(
        max_z_velocity=15.0,
        get_steppers=lambda: [stepper],
        calc_position=lambda pos: [0.0, 0.0, pos["z"]],
    )
    toolhead.manual_move = move
    toolhead.set_position = home
    printer.add_object("homing", SimpleNamespace(probing_move=probe_move))
    sensor.add_tap_client = subscribe
    return state


def test_tap_reports_contact_and_homes_after_lift(rig):
    rig.run("PROBE METHOD=tap PROBE=coil HOME=Z")
    assert rig.owner.last_z_result == pytest.approx(-0.145, abs=0.00005)
    assert rig.home[0][0] == pytest.approx(3.925, abs=0.00005)
    assert rig.home[0][1] == "z"
    assert rig.contacts == [[100.0, 100.0, 5.0]]
    assert rig.owner.get_offsets() == (0, 25.25, 2.5)
    assert rig.tap.get_offsets() == (0, 0, 0)
    assert rig.clients == 0


def test_threshold_stages_and_persistence(rig):
    rig.tap.threshold = None
    rig.run(CALIBRATE)
    assert not rig.contacts
    for stage in ("refine", "verify"):
        with pytest.raises(CommandError, match="Must complete"):
            rig.run(f"{CALIBRATE} TAP={stage}")
    rig.run(f"{CALIBRATE} CHIP=coil TAP=guess")
    rig.trigger.prepare.assert_called_with(5.0, 6000.0)
    rig.run(f"{CALIBRATE} TAP=refine")
    assert not rig.saved
    assert rig.tap.refined == pytest.approx(7900, abs=2)
    rig.run(f"{CALIBRATE} TAP=verify")
    assert len(rig.contacts) == 7
    assert all(p[2] == pytest.approx(3.78) for p in rig.contacts[1:])
    assert float(rig.saved["tap_threshold"]) == pytest.approx(7900, abs=2)
    assert rig.tap.threshold is None


@pytest.mark.parametrize("error", ["trigger", "gap", "sensor"])
def test_failure_prevents_save_and_releases_sensor(rig, error):
    rig.run(f"{CALIBRATE} TAP=guess")
    rig.run(f"{CALIBRATE} TAP=refine")
    rig.error = error
    with pytest.raises(CommandError):
        rig.run(f"{CALIBRATE} TAP=verify")
    assert len(rig.contacts) == 3 and not rig.saved and rig.clients == 0
    assert rig.tap.last_tap is None
    with pytest.raises(CommandError, match="refine"):
        rig.run(f"{CALIBRATE} TAP=verify")


def test_reject_unsafe_or_unconfigured_tap_before_motion(rig):
    rig.toolhead.position[2] = 0.4
    with pytest.raises(CommandError, match="Start Eddy Tap"):
        rig.run("PROBE METHOD=tap")
    rig.toolhead.position[2] = 4
    rig.tap.threshold = None
    with pytest.raises(CommandError, match="tap_threshold"):
        rig.run("PROBE METHOD=tap HOME=Z")
    rig.trigger.require_support.side_effect = CommandError("legacy MCU")
    with pytest.raises(CommandError, match="legacy MCU"):
        rig.run("PROBE METHOD=tap TAP_THRESHOLD=3000")
    assert not rig.contacts and not rig.home and rig.clients == 0


def test_tap_verify_rejects_excessive_spread(rig):
    rig.run(f"{CALIBRATE} TAP=guess")
    rig.run(f"{CALIBRATE} TAP=refine")
    rig.error = "scatter"
    with pytest.raises(CommandError, match="samples_tolerance"):
        rig.run(f"{CALIBRATE} TAP=verify")
    assert len(rig.contacts) == 4 and not rig.saved and rig.clients == 0


def test_tap_accuracy_lifts_once_per_sample(rig):
    rig.run("PROBE_ACCURACY METHOD=tap SAMPLES=2")
    rig.run("PROBE_ACCURACY METHOD=tap SAMPLES=1")
    assert [p[2] for p in rig.contacts] == pytest.approx([5, 3.78, 3.78])
    assert not rig.home and rig.clients == 0


@pytest.mark.parametrize(
    "options", ["PROBE_SPEED=30", "LIFT_SPEED=20", "SAMPLE_RETRACT_DIST=10000"]
)
def test_tap_rejects_impossible_speed_or_lift_before_descent(rig, options):
    with pytest.raises(CommandError, match="velocity limit|Z travel"):
        rig.run(f"PROBE METHOD=tap {options}")
    assert not rig.contacts and rig.clients == 0


def test_tap_manual_provider_and_calibration_guard(rig):
    with pytest.raises(CommandError, match="PROBE_EDDY_CURRENT_CALIBRATE"):
        rig.run("PROBE_CALIBRATE MANUAL_METHOD=tap")
    rig.run("MANUAL_PROBE MANUAL_METHOD=tap")
    assert len(rig.contacts) == 1 and not rig.saved


def test_tap_is_not_a_mechanical_z_switch(rig):
    with pytest.raises(CommandError, match="Switch calibration"):
        ZCalibrationHelper.load_probe(rig, rig.tap)


def test_twist_compares_coil_against_tap_at_same_physical_points():
    twist = test_axis_twist_compensation
    printer, target, _ = twist._make_probe_setup()
    tap = target.tap_probe = twist.Probe(printer, "target", (0, 0, 0))
    tap.check_options = Mock()
    comp = twist.load(printer)
    comp.manager.cmd_CALIBRATE(printer.command(MANUAL_METHOD="tap"))
    tap.check_options.assert_called_once()
    assert target.measured == tap.measured == comp.calibration.layout.points
    assert comp.mesh_reference_name == "manual"


def test_tap_zero_reference_in_multipoint_probe(rig):
    results = []
    points = [(80, 90), (100, 110)]
    helper = ProbePointsHelper(
        rig.config,
        lambda offsets, positions: results.append((offsets, positions[:])),
        points,
    )
    helper.use_offsets = True
    rig.owner.gcode.register_command("MEASURE", helper.start_probe)
    with pytest.raises(CommandError, match="Start Eddy Tap"):
        rig.run("MEASURE METHOD=tap HORIZONTAL_MOVE_Z=0.4")
    assert rig.toolhead.position[:3] == [100, 100, 5]
    rig.run("MEASURE METHOD=tap HORIZONTAL_MOVE_Z=5")
    offsets, positions = results[0]
    assert offsets == (0, 0, 0)
    assert [tuple(p[:2]) for p in rig.contacts] == points
    assert [p[2] for p in positions] == pytest.approx([-0.145] * 2, abs=0.00005)


def test_tap_offset_does_not_change_coil_height(rig):
    rig.owner.gcode_move.get_status = lambda: {
        "homing_origin": SimpleNamespace(z=-0.02)
    }
    rig.run("Z_OFFSET_APPLY_PROBE METHOD=tap")
    assert rig.saved == {"tap_z_offset": "0.045"}
    assert rig.tap.offset == 0.025


def test_tap_height_sweep_at_physical_nozzle_point(rig):
    rig.run("PROBE_EDDY_CURRENT_CALIBRATE CHIP=coil MANUAL_METHOD=tap")
    assert len(rig.positions) == 101
    assert rig.positions[0] == pytest.approx((100, 74.75, -0.095), abs=0.00005)
    assert rig.saved["calibrate"].strip().startswith("0.050000:")
    assert float(rig.saved["calibration_temp"]) == 20.0


def test_tap_drift_uses_clearance_instead_of_resting_gap(rig):
    def advance(gcmd, threshold):
        rig.temp.sensor.update(len(rig.positions), threshold)
        return False

    rig.temp._wait_for_sample = advance
    rig.run(
        "TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET=24 MANUAL_METHOD=tap"
    )
    assert len(rig.contacts) == 3 and len(rig.positions) == 27
    assert all(p[:2] == [100, 100] and p[2] >= 3 for p in rig.contacts)
    assert len(rig.saved["drift_calibration"].strip().splitlines()) == 9
    assert rig.tap.drift_command is None and not rig.temp.in_calibration


def test_tap_drift_preflights_firmware_before_heating(rig):
    rig.temp.cal_extruder_temp = 150
    rig.trigger.require_support.side_effect = CommandError("legacy MCU")
    with pytest.raises(CommandError, match="legacy MCU"):
        rig.run(
            "TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET=24 MANUAL_METHOD=tap"
        )
    assert rig.toolhead.position[2] == 5.0
    assert not rig.contacts and not rig.temp.in_calibration


def test_tap_drift_heating_cancelled_before_approach(rig):
    rig.temp.cal_extruder_temp = 150.0
    rig.toolhead.get_extruder = lambda: SimpleNamespace(
        get_name=lambda: "extruder"
    )
    heater = Mock()
    heaters = rig.printer.lookup_object("heaters")
    heaters.lookup_heater = lambda name: heater
    heaters.set_temperature = lambda *a, **kw: rig.temp._cancel()
    with pytest.raises(CommandError, match="aborted"):
        rig.run(
            "TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET=24 MANUAL_METHOD=tap"
        )
    heater.set_temp.assert_called_once_with(0.0)
    assert not rig.contacts and not rig.saved and rig.tap.drift_command is None
    assert rig.toolhead.position[2] == rig.temp.cal_extruder_z
