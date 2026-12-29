"""Manual probes use normal selection and pause their caller until ACCEPT."""

import configparser
from types import SimpleNamespace

import pytest

from klippy import pins
from klippy.configfile import ConfigWrapper
from klippy.extras import manual_probe as manual_probe_module
from klippy.extras.manual_probe import ManualProbe
from klippy.extras.probe import PrinterProbe, ProbeList, ProbePointsHelper
from klippy.extras.probe_eddy_current import EddyCalibration
from klippy.extras.temperature_probe import TemperatureProbe
from klippy.gcode import CommandError, GCodeDispatch
from klippy.reactor import Reactor

PROBE_COMMANDS = {
    "PROBE",
    "QUERY_PROBE",
    "PROBE_CALIBRATE",
    "PROBE_ACCURACY",
    "Z_OFFSET_APPLY_PROBE",
}


class Toolhead:
    def __init__(self):
        self.position = [0.0, 0.0, 5.0, 0.0]

    def get_status(self, eventtime):
        return {"homed_axes": "xyz"}

    def get_position(self):
        return self.position[:]

    def manual_move(self, position, speed):
        for axis, value in enumerate(position):
            if value is not None:
                self.position[axis] = value

    def flush_step_generation(self):
        pass

    def get_last_move_time(self):
        return 0.0

    def get_kinematics(self):
        return SimpleNamespace(
            get_steppers=lambda: [],
            calc_position=lambda positions: self.get_position(),
        )


@pytest.fixture
def context(request):
    reactor = Reactor()
    objects = {
        "toolhead": Toolhead(),
        "pins": SimpleNamespace(register_chip=lambda *args: None),
        "gcode_move": SimpleNamespace(),
        "gcode_macro": SimpleNamespace(load_template=lambda *args: None),
    }
    handlers = {}

    def send_event(event):
        for callback in handlers.get(event, []):
            callback()

    printer = SimpleNamespace(
        get_start_args=lambda: {},
        is_shutdown=lambda: False,
        get_reactor=lambda: reactor,
        lookup_object=lambda name, default=None: objects.get(name, default),
        load_object=lambda config, name: objects[name],
        add_object=lambda name, obj: objects.__setitem__(name, obj),
        register_event_handler=lambda event, callback: handlers.setdefault(
            event, []
        ).append(callback),
        send_event=send_event,
        config_error=configparser.Error,
        command_error=CommandError,
        invoke_shutdown=lambda message: pytest.fail(message),
    )
    gcode = GCodeDispatch(printer)
    objects["gcode"] = gcode
    parser = configparser.RawConfigParser()
    parser.read_dict(
        {"manual_probe": {}, "printer": {"kinematics": "cartesian"}}
    )
    config = ConfigWrapper(printer, parser, {}, "manual_probe")
    if getattr(request, "param", None) == "legacy_before":
        for name in PROBE_COMMANDS:
            gcode.register_command(name, lambda command: None)
    manual = ManualProbe(config)
    objects["manual_probe"] = manual
    gcode._handle_ready()
    try:
        yield printer, config, manual, gcode, reactor
    finally:
        reactor.finalize()


@pytest.mark.parametrize(
    "default, register_commands", [(False, True), (True, True), (True, False)]
)
def test_manual_fallback_respects_explicit_hardware_default(
    context, default, register_commands
):
    printer, config, manual, gcode, reactor = context
    probe_list = ProbeList.get_list(printer)
    wrapped = probe_list.get_probe("manual")
    assert not PROBE_COMMANDS & gcode.ready_gcode_handlers.keys()
    assert isinstance(wrapped, PrinterProbe)
    assert wrapped.mcu_probe is manual
    assert wrapped.sample_count == 1 and wrapped.get_offsets() == (0, 0, 0)
    with pytest.raises(CommandError, match="no endstop state"):
        wrapped.mcu_probe.query_endstop(0.0)
    with pytest.raises(pins.error, match="virtual endstop"):
        wrapped.setup_pin(
            "endstop",
            {"pin": "z_virtual_endstop", "invert": False, "pullup": False},
        )
    assert probe_list.get_default_probe() is None
    hardware = PrinterProbe(
        config,
        SimpleNamespace(),
        default_z_offset=0.0,
        probe_name="hardware",
        register_as_probe=default,
        register_commands=register_commands,
    )
    printer.send_event("klippy:connect")
    assert probe_list.get_default_probe() is (hardware if default else wrapped)
    assert wrapped.is_default_probe == (not default)
    if register_commands:
        for name in PROBE_COMMANDS:
            key, handlers = gcode.mux_commands[name]
            assert key == "PROBE"
            assert set(handlers) == (
                {"hardware", None} if default else {"hardware"}
            )
    else:
        assert not PROBE_COMMANDS & gcode.ready_gcode_handlers.keys()
    assert probe_list.get_config_probe(config) is (
        hardware if default else wrapped
    )
    unselected = gcode.create_gcode_command("PROBE", "PROBE", {})
    assert probe_list.get_command_probe(unselected) is (
        hardware if default else wrapped
    )
    assert (
        probe_list.get_command_probe(unselected, default_probe_name="manual")
        is wrapped
    )
    named = gcode.create_gcode_command("PROBE", "PROBE", {"PROBE": "hardware"})
    assert (
        probe_list.get_command_probe(named, default_probe_name="manual")
        is hardware
    )
    command = gcode.create_gcode_command("PROBE", "PROBE", {"METHOD": "manual"})
    assert probe_list.get_command_probe(command) is wrapped
    command = gcode.create_gcode_command("PROBE", "PROBE", {"PROBE": "manual"})
    assert probe_list.get_command_probe(command) is wrapped


@pytest.mark.parametrize(
    "context", ["legacy_before", "legacy_after"], indirect=True
)
def test_manual_probe_preserves_external_commands(context):
    printer, _, manual, gcode, _ = context
    for name in PROBE_COMMANDS:
        if name not in gcode.ready_gcode_handlers:
            gcode.register_command(name, lambda command: None)
    handlers = {
        name: gcode.ready_gcode_handlers[name] for name in PROBE_COMMANDS
    }

    printer.send_event("klippy:connect")

    assert ProbeList.get_list(printer).get_default_probe() is manual.probe
    for name, handler in handlers.items():
        assert gcode.ready_gcode_handlers[name] is handler
        assert name not in gcode.mux_commands
        gcode.run_script(name)
    assert not manual.get_status(0.0)["is_active"]


def run_interactive(context, script, action):
    printer, config, manual, gcode, reactor = context
    finished = []
    errors = []

    def begin(eventtime):
        try:
            gcode.run_script(script)
        except CommandError as error:
            errors.append(str(error))
        finally:
            finished.append(True)
            reactor.end()

    def interact(eventtime):
        if manual.get_status(eventtime)["is_active"]:
            action()
        return eventtime + 0.001

    def stop(eventtime):
        reactor.end()
        return reactor.NEVER

    reactor.register_callback(begin)
    interaction = reactor.register_timer(interact, reactor.NOW)
    watchdog = reactor.register_timer(stop, reactor.monotonic() + 1)
    try:
        reactor.run()
    finally:
        reactor.unregister_timer(interaction)
        reactor.unregister_timer(watchdog)
    assert finished, "manual probe did not return after user input"
    assert not manual.status["is_active"]
    assert manual._helper is None
    assert not gcode.get_mutex().test()
    return errors


def test_probe_points_waits_at_each_point_and_then_resumes_the_macro(context):
    printer, config, manual, gcode, reactor = context
    printer.send_event("klippy:connect")
    assert not PROBE_COMMANDS & gcode.ready_gcode_handlers.keys()
    results = []
    events = []
    accepted = []
    points = [(20, 20), (40, 20)]
    helper = ProbePointsHelper(
        config, lambda offsets, positions: results.append(positions[:]), points
    )
    gcode.register_command("MEASURE", helper.start_probe)
    gcode.register_command("AFTER", lambda command: events.append("after"))
    gcode.register_command(
        "MACRO",
        lambda command: command.run_script("MEASURE METHOD=manual\nAFTER"),
    )

    def accept():
        assert not events and not results
        assert not gcode.get_mutex().test()
        accepted.append(True)
        delta = 1.0 - printer.lookup_object("toolhead").get_position()[2]
        gcode.run_script("TESTZ Z=%s\nACCEPT" % delta)

    assert not run_interactive(context, "MACRO", accept)
    assert results == [[[20, 20, 1.0], [40, 20, 1.0]]]
    assert events == ["after"]
    assert len(accepted) == 2
    assert helper._active_retry_session is None


def test_shutdown_wakes_manual_waiter_and_stops_followup_commands(context):
    printer, config, manual, gcode, reactor = context
    events = []
    gcode.register_command("AFTER", lambda command: events.append("after"))

    def abort():
        printer.send_event("klippy:shutdown")

    assert run_interactive(context, "MANUAL_PROBE\nAFTER", abort) == [
        "Manual probe aborted"
    ]
    assert not events
    assert (
        not {"ACCEPT", "NEXT", "ABORT", "TESTZ"}
        & gcode.ready_gcode_handlers.keys()
    )


def test_invalid_lock_context_cleans_up_the_manual_helper(context):
    printer, config, manual, gcode, reactor = context
    command = gcode.create_gcode_command("MANUAL_PROBE", "MANUAL_PROBE", {})
    with gcode.get_mutex():
        with pytest.raises(CommandError, match="dispatched handler"):
            manual.run_probe(command)
    assert manual._helper is None
    assert not manual.status["is_active"]
    assert (
        not {"ACCEPT", "NEXT", "ABORT", "TESTZ"}
        & gcode.ready_gcode_handlers.keys()
    )


@pytest.mark.parametrize("finish", [None, "ABORT", "ACCEPT"])
def test_new_manual_probe_rejected_until_previous_call_returns(
    context, monkeypatch, finish
):
    printer, config, manual, gcode, reactor = context
    printer.send_event("klippy:connect")

    events = []
    gcode.register_command("AFTER", lambda command: events.append("after"))

    wrapped = ProbeList.get_list(printer).get_probe("manual")
    gcode.register_command("DIRECT_PROBE", wrapped.run_probe)

    def attempt_new_probe():
        helper = manual._helper
        if finish is not None:
            gcode.run_script("TESTZ Z=-1\n" + finish)
        count = wrapped.multi_probe_count
        with monkeypatch.context() as patch:
            patch.setattr(
                manual_probe_module,
                "ManualProbeHelper",
                lambda *args, **kwargs: pytest.fail(
                    "constructed overlapping helper"
                ),
            )
            with pytest.raises(
                CommandError, match="Already in a manual Z probe"
            ):
                gcode.run_script("DIRECT_PROBE")
            assert wrapped.multi_probe_count == count
        assert manual._helper is helper

    errors = run_interactive(context, "MANUAL_PROBE\nAFTER", attempt_new_probe)
    assert wrapped.multi_probe_count == 0
    assert errors == ([] if finish == "ACCEPT" else ["Manual probe aborted"])
    assert events == (["after"] if finish == "ACCEPT" else [])
    events.clear()
    assert not run_interactive(
        context,
        "MANUAL_PROBE\nAFTER",
        lambda: gcode.run_script("TESTZ Z=-1\nACCEPT"),
    )

    assert events == ["after"]


@pytest.mark.parametrize("accept_first", [False, True])
def test_probe_points_cancel_stops_the_selected_probe(context, accept_first):
    printer, config, manual, gcode, reactor = context
    completion = reactor.completion()
    helper = ProbePointsHelper(
        config, default_points=[(20, 20)], completion=completion
    )
    gcode.register_command("MEASURE", helper.start_probe)

    def cancel():
        if accept_first:
            gcode.run_script("TESTZ Z=-1\nACCEPT")
        state = helper._active_retry_session
        with pytest.raises(CommandError, match="Already in a manual Z probe"):
            gcode.run_script("MEASURE METHOD=manual")
        assert helper._active_retry_session is state
        assert not completion.test()
        helper.cancel()
        assert not completion.test()
        assert helper._active_retry_session is not None

    assert run_interactive(context, "MEASURE METHOD=manual", cancel) == [
        "Probing cancelled" if accept_first else "Manual probe aborted"
    ]
    assert completion.test() and completion.wait() is None
    assert helper._active_retry_session is None


@pytest.mark.parametrize("kind", ["endstop", "eddy"])
def test_calibration_selects_manual_by_default_and_normalizes_reference(
    context, kind
):
    printer, config, manual, gcode, reactor = context
    probe_list = ProbeList.get_list(printer)
    hardware = SimpleNamespace(
        probe_name="hardware",
        is_default_probe=True,
        run_probe=lambda command: [10.0, 20.0, 2.5],
        get_offsets=lambda: (3.0, -2.0, 0.5),
    )
    probe_list.probes["hardware"] = hardware
    probe_list.default_probe = ("hardware", hardware)
    results = []
    if kind == "endstop":
        manual.z_position_endstop = 0.0
        printer.add_object(
            "configfile",
            SimpleNamespace(set=lambda *args: results.append(args)),
        )
        handler = manual.cmd_Z_ENDSTOP_CALIBRATE
    else:
        eddy = EddyCalibration(config.getsection("probe_eddy_current eddy"))
        eddy.post_manual_probe = results.append
        handler = eddy.cmd_EDDY_CALIBRATE
    gcode.register_command("CALIBRATE_TEST", handler)
    assert not run_interactive(
        context,
        "CALIBRATE_TEST",
        lambda: gcode.run_script("TESTZ Z=-4\nACCEPT"),
    )
    gcode.run_script("CALIBRATE_TEST PROBE=hardware")
    if kind == "endstop":
        assert results == [
            ("stepper_z", "position_endstop", "-1.000"),
            ("stepper_z", "position_endstop", "-2.000"),
        ]
    else:
        assert results == [[0.0, 0.0, 1.0], [13.0, 18.0, 2.0]]


def test_invalid_manual_xy_closes_sessions(context):
    printer, _, manual, gcode, _ = context
    toolhead = printer.lookup_object("toolhead")
    wrapped = ProbeList.get_list(printer).get_probe("manual")
    for axis in (0, 1):
        # Remain in the old retry cache's quantization bucket.
        requested = toolhead.get_position()
        requested[axis] += 0.01
        toolhead.manual_move(requested, 5.0)

        def move_then_accept():
            assert toolhead.get_position()[:2] == requested[:2]
            gcode.run_script("TESTZ Z=-1")
            changed = toolhead.get_position()
            changed[axis] += 0.01
            toolhead.manual_move(changed, 5.0)
            gcode.run_script("ACCEPT")

        assert run_interactive(context, "MANUAL_PROBE", move_then_accept) == [
            "Manual probe aborted"
        ]
        assert wrapped.multi_probe_count == 0


def test_probe_calibration_uses_registered_reference_probe(context):
    printer, config, _, gcode, _ = context
    saved = []
    printer.add_object(
        "configfile", SimpleNamespace(set=lambda *args: saved.append(args))
    )
    probe_list = ProbeList.get_list(printer)
    toolhead = printer.lookup_object("toolhead")
    toolhead.position[:] = [100.0, 50.0, 10.0, 0.0]
    position = toolhead.position
    contacts = []
    target_offsets = (10.0, 5.0, 2.0)
    reference_offsets = (20.0, -3.0, 0.25)

    def run_probe(offsets):
        x, y = position[0] + offsets[0], position[1] + offsets[1]
        contacts.append((x, y))
        position[2] = 0.01 * x + 0.02 * y + offsets[2]
        return position[:3]

    reference = SimpleNamespace(
        probe_name="touch_reference",
        is_default_probe=False,
        get_offsets=lambda: reference_offsets,
        run_probe=lambda command: run_probe(reference_offsets),
    )
    probe_list.add_probe_object(reference, config)
    target = PrinterProbe.__new__(PrinterProbe)
    target.printer, target.gcode, target.name = printer, gcode, "probe target"
    target.lift_speed = target.speed = 5.0
    target.x_offset, target.y_offset, target.z_offset = target_offsets
    target.run_probe = lambda command: run_probe(target_offsets)
    target._move = toolhead.manual_move

    gcode.register_command("CALIBRATE_TEST", target.cmd_PROBE_CALIBRATE)
    gcode.run_script("CALIBRATE_TEST REFERENCE_PROBE=touch_reference")
    assert contacts == [(110.0, 55.0), (110.0, 55.0)]
    assert saved == [("probe target", "z_offset", "2.000")]


@pytest.fixture
def thermal_eddy(context):
    printer, config, _, _, _ = context
    toolhead = printer.lookup_object("toolhead")
    toolhead.position[:] = [100.0, 100.0, 5.0, 0.0]
    saved = {}
    printer.add_object(
        "configfile",
        SimpleNamespace(
            set=lambda section, key, value: saved.update({key: value})
        ),
    )
    adc = SimpleNamespace(
        setup_minmax=lambda *args: None,
        setup_callback=lambda cb: setattr(adc, "update", cb),
    )
    heaters = SimpleNamespace(
        setup_sensor=lambda config: adc, register_sensor=lambda *args: None
    )
    printer.add_object("heaters", heaters)
    config.fileconfig.read_dict(
        {
            "probe_eddy_current coil": {
                "calibrate": "0.05:3300000,1:3200000,5:3000000"
            },
            "temperature_probe coil": {"calibration_temp": "20"},
        }
    )
    cal = EddyCalibration(config.getsection("probe_eddy_current coil"))
    cal.pprobe = SimpleNamespace(
        get_offsets=lambda: (0.0, 25.25, 2.5), speed=5.0, lift_speed=10.0
    )
    eddy = SimpleNamespace(
        calibration=cal,
        register_drift_compensation=cal.register_drift_compensation,
        add_client=lambda cb: setattr(eddy, "sample", cb),
    )
    printer.add_object(cal.name, eddy)
    sensor = TemperatureProbe(config.getsection("temperature_probe coil"))
    adc.update(0.0, 20.0)
    # Emit one raw frequency inside each real measurement window.
    clock = 0.0
    positions = []

    def dwell(seconds):
        nonlocal clock
        if seconds == 0.2:
            x, y, z = toolhead.get_position()[:3]
            positions.append((x, y, z))
            freq = 3300000 - 40000 * z + 50 * sensor.last_temp
            eddy.sample({"data": [(clock + 0.1, freq, 0.0)]})
        clock += seconds

    toolhead.dwell = dwell
    toolhead.wait_moves = lambda: None
    toolhead.get_last_move_time = lambda: clock
    return sensor, positions, saved


def test_eddy_reference_temperature_is_pending_until_reload(
    context, thermal_eddy
):
    _, _, _, gcode, _ = context
    sensor, positions, saved = thermal_eddy
    sensor.sensor.update(2.0, 24.0)
    errors = run_interactive(
        context,
        "PROBE_EDDY_CURRENT_CALIBRATE CHIP=coil PROBE=manual",
        lambda: gcode.run_script("TESTZ Z=-5\nACCEPT"),
    )
    assert not errors
    assert len(positions) == 101
    assert float(saved["calibration_temp"]) == 24.0
    assert sensor.cal_helper.cal_temp == 20.0
    assert saved["calibrate"].strip().startswith("0.050000:")


def test_eddy_failed_height_sweep_leaves_reference_alone(context, thermal_eddy):
    printer, _, _, gcode, _ = context
    sensor, _, saved = thermal_eddy
    printer.lookup_object("toolhead").dwell = lambda seconds: None
    errors = run_interactive(
        context,
        "PROBE_EDDY_CURRENT_CALIBRATE CHIP=coil",
        lambda: gcode.run_script("TESTZ Z=-5\nACCEPT"),
    )
    assert "incomplete sensor data" in errors[0]
    assert not sensor.eddy.sample({"data": []})
    assert not saved


def test_eddy_drift_requires_fresh_coil_temperature(context, thermal_eddy):
    _, _, _, gcode, _ = context
    sensor, positions, saved = thermal_eddy
    sensor.sensor.update(1.0, 22.0)
    assert sensor.get_status()["temperature"] == 21.0
    sensor.last_update -= 10.0
    with pytest.raises(CommandError, match="temperature"):
        gcode.run_script("TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET=30")
    assert not positions and not saved and not sensor.in_calibration


def test_eddy_heating_interruption(context, thermal_eddy):
    printer, _, _, gcode, _ = context
    sensor, positions, saved = thermal_eddy
    sensor.cal_extruder_temp = 150.0
    toolhead = printer.lookup_object("toolhead")
    toolhead.get_extruder = lambda: SimpleNamespace(get_name=lambda: "extruder")
    targets = []

    def interrupt(heater, temp, wait, gcmd):
        assert wait and toolhead.position[2] == sensor.cal_extruder_z
        heater.set_temp(temp)
        raise CommandError("Interrupted")

    heaters = printer.lookup_object("heaters")
    heaters.lookup_heater = lambda name: SimpleNamespace(
        check_not_calibrating=lambda: None, set_temp=targets.append
    )
    heaters.set_temperature = interrupt
    with pytest.raises(CommandError, match="Interrupted"):
        gcode.run_script("TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET=30")
    assert targets == [150.0, 0.0]
    assert not positions and not saved and not sensor.in_calibration


@pytest.mark.parametrize("finish_early", [False, True])
def test_eddy_drift_manual_references(context, thermal_eddy, finish_early):
    printer, _, _, gcode, reactor = context
    sensor, positions, saved = thermal_eddy
    toolhead = printer.lookup_object("toolhead")

    def advance(eventtime):
        assert "TEMPERATURE_PROBE_NEXT" in gcode.ready_gcode_handlers
        count = len(positions) // 9
        if count == 3:
            gcode.run_script("TEMPERATURE_PROBE_COMPLETE")
        else:
            # The last step is shorter because we overshoot the first.
            sensor.sensor.update(count * 2.0, 22.5 if count == 1 else 24.0)
            if finish_early:
                gcode.run_script("TEMPERATURE_PROBE_NEXT")

    def accept():
        assert sensor.get_status()["in_calibration"]
        assert toolhead.position[:2] == [100.0, 100.0]
        gcode.run_script(f"TESTZ Z=-{toolhead.position[2]}\nACCEPT")
        if len(positions) < 18 or finish_early:
            reactor.register_callback(advance)

    target = 32 if finish_early else 24
    errors = run_interactive(
        context,
        f"TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET={target}",
        accept,
    )
    assert not errors
    assert len(positions) == 27
    for i, pos in enumerate(positions):
        assert pos == pytest.approx((100.0, 74.75, 0.05 + 0.5 * (i % 9)))
    assert len(saved["drift_calibration"].strip().splitlines()) == 9
    assert saved["drift_calibration_min_temp"] == 20.0
    assert not sensor.get_status()["in_calibration"]
    assert not sensor.get_status()["compensation_enabled"]
    assert "TEMPERATURE_PROBE_NEXT" not in gcode.ready_gcode_handlers


@pytest.mark.parametrize("when", ["manual", "idle", "waiting", "lost_home"])
def test_eddy_drift_aborts_cleanly(context, thermal_eddy, when):
    printer, _, _, gcode, reactor = context
    sensor, positions, saved = thermal_eddy
    sensor.cal_bed_temp = 85.0
    targets = []
    heaters = printer.lookup_object("heaters")
    heaters.lookup_heater = lambda name: SimpleNamespace(
        check_not_calibrating=lambda: None, set_temp=targets.append
    )
    heaters.set_temperature = lambda heater, temp, **kwargs: targets.append(
        temp
    )

    def stop(eventtime):
        if when == "lost_home":
            printer.lookup_object("toolhead").get_status = lambda t: {
                "homed_axes": ""
            }
            gcode.run_script("TEMPERATURE_PROBE_NEXT")
        else:
            gcode.run_script("ABORT")

    def interact():
        if when == "manual":
            gcode.run_script("ABORT")
        elif when == "idle":
            printer.send_event("idle_timeout:idle")
        else:
            gcode.run_script("TESTZ Z=-5\nACCEPT")
            reactor.register_callback(stop)

    errors = run_interactive(
        context, "TEMPERATURE_PROBE_CALIBRATE PROBE=coil TARGET=30", interact
    )
    assert len(errors) == 1
    assert ("homed" if when == "lost_home" else "aborted") in errors[0]
    assert len(positions) == (0 if when in ("manual", "idle") else 9)
    assert targets == ([] if when in ("manual", "idle") else [85.0, 0.0])
    assert not saved
    assert not sensor.in_calibration
    for name in (
        "ACCEPT",
        "ABORT",
        "TEMPERATURE_PROBE_COMPLETE",
        "TEMPERATURE_PROBE_NEXT",
    ):
        assert name not in gcode.ready_gcode_handlers
