# Nozzle contact probing with an eddy current sensor
#
# Copyright (C) 2021-2026 Kevin O'Connor <kevin@koconnor.net>
# Adapted from Klipper probe_eddy_current.py, 57330fa0a5b9e7d8ea73984a616f0a9f91470476.
# This file may be distributed under the terms of the GNU GPLv3 license.
import math
from collections import deque

from . import probe
from .eddy_tap_fit import TapFitError, analyze_pullback
from .temperature_probe import Polynomial2d


class EddyTap(probe.PrinterProbe):
    """A nozzle measurement method, not a second registered Z endstop."""

    # Klipper's tap defaults are independent of the contactless probe.
    speed = lift_speed = 5.0
    sample_count = 1
    sample_retract_dist = 4.0
    samples_tolerance = 0.1
    samples_retries = 0
    samples_result = "average"
    x_offset = y_offset = z_offset = 0.0

    def __init__(self, config, owner, sensor, dispatch):
        self.tap_probe = self
        self.printer = owner.printer
        self.gcode = owner.gcode
        self.name = owner.name
        self.probe_name = owner.probe_name
        self.z_position = owner.z_position
        self.retry_policy_factory = owner.retry_policy_factory
        self.retry_speed = owner.retry_speed
        self.sensor = sensor
        self.mcu_probe = sensor.setup_tap(dispatch)
        self.threshold = config.getfloat("tap_threshold", None, above=0.0)
        self.offset = config.getfloat("tap_z_offset", 0.0)
        if not math.isfinite(self.offset) or (
            self.threshold is not None and not math.isfinite(self.threshold)
        ):
            raise config.error("Invalid Eddy Tap parameter")
        self.last_tap = None
        self.drift_command = None
        self.calibration = owner.mcu_probe._calibration
        self.refined = None
        for key in (
            [self.probe_name, None]
            if owner.is_default_probe
            else [self.probe_name]
        ):
            self.gcode.register_mux_command(
                "PROBE_EDDY_CURRENT_TAP_CALIBRATE",
                "CHIP",
                key,
                self.cmd_TAP_CALIBRATE,
                desc="Calibrate Eddy Tap threshold",
            )

    def check_options(self, gcmd):
        self.mcu_probe.require_support()
        threshold = gcmd.get_float("TAP_THRESHOLD", self.threshold, above=0.0)
        if threshold is None:
            raise gcmd.error(
                "Eddy Tap not configured. Calibrate tap_threshold first"
            )
        speed = gcmd.get_float("PROBE_SPEED", self.speed, above=0.0)
        lift_speed = self.get_lift_speed(gcmd)
        distance = gcmd.get_float(
            "SAMPLE_RETRACT_DIST", self.sample_retract_dist, above=0.0
        )
        if lift_speed < 2.5 or distance < 0.35:
            raise gcmd.error("Insufficient Eddy Tap lift speed or distance")
        # A clipped descent would use a threshold for a faster approach.
        toolhead = self.printer.lookup_object("toolhead")
        limit, _ = toolhead.get_max_velocity()
        limit = min(
            limit, getattr(toolhead.get_kinematics(), "max_z_velocity", limit)
        )
        if max(speed, lift_speed) > limit:
            raise gcmd.error("Eddy Tap speed exceeds the Z velocity limit")
        if self.z_position >= 0.0:
            raise gcmd.error("Eddy Tap requires a Z minimum below the bed")
        comp = self.calibration.drift_comp
        if (
            comp is not None
            and comp.calibration_samples is not None
            and self.drift_command is not gcmd
        ):
            raise gcmd.error("Probe drift calibration in progress")
        self.mcu_probe.prepare(speed, threshold)
        return threshold, lift_speed, distance

    @staticmethod
    def check_start(gcmd, z):
        if not 3.0 <= z <= 20.0:
            raise gcmd.error("Start Eddy Tap between Z=3 and Z=20")

    def multi_probe_begin(self, context):
        # Reject unsupported firmware and invalid options before point moves.
        self.check_options(context.gcmd)

    def multi_probe_end(self, context):
        pass

    def _retract(self, gcmd):
        # The lift is part of every measurement, including the last one.
        pass

    def _probe(self, speed, gcmd):
        # This is nozzle contact. Never apply the coil's XY or twist correction.
        self.last_tap = None
        threshold, lift_speed, distance = self.check_options(gcmd)
        toolhead = self.printer.lookup_object("toolhead")
        now = self.printer.get_reactor().monotonic()
        status = toolhead.get_status(now)
        if not all(axis in status["homed_axes"] for axis in "xyz"):
            raise gcmd.error("Home XYZ before Eddy Tap")
        pos = toolhead.get_position()
        self.check_start(gcmd, pos[2])
        if pos[2] + distance > status["axis_maximum"][2]:
            raise gcmd.error("Insufficient Z travel for Eddy Tap retract")
        pos[2] = self.z_position
        samples = deque(maxlen=self.sensor.get_tap_sample_rate())
        errors = False

        def collect(msg):
            nonlocal errors
            if msg["errors"] or msg["overflows"]:
                errors = True
            samples.extend(msg["data"])
            return True

        def await_data(until):
            mcu = self.sensor.get_mcu()
            now = self.printer.get_reactor().monotonic()
            deadline = now + 1.0
            if until is not None:
                deadline += max(0.0, until - mcu.estimated_print_time(now))

            def waiting(eventtime):
                if errors:
                    raise gcmd.error("Eddy Tap sensor error or overflow")
                if samples and (until is None or samples[-1][0] >= until):
                    return False
                if eventtime > deadline:
                    raise gcmd.error("Eddy Tap sensor outage")
                return True

            gcmd.wait_while(waiting, interval=0.010)

        cancel = self.sensor.add_tap_client(collect)
        try:
            await_data(None)
            homing = self.printer.lookup_object("homing")
            homing.probing_move(self.mcu_probe, pos, speed, gcmd)
            halt = toolhead.get_position()
            lift_time = toolhead.get_last_move_time()
            toolhead.manual_move([None, None, halt[2] + distance], lift_speed)
            toolhead.get_last_move_time()
            start, end = lift_time - 0.010, lift_time + 0.150
            await_data(end)
        finally:
            cancel()

        kin = toolhead.get_kinematics()
        steppers = kin.get_steppers()
        data = []
        for time, freq, _ in samples:
            if start <= time <= end:
                spos = {
                    s.get_name(): s.mcu_to_commanded_position(
                        s.get_past_mcu_position(time)
                    )
                    for s in steppers
                }
                data.append((time, kin.calc_position(spos)[2], freq))
        min_z = data[0][1] if data else halt[2]
        try:
            fit = analyze_pullback(
                data,
                min_z,
                lift_speed,
                self.sensor.get_tap_sample_rate(),
                threshold,
                start_time=start,
                end_time=end,
            )
        except TapFitError as exc:
            if exc.coeffs is not None:
                self.last_tap = (False, exc.coeffs[0] - min_z, exc.coeffs)
            raise gcmd.error(str(exc)) from exc
        self.last_tap = (True, fit[0] - min_z, fit)
        z = fit[0] - self.offset
        gcmd.respond_info(f"tap at {halt[0]:.3f},{halt[1]:.3f} is z={z:.6f}")
        return [halt[0], halt[1], z], True

    def _save(self, gcmd, key, value):
        configfile = self.printer.lookup_object("configfile")
        configfile.set(self.name, key, f"{value:.3f}")
        gcmd.respond_info(
            f"{self.name}: {key}: {value:.3f}\n"
            "Run SAVE_CONFIG to update the printer config and restart."
        )

    def apply_offset(self, gcmd, offset):
        if not offset:
            gcmd.respond_info("Nothing to do: Z Offset is 0")
            return
        self._save(gcmd, "tap_z_offset", self.offset - offset)

    def _calibration_fit(self):
        pairs = zip(self.calibration.cal_zpos, self.calibration.cal_freqs)
        points = [(z, f) for z, f in pairs if z <= 0.750]
        if len(points) >= 3 and all(
            math.isfinite(x) for p in points for x in p
        ):
            return Polynomial2d.fit(points)

    def _report(self, gcmd):
        curve = self._calibration_fit()
        if curve is None:
            gcmd.respond_info("Main calibration data not available.")
        else:
            gcmd.respond_info(
                f"Calibration: f={curve.a:.3f} s={curve.b:.3f} q={curve.c:.3f}"
            )
        if self.last_tap is None:
            gcmd.respond_info("Run tap probe for last tap analysis.")
            return
        ok, dist, (z, freq, depress, slope, q) = self.last_tap
        gcmd.respond_info(
            f"Last tap: z={z:.6f} f={freq:.3f} s={slope:.3f} q={q:.3f}\n"
            f"  depress_dist={dist:.6f} depress_slope={depress:.3f}\n"
            f"  contact_slope_delta={depress - slope:.3f}"
        )
        if not ok:
            gcmd.respond_info("Warning! Last tap did not succeed.")

    def _try_tap(self, gcmd, threshold, count=1):
        params = dict(gcmd.get_command_parameters())
        params.update(
            METHOD="tap",
            TAP_THRESHOLD=f"{threshold:.3f}",
            SAMPLES=str(count),
            SAMPLES_TOLERANCE_RETRIES="0",
        )
        test = gcmd.create_subcommand("PROBE", "PROBE", params)
        gcmd.respond_info(
            f"Tap probing with TAP_THRESHOLD={threshold:.3f} SAMPLES={count}"
        )
        result = self.run_probe(test)
        gcmd.respond_info(f"Tap probing reports z={result[2]:.6f}")

    def cmd_TAP_CALIBRATE(self, gcmd):
        stage = gcmd.get("TAP", "").lower()
        if not stage:
            return self._report(gcmd)
        if stage == "guess":
            self.refined = self.last_tap = None
            curve = self._calibration_fit()
            if curve is None or curve.b >= 0.0:
                raise gcmd.error(
                    "Run PROBE_EDDY_CURRENT_CALIBRATE and SAVE_CONFIG first"
                )
            self._try_tap(gcmd, -0.15 * curve.b)
        elif stage == "refine":
            self.refined = None
            if not self.last_tap or not self.last_tap[0]:
                raise gcmd.error("Must complete valid tap probe first")
            _, _, depress, slope, _ = self.last_tap[2]
            delta = depress - slope
            gcmd.respond_info(
                f"TAP_THRESHOLD tests should remain below {0.90 * delta:.3f}"
            )
            self._try_tap(gcmd, 0.20 * delta)
            self.refined = 0.20 * delta
        elif stage == "verify":
            if self.refined is None:
                raise gcmd.error("Must complete valid refine step first")
            threshold, self.refined = self.refined, None
            self._try_tap(gcmd, threshold, 5)
            self._save(gcmd, "tap_threshold", threshold)
        else:
            raise gcmd.error("Expected TAP=guess, refine or verify")
