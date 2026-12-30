# Probe temperature sensor and drift calibration
#
# Copyright (C) 2024 Eric Callahan <arksine.code@gmail.com>
# Adapted from Klipper's klippy/extras/temperature_probe.py for Kalico.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import math

import numpy as np

from .heaters import QUELL_STALE_TIME
from .probe import get_tap_probe
from .temperature_sensor import PrinterSensorGeneric

DRIFT_SAMPLE_COUNT = 9


class Polynomial2d:
    def __init__(self, a, b, c):
        self.a = a
        self.b = b
        self.c = c

    def __call__(self, xval):
        return self.c * xval * xval + self.b * xval + self.a

    def __str__(self):
        return f"{self.a}, {self.b}, {self.c}"

    @classmethod
    def fit(cls, coords):
        matrix = [[1.0, x, x * x] for x, y in coords]
        try:
            coefs, _, rank, _ = np.linalg.lstsq(
                matrix, [y for x, y in coords], rcond=None
            )
        except np.linalg.LinAlgError:
            return None
        if rank != 3 or not np.isfinite(coefs).all():
            return None
        return cls(*coefs)


class EddyDriftCompensation:
    def __init__(self, config, sensor):
        self.printer = config.get_printer()
        self.temp_sensor = sensor
        self.name = config.get_name()
        self.cal_temp = config.getfloat("calibration_temp", 0.0)
        self.max_valid_temp = config.getfloat("max_validation_temp", 60.0)
        self.dc_min_temp = config.getfloat("drift_calibration_min_temp", 0.0)
        temps = (self.cal_temp, self.dc_min_temp, self.max_valid_temp)
        if not all(map(math.isfinite, temps)) or self.cal_temp < 0:
            raise config.error("Invalid drift calibration temperature")
        self.calibration_samples = None
        self.drift_calibration = None
        dc = config.getlists(
            "drift_calibration", None, seps=(",", "\n"), parser=float
        )
        if dc is not None:
            if len(dc) != DRIFT_SAMPLE_COUNT or any(
                len(row) != 3 or not all(map(math.isfinite, row)) for row in dc
            ):
                raise config.error(
                    "Expected nine drift polynomials with three coefficients each"
                )
            self.drift_calibration = [Polynomial2d(*row) for row in dc]
            self._check_calibration(
                self.drift_calibration,
                self.dc_min_temp,
                self.max_valid_temp,
                config.error,
            )
        self.enabled = dc is not None and self.cal_temp >= 1e-6

    def is_enabled(self):
        return self.enabled

    def set_enabled(self, gcmd):
        enabled = gcmd.get_int("ENABLE", minval=0, maxval=1)
        if enabled:
            if self.drift_calibration is None:
                raise gcmd.error(
                    "No drift calibration configured, cannot enable "
                    "temperature drift compensation"
                )
            if self.cal_temp < 1e-6:
                raise gcmd.error(
                    "Z Calibration temperature not configured, cannot enable "
                    "temperature drift compensation"
                )
        self.enabled = bool(enabled)

    def note_z_calibration_finish(self, start_temp):
        # The loaded height curve keeps its original reference until restart.
        temp = (start_temp + self.get_temperature()) / 2.0
        self.printer.lookup_object("configfile").set(
            self.name, "calibration_temp", f"{temp:.6f}"
        )
        self.printer.lookup_object("gcode").respond_info(
            f"{self.name}: Z calibration temperature {temp:.2f} C"
        )

    def start_calibration(self):
        self.was_enabled = self.enabled
        self.enabled = False
        self.calibration_samples = [[] for _ in range(DRIFT_SAMPLE_COUNT)]

    def finish_calibration(self, success):
        self.enabled = self.was_enabled
        cal_samples = self.calibration_samples
        self.calibration_samples = None
        if not success:
            return
        gcode = self.printer.lookup_object("gcode")
        if len(cal_samples[0]) < 3:
            raise gcode.error(
                "Drift calibration requires at least three samples"
            )
        temps = [temp for temp, freq in cal_samples[0]]
        polynomials = []
        for i, coords in enumerate(cal_samples):
            poly = Polynomial2d.fit(coords)
            if poly is None:
                raise gcode.error(
                    f"Unable to fit drift polynomial at Z={0.05 + i * 0.5:.2f}"
                )
            polynomials.append(poly)
        self._check_calibration(
            polynomials,
            min(temps),
            max(self.max_valid_temp, max(temps)),
            gcode.error,
        )
        configfile = self.printer.lookup_object("configfile")
        configfile.set(
            self.name,
            "drift_calibration",
            "\n" + "\n".join(map(str, polynomials)),
        )
        configfile.set(self.name, "drift_calibration_min_temp", min(temps))
        gcode.respond_info(
            f"{self.name}: fitted nine drift curves from "
            f"{min(temps):.2f} to {max(temps):.2f} C. "
            "Run SAVE_CONFIG to save and restart."
        )

    def _check_calibration(self, curves, start, end, error):
        if self.cal_temp:
            start = min(start, self.cal_temp)
            end = max(end, self.cal_temp)
        if end <= start:
            raise error("Invalid drift calibration temperature range")
        # A quadratic gap can reach its minimum between integer temperatures.
        for high, low in zip(
            curves, curves[1:] + [Polynomial2d(0.0, 0.0, 0.0)]
        ):
            c = high.c - low.c
            temps = [start, end]
            if c > 0.0:
                vertex = (low.b - high.b) / (2.0 * c)
                if start < vertex < end:
                    temps.append(vertex)
            for temp in temps:
                gap = high(temp) - low(temp)
                if not math.isfinite(gap) or gap <= 0.0:
                    raise error(
                        f"{self.name}: invalid drift calibration at {temp:.2f} C"
                    )

    def adjust_freq(self, freq, origin_temp=None):
        # Adjusts frequency from current temperature toward
        # destination temperature
        if not self.enabled:
            return freq
        if origin_temp is None:
            origin_temp = self.get_temperature()
        return self._calc_freq(freq, origin_temp, self.cal_temp)

    def unadjust_freq(self, freq, dest_temp=None):
        # Given a frequency and its original sampled temp, find the
        # offset frequency based on the current temp
        if not self.enabled:
            return freq
        if dest_temp is None:
            dest_temp = self.get_temperature()
        return self._calc_freq(freq, self.cal_temp, dest_temp)

    def _calc_freq(self, freq, origin_temp, dest_temp):
        high_freq = low_freq = None
        dc = self.drift_calibration
        for pos, poly in enumerate(dc):
            high_freq = low_freq
            low_freq = poly(origin_temp)
            if freq >= low_freq:
                if high_freq is None:
                    # Frequency above max calibration value
                    err = poly(dest_temp) - low_freq
                    return freq + err
                t = min(
                    1.0, max(0.0, (freq - low_freq) / (high_freq - low_freq))
                )
                low_tgt_freq = poly(dest_temp)
                high_tgt_freq = dc[pos - 1](dest_temp)
                return (1 - t) * low_tgt_freq + t * high_tgt_freq
        # Frequency below minimum, no correction
        return freq

    def get_temperature(self):
        temp = self.temp_sensor.get_temp()[0]
        if not math.isfinite(temp) or temp <= 0.0:
            raise self.printer.command_error(
                "No valid probe temperature reading"
            )
        if self.enabled and not self.dc_min_temp <= temp <= self.max_valid_temp:
            self._check_calibration(
                self.drift_calibration,
                min(temp, self.dc_min_temp),
                max(temp, self.max_valid_temp),
                self.printer.command_error,
            )
        return temp


class TemperatureProbe(PrinterSensorGeneric):
    def __init__(self, config):
        super().__init__(config)
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")
        self.speed = config.getfloat("speed", None, above=0.0)
        self.horizontal_move_z = config.getfloat(
            "horizontal_move_z", 2.0, above=0.0
        )
        self.resting_z = config.getfloat("resting_z", 0.4, above=0.0)
        self.cal_pos = config.getfloatlist(
            "calibration_position", None, count=3
        )
        self.cal_bed_temp = config.getfloat(
            "calibration_bed_temp", None, above=50.0
        )
        self.cal_extruder_temp = config.getfloat(
            "calibration_extruder_temp", None, above=50.0
        )
        self.cal_extruder_z = config.getfloat(
            "extruder_heating_z", 50.0, above=0.0
        )
        smooth_time = config.getfloat("smooth_time", 2.0, above=0.0)
        options = (
            self.speed,
            self.horizontal_move_z,
            self.resting_z,
            self.cal_bed_temp,
            self.cal_extruder_temp,
            self.cal_extruder_z,
            smooth_time,
            self.min_temp,
            self.max_temp,
        )
        if any(x is not None and not math.isfinite(x) for x in options):
            raise config.error("Non-finite temperature probe setting")
        self.inv_smooth_time = 1.0 / smooth_time
        self.last_read_time = self.last_update = None
        self.in_calibration = False
        self.target_temp = self.total_expansion = 0.0
        self.action = None
        self.cal_helper = None
        eddy_name = "probe_eddy_current " + self.name
        if config.has_section(eddy_name):
            self.eddy = self.printer.load_object(config, eddy_name)
            self.cal_helper = EddyDriftCompensation(config, self)
            self.eddy.register_drift_compensation(self.cal_helper)
        self.gcode.register_mux_command(
            "TEMPERATURE_PROBE_CALIBRATE",
            "PROBE",
            self.name,
            self.cmd_TEMPERATURE_PROBE_CALIBRATE,
        )
        self.gcode.register_mux_command(
            "TEMPERATURE_PROBE_ENABLE",
            "PROBE",
            self.name,
            self.cmd_TEMPERATURE_PROBE_ENABLE,
        )
        for event in (
            "gcode:command_error",
            "klippy:shutdown",
            "klippy:disconnect",
            "idle_timeout:idle",
        ):
            self.printer.register_event_handler(event, self._cancel)

    def temperature_callback(self, read_time, temp):
        if self.last_read_time is not None:
            dt = read_time - self.last_read_time
            temp = self.last_temp + min(1.0, dt * self.inv_smooth_time) * (
                temp - self.last_temp
            )
        self.last_read_time = read_time
        self.last_update = self.reactor.monotonic()
        super().temperature_callback(read_time, temp)

    def get_temp(self, eventtime=None):
        if eventtime is None:
            eventtime = self.reactor.monotonic()
        if (
            self.last_update is None
            or eventtime - self.last_update > QUELL_STALE_TIME
            or self.is_adc_faulty()
        ):
            return 0.0, self.target_temp
        return self.last_temp, self.target_temp

    def get_status(self, eventtime=None):
        status = super().get_status(eventtime)
        status.update(
            in_calibration=self.in_calibration,
            estimated_expansion=self.total_expansion,
            compensation_enabled=self.cal_helper is not None
            and self.cal_helper.is_enabled(),
        )
        return status

    def _cancel(self, *args):
        if self.in_calibration:
            self.action = "ABORT"
            self.printer.lookup_object("manual_probe").cancel_probe()

    def _select_action(self, gcmd):
        if gcmd.get_command() == "ACCEPT":
            gcmd.respond_info(
                "Waiting for temperature. Use TEMPERATURE_PROBE_NEXT for a new sample."
            )
            return
        if self.action != "ABORT":
            self.action = gcmd.get_command()

    def _wait_for_sample(self, gcmd, threshold):
        # Reserve ACCEPT too so a second manual probe cannot claim ABORT.
        commands = (
            "ABORT",
            "TEMPERATURE_PROBE_NEXT",
            "TEMPERATURE_PROBE_COMPLETE",
            "ACCEPT",
        )
        registered = []
        try:
            for cmd in commands:
                try:
                    self.gcode.register_command(cmd, self._select_action)
                except self.printer.config_error:
                    raise gcmd.error(f"{cmd} is already in use")
                registered.append(cmd)
            with gcmd.without_lock():
                gcmd.wait_while(
                    lambda t: (
                        self.action is None
                        and self.cal_helper.get_temperature() < threshold
                    ),
                    interval=0.25,
                )
        finally:
            for cmd in registered:
                self.gcode.register_command(cmd, None)
        if self.action == "ABORT":
            raise gcmd.error("Drift calibration aborted")
        return self.action == "TEMPERATURE_PROBE_COMPLETE"

    def _check_homed(self, toolhead):
        axes = toolhead.get_status(self.reactor.monotonic())["homed_axes"]
        if not all(axis in axes for axis in "xyz"):
            raise self.gcode.error("Printer must be homed before calibration")

    def _collect_sample(self, toolhead, zero, probe, move_speed):
        self.cal_helper.get_temperature()
        x_offset, y_offset, _ = probe.get_offsets()
        move = toolhead.manual_move
        move([None, None, zero[2] + self.horizontal_move_z], probe.lift_speed)
        move([zero[0] - x_offset, zero[1] - y_offset], move_speed)
        move([None, None, zero[2] + 0.05], probe.speed)
        toolhead.wait_moves()
        start = self.cal_helper.get_temperature()
        data = self.eddy.calibration.do_calibration_moves(
            probe.speed, samp_dist=0.5
        )
        temp = (start + self.cal_helper.get_temperature()) / 2.0
        for samples, z in zip(
            self.cal_helper.calibration_samples, sorted(data)
        ):
            samples.append((temp, sum(data[z]) / len(data[z])))
        return temp

    def _run_calibration(self, gcmd, toolhead, step, heaters, tap=None):
        probe = self.eddy.calibration.pprobe
        speed = self.speed or max(probe.speed, probe.lift_speed)
        move = toolhead.manual_move
        if self.cal_extruder_temp is not None:
            move([None, None, self.cal_extruder_z], probe.lift_speed)
        if self.cal_pos is not None:
            travel_z = max(
                toolhead.get_position()[2],
                self.cal_pos[2],
                self.horizontal_move_z,
            )
            move([None, None, travel_z], probe.lift_speed)
            move(self.cal_pos[:2], speed)
        if self.cal_extruder_temp is not None:
            self._heat(
                heaters,
                toolhead.get_extruder().get_name(),
                self.cal_extruder_temp,
                gcmd,
                wait=True,
            )
            if self.action == "ABORT":
                raise gcmd.error("Drift calibration aborted")
        if self.cal_pos is not None:
            move(self.cal_pos, probe.speed)
        elif tap is not None and self.cal_extruder_temp is not None:
            move([None, None, tap.sample_retract_dist], probe.speed)
        manual = self.printer.lookup_object("manual_probe")
        first_z = None
        while True:
            self._check_homed(toolhead)
            # Use the actual nozzle position, without automatic probe offsets.
            if tap is not None:
                zero = tap.run_probe(gcmd)
            else:
                zero, _ = manual.probe.probing_move(probe.speed, gcmd)
            if self.action == "ABORT":
                raise gcmd.error("Drift calibration aborted")
            self._check_homed(toolhead)
            if first_z is None:
                first_z = zero[2]
            self.total_expansion = first_z - zero[2]
            temp = self._collect_sample(toolhead, zero, probe, speed)
            count = len(self.cal_helper.calibration_samples[0])
            gcmd.respond_info(f"{self.name}: sample {count} at {temp:.2f} C")
            if temp >= self.target_temp:
                return
            rest_z = zero[2] + self.resting_z
            move([None, None, rest_z], probe.speed)
            rest = toolhead.get_position()[:3]
            if count == 1 and self.cal_bed_temp is not None:
                self._heat(heaters, "heater_bed", self.cal_bed_temp, gcmd)
            threshold = min(temp + step, self.target_temp)
            gcmd.respond_info(
                f"Next sample at {threshold:.2f} C or use TEMPERATURE_PROBE_NEXT"
            )
            if self._wait_for_sample(gcmd, threshold):
                return
            self.action = None
            self._check_homed(toolhead)
            if toolhead.get_position()[:3] != rest:
                raise gcmd.error("Toolhead moved during drift calibration")
            # The normal resting gap is far too short for Tap detection.
            travel_z = rest_z + self.horizontal_move_z
            if tap is not None:
                travel_z = max(travel_z, zero[2] + tap.sample_retract_dist)
            move([None, None, travel_z], probe.lift_speed)
            move(zero[:2], speed)
            next_z = (
                rest_z if tap is None else zero[2] + tap.sample_retract_dist
            )
            move([None, None, next_z], probe.speed)

    def _heat(self, heaters, name, temp, gcmd, wait=False):
        pheaters = self.printer.lookup_object("heaters")
        try:
            heater = pheaters.lookup_heater(name)
        except self.printer.config_error as e:
            raise gcmd.error(str(e))
        heater.check_not_calibrating()
        heaters.append(heater)
        pheaters.set_temperature(heater, temp, wait=wait, gcmd=gcmd)

    def cmd_TEMPERATURE_PROBE_CALIBRATE(self, gcmd):
        """Calibrate eddy probe temperature drift"""
        if self.cal_helper is None:
            raise gcmd.error("No matching eddy current probe")
        if self.in_calibration:
            raise gcmd.error("Already in probe drift calibration")
        method = gcmd.get("MANUAL_METHOD", "manual").lower()
        if method not in ("manual", "tap"):
            raise gcmd.error("Expected MANUAL_METHOD=manual or tap")
        if (
            not self.eddy.calibration.is_calibrated()
            or self.cal_helper.cal_temp < 1e-6
        ):
            raise gcmd.error(
                "Run PROBE_EDDY_CURRENT_CALIBRATE and SAVE_CONFIG first"
            )
        self.printer.lookup_object("manual_probe").verify_no_manual_probe()
        toolhead = self.printer.lookup_object("toolhead")
        self._check_homed(toolhead)
        tap = None
        if method == "tap":
            tap = get_tap_probe(self.eddy.calibration.pprobe, gcmd)
            tap.check_options(gcmd)
            if self.cal_pos is not None:
                start_z = self.cal_pos[2]
            elif self.cal_extruder_temp is None:
                start_z = toolhead.get_position()[2]
            else:
                start_z = tap.sample_retract_dist
            tap.check_start(gcmd, start_z)
        current = self.cal_helper.get_temperature()
        target = gcmd.get_float("TARGET", above=current, maxval=self.max_temp)
        step = gcmd.get_float("STEP", 2.0, minval=1.0)
        if target - current < 2.0 * step:
            raise gcmd.error(
                "TARGET and STEP must allow at least three samples"
            )
        self.target_temp = target
        self.action = None
        self.in_calibration = True
        self.cal_helper.start_calibration()
        heaters = []
        success = False
        try:
            if tap is not None:
                tap.drift_command = gcmd
            self._run_calibration(gcmd, toolhead, step, heaters, tap)
            success = True
        finally:
            if tap is not None:
                tap.drift_command = None
            self.in_calibration = False
            self.target_temp = self.total_expansion = 0.0
            for heater in heaters:
                heater.set_temp(0.0)
            self.cal_helper.finish_calibration(success)

    def cmd_TEMPERATURE_PROBE_ENABLE(self, gcmd):
        """Enable or disable eddy temperature drift compensation"""
        if self.cal_helper is None:
            raise gcmd.error("No matching eddy current probe")
        if self.in_calibration:
            raise gcmd.error("Cannot change compensation during calibration")
        self.cal_helper.set_enabled(gcmd)


def load_config_prefix(config):
    return TemperatureProbe(config)
