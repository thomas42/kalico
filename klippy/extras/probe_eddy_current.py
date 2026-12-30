# Support for eddy current based Z probes
#
# Copyright (C) 2021-2024  Kevin O'Connor <kevin@koconnor.net>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import bisect
import math

from klippy import gcode, mcu

from . import probe
from .eddy_tap import EddyTap


# Tool for calibrating the sensor Z detection and applying that calibration
class EddyCalibration:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.name = config.get_name()
        self.pprobe: probe.PrinterProbe | None = None
        self.drift_comp = None
        # Current calibration data
        self.cal_freqs = []
        self.cal_zpos = []
        cal = config.get("calibrate", None)
        if cal is not None:
            cal = [
                list(map(float, d.strip().split(":", 1)))
                for d in cal.split(",")
            ]
            self.load_calibration(cal)
        # Probe calibrate state
        self.probe_speed = 0.0
        # Register commands
        cname = self.name.split()[-1]
        gcode = self.printer.lookup_object("gcode")
        gcode.register_mux_command(
            "PROBE_EDDY_CURRENT_CALIBRATE",
            "CHIP",
            cname,
            self.cmd_EDDY_CALIBRATE,
            desc=self.cmd_EDDY_CALIBRATE_help,
        )

    def is_calibrated(self):
        return len(self.cal_freqs) > 2

    def load_calibration(self, cal):
        cal = sorted([(c[1], c[0]) for c in cal])
        self.cal_freqs = [c[0] for c in cal]
        self.cal_zpos = [c[1] for c in cal]

    def register_drift_compensation(self, comp):
        self.drift_comp = comp

    def check_probe_ready(self, require_temperature=False):
        if self.drift_comp is None:
            return
        if self.drift_comp.calibration_samples is not None:
            raise self.printer.command_error(
                "Probe drift calibration in progress"
            )
        if require_temperature or self.drift_comp.is_enabled():
            self.drift_comp.get_temperature()

    def apply_calibration(self, samples):
        comp = self.drift_comp
        temp = None
        if comp and comp.is_enabled():
            try:
                temp = comp.get_temperature()
            except self.printer.command_error:
                # Keep the raw stream alive. Probing rejects invalid distances.
                samples[:] = [(t, f, 99.9) for t, f, _ in samples]
                return
        for i, (samp_time, raw_freq, dummy_z) in enumerate(samples):
            freq = (
                raw_freq if temp is None else comp.adjust_freq(raw_freq, temp)
            )
            pos = bisect.bisect(self.cal_freqs, freq)
            if pos >= len(self.cal_zpos):
                zpos = -99.9
            elif pos == 0:
                zpos = 99.9
            else:
                # XXX - could further optimize and avoid div by zero
                this_freq = self.cal_freqs[pos]
                prev_freq = self.cal_freqs[pos - 1]
                this_zpos = self.cal_zpos[pos]
                prev_zpos = self.cal_zpos[pos - 1]
                gain = (this_zpos - prev_zpos) / (this_freq - prev_freq)
                offset = prev_zpos - prev_freq * gain
                zpos = freq * gain + offset
            # Raw frequency is also used to fit the height and drift curves.
            samples[i] = (samp_time, raw_freq, round(zpos, 6))

    def height_to_freq(self, height):
        # XXX - could optimize lookup
        rev_zpos = list(reversed(self.cal_zpos))
        rev_freqs = list(reversed(self.cal_freqs))
        pos = bisect.bisect(rev_zpos, height)
        if pos == 0 or pos >= len(rev_zpos):
            raise self.printer.command_error(
                "Invalid probe_eddy_current height"
            )
        this_freq = rev_freqs[pos]
        prev_freq = rev_freqs[pos - 1]
        this_zpos = rev_zpos[pos]
        prev_zpos = rev_zpos[pos - 1]
        gain = (this_freq - prev_freq) / (this_zpos - prev_zpos)
        offset = prev_freq - prev_zpos * gain
        freq = height * gain + offset
        if self.drift_comp is not None:
            return self.drift_comp.unadjust_freq(freq)
        return freq

    def do_calibration_moves(self, move_speed, samp_dist=0.040):
        msgs = []
        is_finished = False

        def handle_batch(msg):
            if is_finished:
                return False
            msgs.append(msg)
            return True

        self.printer.lookup_object(self.name).add_client(handle_batch)
        try:
            times = self._sweep(move_speed, samp_dist)
        finally:
            is_finished = True
        # Correlate query responses
        cal = {}
        step = 0
        for msg in msgs:
            for query_time, freq, old_z in msg["data"]:
                while step < len(times) and query_time > times[step][1]:
                    step += 1
                if step < len(times) and query_time >= times[step][0]:
                    cal.setdefault(times[step][2], []).append(freq)
        if len(cal) != len(times):
            raise self.printer.command_error(
                "Failed calibration - incomplete sensor data"
            )
        return cal

    def _sweep(self, move_speed, samp_dist):
        toolhead = self.printer.lookup_object("toolhead")
        kin = toolhead.get_kinematics()
        move = toolhead.manual_move
        toolhead.dwell(1.0)
        start_pos = toolhead.get_position()
        times = []
        for i in range(round(4.0 / samp_dist) + 1):
            zpos = i * samp_dist
            # Move to next position (always descending to reduce backlash)
            hop_pos = list(start_pos)
            hop_pos[2] += zpos + 0.500
            move(hop_pos, move_speed)
            next_pos = list(start_pos)
            next_pos[2] += zpos
            move(next_pos, move_speed)
            # Note sample timing
            start_query_time = toolhead.get_last_move_time() + 0.050
            end_query_time = start_query_time + 0.100
            toolhead.dwell(0.200)
            # Find Z position based on actual commanded stepper position
            toolhead.flush_step_generation()
            kin_spos = {
                s.get_name(): s.get_commanded_position()
                for s in kin.get_steppers()
            }
            kin_pos = kin.calc_position(kin_spos)
            times.append((start_query_time, end_query_time, kin_pos[2]))
        toolhead.dwell(1.0)
        toolhead.wait_moves()
        return times

    def calc_freqs(self, meas):
        total_count = total_variance = 0
        positions = {}
        for pos, freqs in meas.items():
            count = len(freqs)
            freq_avg = float(sum(freqs)) / count
            positions[pos] = freq_avg
            total_count += count
            total_variance += sum([(f - freq_avg) ** 2 for f in freqs])
        return positions, math.sqrt(total_variance / total_count), total_count

    def post_manual_probe(self, kin_pos):
        if kin_pos is None:
            # Manual Probe was aborted
            return
        curpos = list(kin_pos)
        toolhead = self.printer.lookup_object("toolhead")
        move = toolhead.manual_move
        # Move away from the bed
        probe_calibrate_z = curpos[2]
        curpos[2] += 5.0
        move(curpos, self.probe_speed)
        # Move sensor over nozzle position
        x_offset, y_offset, _ = self.pprobe.get_offsets()
        curpos[0] -= x_offset
        curpos[1] -= y_offset
        move(curpos, self.probe_speed)
        # Descend back to bed
        curpos[2] -= 5.0 - 0.050
        move(curpos, self.probe_speed)
        # Perform calibration movement and capture
        if self.drift_comp is not None:
            toolhead.wait_moves()
            start_temp = self.drift_comp.get_temperature()
        cal = self.do_calibration_moves(self.probe_speed)
        # Calculate each sample position average and variance
        positions, std, total = self.calc_freqs(cal)
        last_freq = 0.0
        for pos, freq in sorted(positions.items(), reverse=True):
            if not math.isfinite(freq) or freq <= last_freq:
                raise self.printer.command_error(
                    "Failed calibration - frequency not increasing each step"
                )
            last_freq = freq
        # Save results
        cal_contents = []
        for i, (pos, freq) in enumerate(sorted(positions.items())):
            if not i % 3:
                cal_contents.append("\n")
            cal_contents.append(f"{pos - probe_calibrate_z:.6f}:{freq:.3f}")
            cal_contents.append(",")
        cal_contents.pop()
        configfile = self.printer.lookup_object("configfile")
        if self.drift_comp is not None:
            self.drift_comp.note_z_calibration_finish(start_temp)
        configfile.set(self.name, "calibrate", "".join(cal_contents))
        self.printer.lookup_object("gcode").respond_info(
            f"probe_eddy_current: stddev={std:.3f} in {total} queries\n"
            "The SAVE_CONFIG command will update the printer config file\n"
            "and restart the printer."
        )

    cmd_EDDY_CALIBRATE_help = "Calibrate eddy current probe"

    def cmd_EDDY_CALIBRATE(self, gcmd):
        self.check_probe_ready(require_temperature=True)
        self.probe_speed = gcmd.get_float("PROBE_SPEED", 5.0, above=0.0)
        self.printer.lookup_object("manual_probe").verify_no_manual_probe()
        if gcmd.get("MANUAL_METHOD", "manual").lower() == "tap":
            # Use this CHIP even when a different probe is the default.
            reference = probe.get_tap_probe(self.pprobe, gcmd)
        else:
            reference = probe.ProbeList.get_list(
                self.printer
            ).get_command_probe(gcmd, default_probe_name="manual")
        offsets = reference.get_offsets()
        position = list(reference.run_probe(gcmd))
        position[0] += offsets[0]
        position[1] += offsets[1]
        position[2] -= offsets[2]
        self.post_manual_probe(position)


class EddyDistanceCollector(probe.ProbeDistanceCollector):
    def __init__(self, endstop_wrapper: "EddyEndstopWrapper"):
        self.endstop_wrapper = endstop_wrapper
        self.samples = []
        self.stop_after = None
        self.stop_notify = endstop_wrapper._printer.get_reactor().completion()
        endstop_wrapper._sensor_helper.add_client(self._collect_samples)

    def _collect_samples(self, msg):
        samples = msg["data"]

        for sample in samples:
            time = sample[0]

            if self.stop_after is not None and time >= self.stop_after:
                samples = self.samples
                self.samples = []
                self.stop_notify.complete(samples)
                return False

            self.samples.append(probe.ProbeDistanceResult(time, sample[2]))

        return True

    def finish(self, before_time: float) -> list[probe.ProbeDistanceResult]:
        self.stop_after = before_time
        now = self.endstop_wrapper._printer.get_reactor().monotonic()
        timeout = (
            before_time
            - self.endstop_wrapper._mcu.estimated_print_time(now)
            + 1.0
        )
        ret = self.stop_notify.wait(now + timeout)
        if ret is None:
            raise gcode.CommandError(
                "Timeout waiting for eddy current probe sample collection"
            )
        return ret

    def sample_rate(self) -> float:
        return self.endstop_wrapper._sensor_helper.get_sample_rate()


# Helper for implementing PROBE style commands
class EddyEndstopWrapper:
    REASON_SENSOR_ERROR = mcu.MCU_trsync.REASON_COMMS_TIMEOUT + 1

    def __init__(self, config, sensor_helper, calibration):
        self._printer = config.get_printer()
        self._sensor_helper = sensor_helper
        self._mcu = sensor_helper.get_mcu()
        self._calibration = calibration
        self._z_offset = config.getfloat("z_offset", minval=0.0)
        self._dispatch = mcu.TriggerDispatch(self._mcu)
        self._samples = []
        self._is_sampling = self._start_from_home = self._need_stop = False
        self._trigger_time = 0.0
        self._printer.register_event_handler(
            "klippy:mcu_identify", self._handle_mcu_identify
        )

    def _handle_mcu_identify(self):
        kin = self._printer.lookup_object("toolhead").get_kinematics()
        for stepper in kin.get_steppers():
            if stepper.is_active_axis("z"):
                self.add_stepper(stepper)

    # Measurement gathering
    def _start_measurements(self, is_home=False):
        self._need_stop = False
        if self._is_sampling:
            return
        self._is_sampling = True
        self._start_from_home = is_home
        self._sensor_helper.add_client(self._add_measurement)

    def _stop_measurements(self, is_home=False):
        if not self._is_sampling or (is_home and not self._start_from_home):
            return
        self._need_stop = True

    def _add_measurement(self, msg):
        if self._need_stop:
            del self._samples[:]
            self._is_sampling = self._need_stop = False
            return False
        self._samples.append(msg)
        return True

    # Interface for MCU_endstop
    def get_mcu(self):
        return self._mcu

    def add_stepper(self, stepper):
        self._dispatch.add_stepper(stepper)

    def get_steppers(self):
        return self._dispatch.get_steppers()

    def home_start(
        self, print_time, sample_time, sample_count, rest_time, triggered=True
    ):
        self._trigger_time = 0.0
        self._calibration.check_probe_ready()
        trigger_freq = self._calibration.height_to_freq(self._z_offset)
        if hasattr(self._sensor_helper, "check_home_frequency"):
            self._sensor_helper.check_home_frequency(trigger_freq)
        self._start_measurements(is_home=True)
        trigger_completion = self._dispatch.start(print_time)
        self._sensor_helper.setup_home(
            print_time,
            trigger_freq,
            self._dispatch.get_oid(),
            mcu.MCU_trsync.REASON_ENDSTOP_HIT,
            self.REASON_SENSOR_ERROR,
        )
        return trigger_completion

    def home_wait(self, home_end_time):
        self._dispatch.wait_end(home_end_time)
        trigger_time = self._sensor_helper.clear_home()
        self._stop_measurements(is_home=True)
        res = self._dispatch.stop()
        if res == self.REASON_SENSOR_ERROR:
            raise self._printer.command_error("Sensor readout error")
        if res >= mcu.MCU_trsync.REASON_COMMS_TIMEOUT:
            raise self._printer.command_error(
                "Communication timeout during homing"
            )
        if res != mcu.MCU_trsync.REASON_ENDSTOP_HIT:
            return 0.0
        if self._mcu.is_fileoutput():
            return home_end_time
        self._calibration.check_probe_ready()
        self._trigger_time = trigger_time
        return trigger_time

    def query_endstop(self, print_time):
        return False  # XXX

    # Interface for ProbeEndstopWrapper
    def probing_move(self, pos, speed, gcmd):
        # Perform probing move
        phoming = self._printer.lookup_object("homing")
        trig_pos = phoming.probing_move(self, pos, speed, gcmd)
        if not self._trigger_time:
            return trig_pos
        # Wait for samples to arrive
        start_time = self._trigger_time + 0.050
        end_time = start_time + 0.100
        reactor = self._printer.get_reactor()
        while 1:
            if self._samples and self._samples[-1]["data"][-1][0] >= end_time:
                break
            systime = reactor.monotonic()
            est_print_time = self._mcu.estimated_print_time(systime)
            if est_print_time > self._trigger_time + 1.0:
                raise self._printer.command_error(
                    "probe_eddy_current sensor outage"
                )
            reactor.pause(systime + 0.010)
        # Find position since trigger
        samples = self._samples
        self._samples = []
        samp_sum = 0.0
        samp_count = 0
        for msg in samples:
            data = msg["data"]
            if data[0][0] > end_time:
                break
            if data[-1][0] < start_time:
                continue
            for time, freq, z in data:
                if time >= start_time and time <= end_time:
                    if not abs(z) < 99.0:
                        raise self._printer.command_error(
                            "Invalid eddy probe distance or temperature"
                        )
                    samp_sum += z
                    samp_count += 1
        if not samp_count:
            raise self._printer.command_error(
                "Unable to obtain probe_eddy_current sensor readings"
            )
        halt_z = samp_sum / samp_count
        # Calculate reported "trigger" position
        toolhead = self._printer.lookup_object("toolhead")
        new_pos = toolhead.get_position()
        new_pos[2] += self._z_offset - halt_z
        return new_pos

    def begin_collect_distance(self):
        return EddyDistanceCollector(self)

    def multi_probe_begin(self, context):
        if not self._calibration.is_calibrated():
            raise self._printer.command_error(
                "Must calibrate probe_eddy_current first"
            )
        self._calibration.check_probe_ready()
        self._start_measurements()

    def multi_probe_end(self, context):
        self._stop_measurements()

    def probe_prepare(self, hmove):
        pass

    def probe_finish(self, hmove):
        pass

    def get_position_endstop(self):
        return self._z_offset


# Main "printer object"
class PrinterEddyProbe:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.calibration = EddyCalibration(config)
        # Sensor type
        sensors = self.printer.lookup_components("eddy_current_sensors")
        sensor_type = config.getchoice("sensor_type", {s: s for s in sensors})
        self.sensor_helper = sensors[sensor_type](config, self.calibration)
        # Probe interface
        self.probe = EddyEndstopWrapper(
            config, self.sensor_helper, self.calibration
        )
        self.calibration.pprobe = probe.PrinterProbe(config, self.probe)
        if hasattr(self.sensor_helper, "setup_tap"):
            self.calibration.pprobe.tap_probe = EddyTap(
                config,
                self.calibration.pprobe,
                self.sensor_helper,
                self.probe._dispatch,
            )

    def register_drift_compensation(self, comp):
        self.calibration.register_drift_compensation(comp)

    def add_client(self, cb):
        self.sensor_helper.add_client(cb)


def load_config_prefix(config):
    return PrinterEddyProbe(config)
