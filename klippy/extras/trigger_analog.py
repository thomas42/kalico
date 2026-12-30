# MCU analog trigger for Eddy Tap
#
# Copyright (C) 2025 Gareth Farrington <gareth@waves.ky>
# Copyright (C) 2024-2026 Kevin O'Connor <kevin@koconnor.net>
# Adapted from Klipper commit 57330fa for Kalico's existing LDC1612 homing.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import math

from klippy.mcu import MCU_trsync

TAP_SAMPLE_RATE = 400
MAX_VALID_RAW_VALUE = 0x03FFFFFF
COEFF_FRAC_BITS = 29
SCALE_FRAC_BITS = 20
MILLIHZ = 1000
MAX_INT32 = (1 << 31) - 1
ATTACH_TAP = "ldc1612_attach_trigger_analog oid=%c trigger_analog_oid=%c"
ACTIVATE_FILTER = "sos_filter_set_active oid=%c n_sections=%c coeff_int_bits=%c"

# Fourth-order Butterworth low-pass at 25 Hz and 400 sps, then a first
# difference. Each row omits a0, which is always 1.
TAP_FILTER = (
    (
        0.0009334986129548442,
        0.0018669972259096883,
        0.0009334986129548442,
        -1.3651172372392975,
        0.4775922500725171,
    ),
    (1.0, 2.0, 1.0, -1.6117270964574348, 0.7445208382054344),
    (1.0, -1.0, 0.0, 0.0, 0.0),
)


class LDC1612TapTrigger:
    REASON_TRIGGER_ANALOG = MCU_trsync.REASON_COMMS_TIMEOUT + 1
    MONITOR_MAX = 3

    def __init__(self, sensor, dispatch):
        self._sensor = sensor
        self._mcu = sensor.get_mcu()
        self._printer = self._mcu.get_printer()
        self._dispatch = dispatch
        self._home_cmd = None
        self._trigger_value = None
        self._last_trigger_time = 0.0
        self._mcu.register_config_callback(self._build_config)

    def _build_config(self):
        mcu = self._mcu
        self._home_cmd = None
        if (
            mcu.try_lookup_command(ATTACH_TAP) is None
            or mcu.try_lookup_command(ACTIVATE_FILTER) is None
        ):
            return
        queue = self._dispatch.get_command_queue()
        self._filter_oid = filter_oid = mcu.create_oid()
        self._oid = oid = mcu.create_oid()
        mcu.add_config_cmd(
            f"config_sos_filter oid={filter_oid} max_sections={len(TAP_FILTER)}"
        )
        mcu.add_config_cmd(
            f"config_trigger_analog oid={oid} sos_filter_oid={filter_oid}"
        )
        mcu.add_config_cmd(
            f"ldc1612_attach_trigger_analog oid={self._sensor.oid}"
            f" trigger_analog_oid={oid}",
            is_init=True,
        )
        mcu.add_config_cmd(
            f"trigger_analog_set_raw_range oid={oid} raw_min=1"
            f" raw_max={MAX_VALID_RAW_VALUE}",
            is_init=True,
        )
        for i, section in enumerate(TAP_FILTER):
            coeffs = " ".join(
                f"sos{j}={round(v * (1 << COEFF_FRAC_BITS))}"
                for j, v in enumerate(section)
            )
            mcu.add_config_cmd(
                f"sos_filter_set_section oid={filter_oid} section_idx={i}"
                f" {coeffs}",
                is_init=True,
            )
        self._set_state_cmd = mcu.lookup_command(
            "sos_filter_set_state oid=%c section_idx=%c state0=%i state1=%i",
            cq=queue,
        )
        self._set_scale_cmd = mcu.lookup_command(
            "sos_filter_set_offset_scale oid=%c offset=%i scale=%i"
            " scale_frac_bits=%c auto_offset=%c",
            cq=queue,
        )
        self._activate_cmd = mcu.lookup_command(ACTIVATE_FILTER, cq=queue)
        self._set_trigger_cmd = mcu.lookup_command(
            "trigger_analog_set_trigger oid=%c trigger_analog_type=%c"
            " trigger_value=%i",
            cq=queue,
        )
        self._query_state_cmd = mcu.lookup_query_command(
            "trigger_analog_query_state oid=%c",
            "trigger_analog_state oid=%c homing=%c homing_clock=%u",
            oid=oid,
            cq=queue,
        )
        self._home_cmd = mcu.lookup_command(
            "trigger_analog_home oid=%c trsync_oid=%c trigger_reason=%c"
            " error_reason=%c clock=%u monitor_ticks=%u monitor_max=%u",
            cq=queue,
        )
        errors = mcu.get_enumerations()["trigger_analog_error:"]
        self._errors = {value: name for name, value in errors.items()}

    def is_supported(self):
        return self._home_cmd is not None

    def require_support(self):
        if not self.is_supported():
            raise self._printer.command_error(
                "Eddy Tap requires Kalico firmware with Tap support"
                f" on MCU '{self._mcu.get_name()}'"
            )

    def prepare(self, speed, threshold):
        self.require_support()
        value = threshold * speed * MILLIHZ / TAP_SAMPLE_RATE
        if (
            not math.isfinite(value)
            or speed <= 0.0
            or threshold <= 0.0
            or not 1.0 <= value <= MAX_INT32
        ):
            raise self._printer.command_error(
                "Invalid Eddy Tap threshold or speed"
            )
        self._trigger_value = round(value)

    def get_mcu(self):
        return self._mcu

    def get_steppers(self):
        return self._dispatch.get_steppers()

    def get_last_trigger_time(self):
        return self._last_trigger_time

    def home_start(
        self, print_time, sample_time, sample_count, rest_time, triggered=True
    ):
        self.require_support()
        self._last_trigger_time = 0.0
        if not triggered or self._trigger_value is None:
            raise self._printer.command_error(
                "Eddy Tap trigger was not prepared"
            )
        if not self._sensor.is_tap_sampling():
            raise self._printer.command_error(
                "Eddy Tap sampling has not started"
            )
        filter_oid = self._filter_oid
        for i in range(len(TAP_FILTER)):
            self._set_state_cmd.send([filter_oid, i, 0, 0])
        scale = round(MILLIHZ * self._sensor.freq_conv * (1 << SCALE_FRAC_BITS))
        self._set_scale_cmd.send([filter_oid, 0, scale, SCALE_FRAC_BITS, 1])
        self._activate_cmd.send(
            [filter_oid, len(TAP_FILTER), 31 - COEFF_FRAC_BITS]
        )
        self._set_trigger_cmd.send(
            [self._oid, "diff_peak_gt", self._trigger_value]
        )
        clock = self._mcu.print_time_to_clock(print_time)
        monitor_ticks = self._mcu.seconds_to_clock(1.0 / TAP_SAMPLE_RATE)
        completion = self._dispatch.start(print_time)
        self._home_cmd.send(
            [
                self._oid,
                self._dispatch.get_oid(),
                MCU_trsync.REASON_ENDSTOP_HIT,
                self.REASON_TRIGGER_ANALOG,
                clock,
                monitor_ticks,
                self.MONITOR_MAX,
            ],
            reqclock=clock,
        )
        return completion

    def home_wait(self, home_end_time):
        self._dispatch.wait_end(home_end_time)
        result = self._dispatch.stop()
        self._home_cmd.send([self._oid, 0, 0, 0, 0, 0, 0])
        if result == MCU_trsync.REASON_COMMS_TIMEOUT:
            raise self._printer.command_error(
                "Communication timeout during Eddy Tap"
            )
        if result >= self.REASON_TRIGGER_ANALOG:
            code = result - self.REASON_TRIGGER_ANALOG
            message = self._errors.get(code, f"unknown error {code}")
            if message == "SENSOR_SPECIFIC":
                message = "LDC1612 reported a sample error"
            raise self._printer.command_error(
                f"Eddy Tap trigger error: {message}"
            )
        if result != MCU_trsync.REASON_ENDSTOP_HIT:
            return 0.0
        if self._mcu.is_fileoutput():
            self._last_trigger_time = home_end_time
        else:
            params = self._query_state_cmd.send([self._oid])
            clock = self._mcu.clock32_to_clock64(params["homing_clock"])
            self._last_trigger_time = self._mcu.clock_to_print_time(clock)
        return self._last_trigger_time
