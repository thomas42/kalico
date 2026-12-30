# Pullback data fitting for eddy current tap probing
#
# Copyright (C) 2021-2026  Kevin O'Connor <kevin@koconnor.net>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
# Adapted from Klipper commit 57330fa0a5b9e7d8ea73984a616f0a9f91470476.
import bisect
import math
import sys

import numpy as np


class TapFitError(ValueError):
    def __init__(self, message, coeffs=None):
        super().__init__(message)
        self.coeffs = coeffs


# Given a list of (z, frequency) pairs, find the coefficients
# z_contact, freq_contact, depress_slope, slope, and slope2 that best
# fit the data to the formulas `frequency = freq_contact +
# depress_slope*(z-z_contact)` when z<=z_contact and `frequency =
# freq_contact + slope*(z-z_contact) + slope2*(z-z_contact)*(z-z_contact)`
# when z>=z_contact.  This implements a form of non-linear least
# squares.
class _TapBestFit:
    def __init__(self):
        self._least_squares_cache = {}

    def _build_sums(self, samples, num_le):
        sum_le_z = sum_le_z2 = sum_le_freq = sum_le_freq_z = 0.0
        for z, freq in samples[:num_le]:
            sum_le_z += z
            sum_le_z2 += z**2
            sum_le_freq += freq
            sum_le_freq_z += freq * z
        sum_gt_z = sum_gt_z2 = sum_gt_z3 = sum_gt_z4 = 0.0
        sum_gt_freq = sum_gt_freq_z = sum_gt_freq_z2 = 0.0
        for z, freq in samples[num_le:]:
            sum_gt_z += z
            sum_gt_z2 += z**2
            sum_gt_z3 += z**3
            sum_gt_z4 += z**4
            sum_gt_freq += freq
            sum_gt_freq_z += freq * z
            sum_gt_freq_z2 += freq * z**2
        return (
            sum_le_z,
            sum_le_z2,
            sum_le_freq,
            sum_le_freq_z,
            sum_gt_z,
            sum_gt_z2,
            sum_gt_z3,
            sum_gt_z4,
            sum_gt_freq,
            sum_gt_freq_z,
            sum_gt_freq_z2,
        )

    def _build_ls_matrix(self, samples, est_z_contact):
        num_le = bisect.bisect(samples, (est_z_contact, sys.float_info.max))
        # Check for previously calculated raw freq/z counters
        sums = self._least_squares_cache.get(num_le)
        if sums is None:
            sums = self._build_sums(samples, num_le)
            self._least_squares_cache[num_le] = sums
        (
            sum_le_z,
            sum_le_z2,
            sum_le_freq,
            sum_le_freq_z,
            sum_gt_z,
            sum_gt_z2,
            sum_gt_z3,
            sum_gt_z4,
            sum_gt_freq,
            sum_gt_freq_z,
            sum_gt_freq_z2,
        ) = sums
        num_samples = len(samples)
        ezc = est_z_contact
        ezc2 = ezc**2
        ezc3 = ezc**3
        ezc4 = ezc**4
        # Build matrices for least squares evaluation
        eqst_eqs = [[0.0] * 4 for i in range(4)]
        eqst_eqs[0][0] = num_samples
        eqst_eqs[1][1] = sum_le_z2 - 2 * ezc * sum_le_z + num_le * ezc2
        eqst_eqs[2][2] = sum_gt_z2 + num_le * ezc2
        eqst_eqs[3][3] = sum_gt_z4 + num_le * ezc4
        eqst_eqs[0][1] = eqst_eqs[1][0] = sum_le_z - num_le * ezc
        eqst_eqs[0][2] = eqst_eqs[2][0] = sum_gt_z + num_le * ezc
        eqst_eqs[0][3] = eqst_eqs[3][0] = sum_gt_z2 + num_le * ezc2
        eqst_eqs[2][3] = eqst_eqs[3][2] = sum_gt_z3 + num_le * ezc3
        eqst_eqs[2][1] = eqst_eqs[1][2] = ezc * eqst_eqs[0][1]
        eqst_eqs[3][1] = eqst_eqs[1][3] = ezc2 * eqst_eqs[0][1]
        eqst_ans = [
            sum_le_freq + sum_gt_freq,
            sum_le_freq_z - ezc * sum_le_freq,
            sum_gt_freq_z + ezc * sum_le_freq,
            sum_gt_freq_z2 + ezc2 * sum_le_freq,
        ]
        return eqst_eqs, eqst_ans

    def _calc_least_squares(self, samples, est_z_contact):
        eqst_eqs, eqst_ans = self._build_ls_matrix(samples, est_z_contact)
        try:
            coeffs = np.linalg.solve(eqst_eqs, eqst_ans).tolist()
            if coeffs[3] < 0.0:
                # A negative curvature requires the linear fit.
                linear_eqs = [row[:3] for row in eqst_eqs[:3]]
                coeffs = np.linalg.solve(linear_eqs, eqst_ans[:3]).tolist()
                coeffs.append(0.0)
        except np.linalg.LinAlgError:
            return sys.float_info.max, None
        rel_err = -sum(c * a for c, a in zip(coeffs, eqst_ans))
        return rel_err, coeffs

    def find_best_fit(self, data):
        # Change base of freq/z measurements to improve numerical stability
        base_z = 0.5 * (data[0][1] + data[-1][1])
        base_freq = 0.5 * (data[0][2] + data[-1][2])
        samples = [(z - base_z, freq - base_freq) for _, z, freq in data]
        # Run least squares with various z values to reduce residual error
        min_z = best_z = samples[0][0]
        max_z = samples[-1][0]
        best_err = sys.float_info.max
        best_coeffs = None
        while max_z - min_z > 0.000050:
            # Select z value to check
            mid_z = (min_z + max_z) * 0.5
            if best_z < mid_z:
                guess_z = (best_z + max_z) * 0.5
            else:
                guess_z = (min_z + best_z) * 0.5
            if not min_z < guess_z < max_z:
                break
            # Calculate least squares error for given z
            guess_err, coeffs = self._calc_least_squares(samples, guess_z)
            # Update search bounds
            if guess_err < best_err:
                if guess_z > best_z:
                    min_z = best_z
                else:
                    max_z = best_z
                best_z = guess_z
                best_err = guess_err
                best_coeffs = coeffs
            else:
                if guess_z > best_z:
                    max_z = guess_z
                else:
                    min_z = guess_z
        if best_coeffs is None:
            raise TapFitError("Unable to detect tap: singular fit")
        # Return to original freq/z measurement base
        bc = best_coeffs
        z_contact = base_z + best_z
        freq_contact = (
            base_freq + bc[0] + best_z * bc[2] + best_z * best_z * bc[3]
        )
        depress_slope = bc[1]
        slope = bc[2] + 2.0 * best_z * bc[3]
        slope2 = bc[3]
        return z_contact, freq_contact, depress_slope, slope, slope2


def analyze_pullback(
    data, min_z, speed, sps, threshold, *, start_time=None, end_time=None
):
    """Fit chronological (time, Z, Hz) samples and check against halt Z.

    Pass the collection window to check coverage before and after the samples.
    The fit uses measured Z regardless of the requested lift speed.
    """
    try:
        # Validate numerical inputs before taking differences or fitting.
        valid_params = (
            all(math.isfinite(v) for v in (min_z, speed, sps, threshold))
            and min(speed, sps, threshold) > 0.0
        )
        data = [(time, z, freq) for time, z, freq in data]
        valid_samples = all(math.isfinite(v) for sample in data for v in sample)
        valid_window = all(
            time is None or math.isfinite(time)
            for time in (start_time, end_time)
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise TapFitError("Invalid eddy tap input") from exc
    if not (valid_params and valid_samples and valid_window):
        raise TapFitError("Invalid eddy tap input")
    if len(data) < 2:
        raise TapFitError("Unable to obtain probe_eddy_current sensor readings")
    if start_time is None:
        start_time = data[0][0]
    if end_time is None:
        end_time = data[-1][0]
    if start_time > data[0][0] or end_time < data[-1][0]:
        raise TapFitError("Eddy tap samples outside the pullback window")

    tdiffs = [right[0] - left[0] for left, right in zip(data, data[1:])]
    tmax = max(max(tdiffs), data[0][0] - start_time, end_time - data[-1][0])
    tmin = min(tdiffs)
    cycle_time = 1.0 / sps
    if tmax > cycle_time * 1.25:
        raise TapFitError(
            f"Eddy: Gaps in the data: {tmax:.6f} > {cycle_time * 1.25:.6f}"
        )
    if tmin < cycle_time * 0.75:
        raise TapFitError(
            f"Eddy: CLKIN frequency too low: {tmin:.6f} < {cycle_time * 0.75:.6f}"
        )
    if any(right[1] < left[1] for left, right in zip(data, data[1:])):
        raise TapFitError("Eddy tap pullback Z positions must be nondecreasing")
    lift = data[-1][1] - data[0][1]
    if lift < 0.350:
        raise TapFitError(
            f"Unable to detect tap: insufficient lift ({lift:.6f} vs 0.350000)"
        )

    try:
        coeffs = _TapBestFit().find_best_fit(data)
    except OverflowError as exc:
        raise TapFitError("Unable to detect tap: invalid fit") from exc
    if not all(math.isfinite(v) for v in coeffs):
        raise TapFitError("Unable to detect tap: invalid fit", coeffs)
    z_contact, _, depress_slope, slope, slope2 = coeffs
    contact_slope_delta = depress_slope - slope
    if contact_slope_delta < threshold:
        raise TapFitError(
            f"Unable to detect tap: no contact found at z={min_z:.3f}"
            f" (slope delta {contact_slope_delta:.6f} vs {threshold:.6f})",
            coeffs,
        )
    if slope >= 0.0 or slope2 < 0.0:
        raise TapFitError(
            "Unable to detect tap: invalid free air slope"
            f" (s={slope:.6f} s2={slope2:.6f})",
            coeffs,
        )
    depress_dist = z_contact - min_z
    if depress_dist < 0.030 or depress_dist > 0.250:
        raise TapFitError(
            "Unable to detect tap: invalid depress distance"
            f" ({depress_dist:.6f} vs 0.030000:0.250000)",
            coeffs,
        )
    return coeffs
