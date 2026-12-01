################################################################################
# Copyright (c) 2026 ContinualAI.                                              #
# Copyrights licensed under the MIT License.                                   #
# See the accompanying LICENSE file for terms.                                 #
#                                                                              #
# Date: 30-11-2026                                                             #
# Author(s): Zexin Li                                                          #
# E-mail: contact@continualai.org                                              #
# Website: avalanche.continualai.org                                           #
################################################################################

"""Feedback scheduling from Real-Time Continual Learning on Embedded GPUs (RTSS 2026).

Paper: https://zexinli.com/publication/rtss26_1/rtss26-aocl.pdf
Reference implementation: https://github.com/ZexinLi0w0/RTCL
"""

from math import isfinite
from numbers import Integral
from typing import Literal, NamedTuple, Optional, Tuple

from avalanche.core import SupervisedPlugin


class AOCLSchedule(NamedTuple):
    """Training batch size, alternation interval in 100 ms ticks, and policy."""

    batch_size: int
    interval_ticks: int
    mode: Literal["accuracy", "throughput"]


class AOCLPlugin(SupervisedPlugin):
    """Adapt the current-data batch size from completed adaptation windows.

    Call :meth:`observe` on the training thread between experiences. The next
    training loader uses the resulting batch size. The application owns the
    clock and inference worker and can read the interval and policy from
    :attr:`schedule`. A replay plugin can add its own memory samples.

    :param latency_budget: Target end-to-end adaptation window latency (seconds).
    :param safe_interval_ticks: Profiled fallback interval at minimum batch size.
    :param batch_size: Initial training batch size.
    :param batch_bounds: Inclusive minimum and maximum training batch sizes.
    :param interval_ticks: Initial alternation interval in 100 ms units.
    :param interval_bounds: Inclusive interval bounds in the same units.
    :param omega: Streaming accuracy weight in the unified adaptation metric.
    :param gamma: Fractional batch size step. Must move the lower bound by at
        least one after rounding, or be 0.
    :param eta: Fractional interval step. Must move the lower bound by at least
        one after rounding, or be 0.
    :param priority_fraction: Fraction of early progress reserved for training
        in throughput mode.
    :param accuracy_threshold: Accuracy above which the accuracy gate opens.
    :param max_checks: Maximum number of completed accuracy probes before the
        accuracy gate opens for the rest of the current accuracy phase.
    :param epsilon: Ignore changes in the metric smaller than this magnitude.
        Set to zero for the paper's sign-only rule.
    """

    def __init__(
        self,
        *,
        latency_budget: float,
        safe_interval_ticks: int,
        batch_size: int = 32,
        batch_bounds: Tuple[int, int] = (16, 256),
        interval_ticks: int = 20,
        interval_bounds: Tuple[int, int] = (10, 100),
        omega: float = 0.5,
        gamma: float = 0.5,
        eta: float = 0.5,
        epsilon: float = 0.005,
        priority_fraction: float = 0.1,
        accuracy_threshold: float = 0.1,
        max_checks: int = 10,
    ):
        super().__init__()
        for name, initial, bounds in (
            ("batch_size", batch_size, batch_bounds),
            ("interval_ticks", interval_ticks, interval_bounds),
            ("safe_interval_ticks", safe_interval_ticks, interval_bounds),
        ):
            lower, upper = bounds
            if not all(
                isinstance(x, Integral) and not isinstance(x, bool)
                for x in (lower, initial, upper)
            ) or not (1 <= lower <= initial <= upper):
                raise ValueError(f"{name} must be an integer within positive bounds")
        if not isfinite(latency_budget) or latency_budget <= 0:
            raise ValueError("latency_budget must be finite and positive")
        if not all(0 <= v <= 1 for v in (omega, gamma, eta)):
            raise ValueError("omega, gamma and eta must be in [0, 1]")
        # A step that rounds back freezes an axis; the lower bound is the worst case.
        for name, rate, bounds in (
            ("gamma", gamma, batch_bounds),
            ("eta", eta, interval_bounds),
        ):
            if rate > 0 and round(bounds[0] * (1 + rate)) <= bounds[0]:
                raise ValueError(
                    f"{name} is too small to move from the lower bound {bounds[0]}; "
                    "use 0 to disable the axis"
                )
        if not 0 <= priority_fraction <= 1 or not 0 <= accuracy_threshold <= 1:
            raise ValueError(
                "priority_fraction and accuracy_threshold must be in [0, 1]"
            )
        if type(max_checks) is not int or max_checks < 1:
            raise ValueError("max_checks must be a positive integer")
        if not isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")

        self.latency_budget = latency_budget
        self.safe_interval_ticks = int(safe_interval_ticks)
        self.batch_bounds = (int(batch_bounds[0]), int(batch_bounds[1]))
        self.interval_bounds = (int(interval_bounds[0]), int(interval_bounds[1]))
        self.omega, self.gamma, self.eta = omega, gamma, eta
        self.epsilon = epsilon
        self.schedule = AOCLSchedule(int(batch_size), int(interval_ticks), "accuracy")
        self._last_uam: Optional[float] = None
        self.priority_fraction = priority_fraction
        self.accuracy_threshold = accuracy_threshold
        self.max_checks = max_checks
        self._accuracy_checks = 0
        self._accuracy_gate_open = False

    def should_evaluate(self, *, progress: float, probe_due: bool) -> bool:
        """Decide whether to release the application's evaluation worker.

        Supply the fraction of the stream completed and set probe_due at
        regular intervals to sample feedback even during a training-only
        phase. A completed probe is counted by observe, so polling this
        method multiple times does not consume the probe allowance.
        """
        if not 0 <= progress <= 1:
            raise ValueError("progress must be in [0, 1]")
        if probe_due or (self.gamma == 0 and self.eta == 0):
            return True
        if self.schedule.mode == "throughput":
            return progress > self.priority_fraction
        return self._accuracy_gate_open

    def observe(
        self,
        *,
        accuracy: Optional[float],
        latency: float,
        timing_violation: bool = False,
    ) -> AOCLSchedule:
        """Select the next schedule after a completed window.

        Supply pre-update streaming accuracy in [0, 1] (optional for omega=0)
        and elapsed window time in seconds. Set timing_violation when the
        profiled inference response exceeds its deadline or either measured
        inference tail (p99/p99.9) exceeds its limit. A violation takes
        precedence over UAM and preserves the last ordinary UAM observation.
        """
        previous_mode = self.schedule.mode
        if timing_violation:
            self.schedule = AOCLSchedule(
                self.batch_bounds[0], self.safe_interval_ticks, "accuracy"
            )
            return self.schedule

        if accuracy is None:
            if self.omega != 0:
                raise ValueError("accuracy is required when omega is positive")
        elif not 0 <= accuracy <= 1:
            raise ValueError("accuracy must be in [0, 1]")
        if not isfinite(latency) or latency < 0:
            raise ValueError("latency must be finite and nonnegative")

        latency_penalty = (1 - self.omega) * latency / self.latency_budget
        uam = self.omega * (accuracy or 0.0) - latency_penalty
        if not isfinite(uam):
            raise ValueError("normalized window latency must be finite")
        delta = 0.0 if self._last_uam is None else uam - self._last_uam
        self._last_uam = uam
        if abs(delta) < self.epsilon:
            delta = 0.0
        direction = (delta > 0) - (delta < 0)
        batch, interval, _ = self.schedule
        self.schedule = AOCLSchedule(
            self._bounded_step(batch, self.gamma, direction, self.batch_bounds),
            self._bounded_step(interval, self.eta, direction, self.interval_bounds),
            "throughput" if direction > 0 else "accuracy",
        )
        if self.schedule.mode == "throughput":
            self._accuracy_checks = 0
            self._accuracy_gate_open = False
        elif not self._accuracy_gate_open:
            # Only a measurement from an accuracy-mode window counts as a probe.
            self._accuracy_checks += int(previous_mode == "accuracy")
            self._accuracy_gate_open = (
                accuracy is None
                or accuracy > self.accuracy_threshold
                or self._accuracy_checks >= self.max_checks
            )
        return self.schedule

    @staticmethod
    def _bounded_step(value, rate, direction, bounds):
        return min(bounds[1], max(bounds[0], round(value * (1 + direction * rate))))

    def before_train_dataset_adaptation(self, strategy, **kwargs):
        """Apply the batch size before the strategy constructs its loader."""
        strategy.train_mb_size = self.schedule.batch_size
