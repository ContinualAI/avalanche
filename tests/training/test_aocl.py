import os
import unittest

import numpy as np
import torch
from torch import nn

from avalanche.benchmarks import benchmark_from_datasets
from avalanche.benchmarks.utils import _make_taskaware_tensor_classification_dataset
from avalanche.training import Naive
from avalanche.training.plugins import (
    AOCLPlugin,
    AOCLSchedule,
    ReplayPlugin,
    SupervisedPlugin,
)


class AOCLTests(unittest.TestCase):
    def make_plugin(self, **changes):
        args = dict(
            latency_budget=1,
            safe_interval_ticks=7,
            batch_size=8,
            batch_bounds=(2, 16),
            interval_ticks=5,
            interval_bounds=(1, 10),
            epsilon=0,
        )
        return AOCLPlugin(**dict(args, **changes))

    def test_sign_steps_rounding_and_bounds(self):
        plugin = self.make_plugin()
        trace = [
            (0.1, (8, 5, "accuracy")),
            (0.3, (12, 8, "throughput")),
            (0.5, (16, 10, "throughput")),
            (0.7, (16, 10, "throughput")),
            (0.6, (8, 5, "accuracy")),
            (0.4, (4, 2, "accuracy")),
            (0.3, (2, 1, "accuracy")),
            (0.2, (2, 1, "accuracy")),
        ]
        for accuracy, expected in trace:
            with self.subTest(accuracy=accuracy, expected=expected):
                self.assertEqual(plugin.observe(accuracy=accuracy, latency=1), expected)

    def test_uam_weighs_both_terms_above_budget(self):
        plugin = self.make_plugin()
        plugin.observe(accuracy=0.25, latency=1.5)
        # Accuracy improves, but by less than the normalized latency penalty.
        self.assertEqual(plugin.observe(accuracy=0.5, latency=2), (4, 2, "accuracy"))

    def test_hysteresis_and_zero_delta(self):
        plugin = self.make_plugin(omega=1, epsilon=0.125)
        plugin.observe(accuracy=0.25, latency=10)
        self.assertEqual(plugin.observe(accuracy=0.3125, latency=1), (8, 5, "accuracy"))
        # Exactly epsilon qualifies, measured from the most recent observation.
        self.assertEqual(
            plugin.observe(accuracy=0.4375, latency=2), (12, 8, "throughput")
        )
        self.assertEqual(
            plugin.observe(accuracy=0.4375, latency=4), (12, 8, "accuracy")
        )

    def test_fallback_precedes_uam_and_preserves_baseline(self):
        plugin = self.make_plugin(omega=1)
        plugin.observe(accuracy=0.5, latency=1)
        for _ in range(2):
            decision = plugin.observe(accuracy=None, latency=0, timing_violation=True)
            self.assertEqual(decision, AOCLSchedule(2, 7, "accuracy"))
        self.assertEqual(
            plugin.observe(accuracy=0.75, latency=1), (3, 10, "throughput")
        )

    def test_first_window_can_fall_back(self):
        plugin = self.make_plugin()
        plugin.observe(accuracy=None, latency=0, timing_violation=True)
        self.assertEqual(plugin.observe(accuracy=1, latency=1), (2, 7, "accuracy"))

    def test_label_free_and_disabled_axes(self):
        for gamma, eta, expected in [
            (0, 0.5, (8, 8)),
            (0.5, 0, (12, 5)),
            (0, 0, (8, 5)),
        ]:
            with self.subTest(gamma=gamma, eta=eta):
                plugin = self.make_plugin(omega=0, gamma=gamma, eta=eta)
                plugin.observe(accuracy=None, latency=1)
                self.assertEqual(plugin.observe(accuracy=None, latency=0)[:2], expected)

    def test_accuracy_gate_limits_probes_and_resets_on_mode_switch(self):
        plugin = self.make_plugin(max_checks=2, omega=1, priority_fraction=0.25)
        for _ in range(2):
            self.assertFalse(plugin.should_evaluate(progress=0, probe_due=False))
            self.assertTrue(plugin.should_evaluate(progress=0, probe_due=True))
            plugin.observe(accuracy=0, latency=1)
        self.assertTrue(plugin.should_evaluate(progress=0, probe_due=False))
        plugin.observe(accuracy=1, latency=1)
        self.assertFalse(plugin.should_evaluate(progress=0.25, probe_due=False))
        self.assertTrue(plugin.should_evaluate(progress=0.251, probe_due=False))
        self.assertTrue(plugin.should_evaluate(progress=0, probe_due=True))
        plugin.observe(accuracy=0.1, latency=1)
        self.assertFalse(plugin.should_evaluate(progress=1, probe_due=False))
        with self.assertRaises(ValueError):
            plugin.should_evaluate(progress=-1, probe_due=True)

    def test_gate_opens_for_accuracy_unlabelled_and_static_runs(self):
        plugin = self.make_plugin()
        plugin.observe(accuracy=0.2, latency=1)
        self.assertTrue(plugin.should_evaluate(progress=0, probe_due=False))
        plugin.observe(accuracy=0, latency=1)
        self.assertTrue(plugin.should_evaluate(progress=0, probe_due=False))
        unlabelled = self.make_plugin(omega=0)
        unlabelled.observe(accuracy=None, latency=1)
        self.assertTrue(unlabelled.should_evaluate(progress=0, probe_due=False))
        static = self.make_plugin(gamma=0, eta=0)
        self.assertTrue(static.should_evaluate(progress=0, probe_due=False))

    def test_invalid_configuration(self):
        for changes in [
            dict(max_checks=0),
            dict(accuracy_threshold=1.5),
            dict(priority_fraction=-1),
            dict(batch_size=1),
            dict(batch_bounds=(8, 4)),
            dict(batch_bounds=(0, 16)),
            dict(batch_size=3.5),
            dict(interval_ticks=11),
            dict(interval_bounds=(1, 2.5)),
            dict(safe_interval_ticks=0),
            dict(latency_budget=0),
            dict(latency_budget=float("inf")),
            dict(omega=float("nan")),
            dict(gamma=-0.1),
            dict(eta=1.2),
            dict(epsilon=-0.1),
            dict(batch_size=True),
            # Steps that round back to the lower bound would never move.
            dict(gamma=0.2),
            dict(eta=0.25, interval_bounds=(2, 10)),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.make_plugin(**changes)

    def test_accepts_numpy_integers(self):
        plugin = self.make_plugin(
            batch_size=np.int64(8),
            batch_bounds=(np.int32(2), np.int64(16)),
            safe_interval_ticks=np.int64(7),
        )
        schedule = plugin.observe(accuracy=None, latency=0, timing_violation=True)
        self.assertEqual(schedule, (2, 7, "accuracy"))
        self.assertTrue(all(type(v) is int for v in schedule[:2]))

    def test_bad_observations_leave_schedule_and_history_intact(self):
        plugin = self.make_plugin(omega=1)
        first = plugin.observe(accuracy=0.5, latency=0.125)
        for accuracy, latency in [
            (None, 1),
            (-1, 1),
            (1.1, 1),
            (float("nan"), 1),
            (1, -1),
            (1, float("nan")),
            (1, float("inf")),
        ]:
            with self.subTest(accuracy=accuracy, latency=latency):
                with self.assertRaises(ValueError):
                    plugin.observe(accuracy=accuracy, latency=latency)
                self.assertEqual(plugin.schedule, first)
        self.assertEqual(
            plugin.observe(accuracy=0.75, latency=0.125), (12, 8, "throughput")
        )

    def test_strategy_uses_new_size_with_and_without_replay(self):
        device = "cuda" if os.getenv("USE_GPU", "").lower() == "true" else "cpu"
        inputs = torch.arange(24, dtype=torch.float32).reshape(12, 2)
        dataset = _make_taskaware_tensor_classification_dataset(
            inputs, torch.arange(12) % 2
        )
        stream = benchmark_from_datasets(train=[dataset, dataset]).train_stream

        class BatchRecorder(SupervisedPlugin):
            def before_training_iteration(self, strategy, **kwargs):
                self.batch_sizes.append(len(strategy.mb_y))

        for replay in (False, True):
            with self.subTest(replay=replay):
                plugin = self.make_plugin(batch_size=4)
                recorder = BatchRecorder()
                recorder.batch_sizes = []
                plugins = [plugin, recorder]
                if replay:
                    plugins.append(ReplayPlugin(mem_size=12, batch_size_mem=2))
                model = nn.Linear(2, 2)
                strategy = Naive(
                    model=model,
                    optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                    device=device,
                    plugins=plugins,
                    evaluator=None,
                    train_mb_size=1,
                )
                plugin.observe(accuracy=0, latency=1)
                strategy.train(stream[0], shuffle=False)
                self.assertEqual(recorder.batch_sizes, [4, 4, 4])
                recorder.batch_sizes.clear()
                plugin.observe(accuracy=1, latency=1)
                strategy.train(stream[1], shuffle=False)
                self.assertEqual(recorder.batch_sizes, [8, 8] if replay else [6, 6])
