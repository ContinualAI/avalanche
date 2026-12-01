"""Run AOCL on a small CPU stream, with a separate inference model snapshot.

Each experience is one adaptation window. A worker evaluates the incoming
examples with the pre-update weights while Avalanche trains. During the
initial throughput-priority phase or below the accuracy threshold, the
worker only probes every second window. Timing values are illustrative.
Run with `python examples/aocl.py`.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import monotonic, sleep

import torch
from torch import nn

from avalanche.benchmarks import benchmark_from_datasets
from avalanche.benchmarks.utils import _make_taskaware_tensor_classification_dataset
from avalanche.training import Naive
from avalanche.training.plugins import AOCLPlugin


@torch.no_grad()
def evaluate(model, inputs, targets):
    # Each input is one inference request. Measure wall time at its release.
    response_times = []
    predictions = []
    for sample in inputs.split(1):
        start = monotonic()
        predictions.append(model(sample).argmax(1))
        response_times.append(monotonic() - start)
    accuracy = (torch.cat(predictions) == targets).float().mean().item()
    p999 = torch.tensor(response_times).quantile(0.999).item()
    return accuracy, p999


def main():
    torch.manual_seed(7)
    inputs = torch.randn(8, 32, 4)
    targets = (inputs[:, :, 0] > 0).long()
    windows = [
        _make_taskaware_tensor_classification_dataset(x, y)
        for x, y in zip(inputs, targets)
    ]
    stream = benchmark_from_datasets(train=windows).train_stream
    plugin = AOCLPlugin(
        latency_budget=0.1,
        batch_size=8,
        batch_bounds=(2, 16),
        interval_ticks=2,
        interval_bounds=(1, 4),
        safe_interval_ticks=4,
    )
    model = nn.Linear(4, 2)
    strategy = Naive(
        model=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        plugins=[plugin],
        evaluator=None,
        eval_every=-1,
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        for i, experience in enumerate(stream):
            start = monotonic()
            schedule = plugin.schedule
            result = None
            if plugin.should_evaluate(progress=i / len(windows), probe_due=i % 2 == 0):
                snapshot = deepcopy(model).eval()
                result = worker.submit(evaluate, snapshot, inputs[i], targets[i])
            strategy.train(experience)
            if result is not None:
                accuracy, p999 = result.result()
                plugin.observe(
                    accuracy=accuracy,
                    latency=monotonic() - start,
                    timing_violation=p999 > 0.05,
                )
            print(f"Window {i} used {schedule}")
            if i + 1 < len(windows):
                sleep(
                    max(0, start + plugin.schedule.interval_ticks * 0.1 - monotonic())
                )


if __name__ == "__main__":
    main()
