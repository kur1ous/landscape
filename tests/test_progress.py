import io
import sys

import numpy as np
import pytest
import torch
from torch import nn

from landscape import plane_slice, radial_profile, random_direction


@pytest.fixture(params=["plane", "radial"])
def run_profile(request):
    model = nn.Linear(2, 1, bias=False)
    batches = [(torch.ones(2, 2), torch.zeros(2, 1))]
    dx, dy = random_direction(model, seed=1), random_direction(model, seed=2)

    def run(**kwargs):
        loader = kwargs.pop("loader", batches)
        if request.param == "plane":
            result = plane_slice(model, nn.MSELoss(), loader, dx, dy,
                                 steps=(3, 2), chunk=4, **kwargs)
            return result.losses
        result = radial_profile(model, nn.MSELoss(), loader, [0, 0.1, 0.2], 2, **kwargs)
        return np.stack([result.mean, result.std])

    expected = [(4, 6), (6, 6)] if request.param == "plane" else [(1, 3), (2, 3), (3, 3)]
    return run, expected


def test_callback_reports_completed_work_without_changing_results(run_profile, capsys):
    run, expected = run_profile
    calls = []
    result = run(progress=lambda done, total: calls.append((done, total)))
    np.testing.assert_array_equal(result, run())
    assert calls == expected
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("tty", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_stderr_counter_only_prints_when_enabled_on_tty(run_profile, monkeypatch, tty, enabled):
    run, expected = run_profile
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: tty)
    monkeypatch.setattr(sys, "stderr", stream)
    run(progress=enabled)
    output = "".join(f"\r{done}/{total}" for done, total in expected) + "\n"
    assert stream.getvalue() == (output if enabled and tty else "")


@pytest.mark.parametrize("progress", [None, 1, "yes"])
def test_invalid_progress_rejected_before_consuming_loader(run_profile, progress):
    run, _ = run_profile

    def loader():
        pytest.fail("invalid progress consumed the loader")
        yield

    with pytest.raises(TypeError, match="progress"):
        run(progress=progress, loader=loader())
