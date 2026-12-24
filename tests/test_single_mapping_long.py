from types import SimpleNamespace

import torch

from experiments.single_mapping_long_data import loss, tensorize
from experiments.single_mapping_long_fit import fit_stage, load_tensor, model_for


def sample():
    row = dict(images=(0, 1, 2), labels=(0, 0, 0), scalars=[(0.,) * 6] * 3,
               relations=[[0] * 4 for _ in range(4)], groups=[], stats=[])
    return [(row, [(0, [3, 4]), (2, [4, 3])], (0, 2))]


def test_long_training_handles_several_correct_vertices_and_resume(tmp_path):
    args = SimpleNamespace(out=tmp_path, seed=7, epochs=1, width=16, vector_width=16,
                           lr=.001, validate_every=1, samples_per_epoch=0, batch=1)
    model = model_for(1, args, "step")
    vectors = torch.randn(5, 16)
    data = tensorize(sample(), "cpu", step=True)
    indices = torch.tensor([0])
    first_loss = loss(model, vectors, data, indices)
    assert first_loss.isfinite()
    fit_stage("step", model, vectors, (data, data), args, [1])
    old = load_tensor(tmp_path / "step-epoch-1.pt")
    args.epochs = 2
    fit_stage("step", model_for(1, args, "step"), vectors, (data, data), args, [1, 2])
    resumed = load_tensor(tmp_path / "step-state.pt")
    assert resumed["epoch"] == 2
    assert all(torch.equal(v, load_tensor(tmp_path / "step-epoch-1.pt")[k]) for k, v in old.items())
    assert any(not torch.equal(v, resumed["model"][k]) for k, v in old.items())
