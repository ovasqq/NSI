from types import SimpleNamespace

import pytest
import torch

from experiments.single_mapping_long_data import loss, tensorize
from experiments.single_mapping_long_fit import fit_stage, load_tensor, model_for


def sample():
    row = dict(images=(0, 1, 2), labels=(0, 0, 0), scalars=[(0.,) * 6] * 3,
               relations=[[0] * 4 for _ in range(4)], groups=[], stats=[])
    return [(row, [(0, [3, 4]), (2, [4, 3])], (0, 2))]


@pytest.mark.parametrize("embedding_lr", [None, .0001])
def test_long_training_handles_several_correct_vertices_and_resume(tmp_path, embedding_lr):
    args = SimpleNamespace(out=tmp_path, seed=7, epochs=1, width=16, vector_width=16,
                           lr=.001, validate_every=1, samples_per_epoch=0, batch=1)
    model = model_for(1, args, "step")
    vectors = torch.randn(5, 16)
    initial_vectors = vectors.clone()
    data = tensorize(sample(), "cpu", step=True)
    indices = torch.tensor([0])
    first_loss = loss(model, vectors, data, indices)
    assert first_loss.isfinite()
    fit_stage("step", model, vectors, (data, data), args, [1], embedding_lr=embedding_lr)
    old = load_tensor(tmp_path / "step-epoch-1.pt")
    args.epochs = 2
    fit_stage("step", model_for(1, args, "step"), vectors, (data, data), args, [1, 2],
              embedding_lr=embedding_lr)
    resumed = load_tensor(tmp_path / "step-state.pt")
    assert resumed["epoch"] == 2
    current = load_tensor(tmp_path / "step-epoch-1.pt")
    old_model = old if embedding_lr is None else old["model"]
    current_model = current if embedding_lr is None else current["model"]
    assert all(torch.equal(v, current_model[k]) for k, v in old_model.items())
    assert any(not torch.equal(v, resumed["model"][k]) for k, v in old_model.items())
    assert torch.equal(vectors, initial_vectors)
    if embedding_lr is not None:
        assert torch.equal(old["vectors"], current["vectors"])
        assert not torch.equal(initial_vectors, old["vectors"])
        assert not torch.equal(old["vectors"], resumed["vectors"])
