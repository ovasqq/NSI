import torch

from experiments.nell_ac3_transformer import BranchTransformer, TOKEN_FEATURES, loss


def test_branch_transformer_ignores_padded_vertices():
    model = BranchTransformer(6, 7, width=16, heads=4, layers=1).eval()
    tokens = torch.randn(1, 3, len(TOKEN_FEATURES))
    labels = torch.tensor([[3, 1, 0]])
    relations = torch.tensor([[[0, 1, 3], [1, 0, 3], [3, 3, 0]]])
    mask = torch.tensor([[True, True, False]])
    state = torch.randn(1, 7)
    with torch.no_grad():
        result = model(tokens, labels, relations, mask, state)
        tokens[:, 2] = 100
        labels[:, 2] = 5
        torch.testing.assert_close(result, model(tokens, labels, relations, mask, state))
        order = torch.tensor([1, 0, 2])
        torch.testing.assert_close(result, model(tokens[:, order], labels[:, order],
                                                  relations[:, order][:, :, order], mask[:, order], state))


def test_unknown_branch_label_masks_main_loss_but_preserves_auxiliary_gradient():
    logits = torch.zeros(2, 2, requires_grad=True)
    targets = torch.tensor([[0., -1.], [1., 1.]])
    loss(logits, targets, torch.ones(2)).backward()
    assert logits.grad[0, 1] == 0
    assert logits.grad[0, 0] != 0
    assert logits.grad[1, 1] != 0
