import torch
from old_nlf.inductive import InductiveConfig, InductiveNeuGN, g_features


def load_old(path, g, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = InductiveConfig(**ck["config"])
    model = InductiveNeuGN(cfg, *g_features(g, cfg.num_labels))
    sd = {k: v for k, v in ck["model"].items() if k not in ("g_label", "g_logdeg", "g_nlf")}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()
