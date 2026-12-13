"""CLI: train the inductive candidate scorer on one data graph.

    python -m train.train_inductive --graph hamster --run inductive
    python -m train.train_inductive --graph hamster --run inductive \
        --data-file data/queries/hamster/train_labeled_0.json

Training data: random-walk queries (5–15 vertices) whose search tree is fully
enumerated (`search.oracle.label_subtrees`); for every state at depth <
label_depth and every local candidate the label is num_matches (cardinality).
Loss is MSE on log(1 + num_matches) (NeuSO-style regression). The model has no
parameters tied to G, so the checkpoint can be applied to another graph with
the same label set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from data.loaders import load
from models.encoding import collate, encode_query, encode_state
from models.inductive import InductiveConfig, InductiveNeuGN, g_features
from queries.euler import euler_sequence
from queries.random_walk import random_walk_vertices
from search.enumerate import SearchSpace
from search.filter import nlf_filter
from search.graph import Graph
from search.oracle import label_subtrees
from search.order import gql_order
from train.training_data import load_labeled_set

CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: Path, model, opt, sched, epoch: int, args) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(dict(config=model.cfg.to_dict(), model=model.state_dict(),
                    opt=opt.state_dict(), sched=sched.state_dict(),
                    epoch=epoch, args=vars(args)), tmp)
    tmp.replace(path)


def load_model(path: Path, g, device="cpu") -> InductiveNeuGN:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = InductiveConfig(**ck["config"])
    model = InductiveNeuGN(cfg, *g_features(g))
    sd = {k: v for k, v in ck["model"].items() if k not in ("g_label", "g_logdeg")}
    model.load_state_dict(sd)
    return model.to(device).eval()


def _candidate_extra(g, space, order, i, u, mapping, cands):
    """(K, 3) = [degree_ratio, degree_rank, log1p(lookahead)] for this state."""
    import numpy as np
    logdeg = np.log1p(g.degree.astype(np.float32))
    extra = np.zeros((len(cands), 3), dtype=np.float32)
    if not cands:
        return extra
    ld = logdeg[cands]
    extra[:, 0] = ld - np.log1p(space.q.degree[u])
    extra[:, 1] = (ld[None, :] <= ld[:, None]).mean(axis=1)
    if i + 1 < len(order):
        used = {x for x in mapping if x >= 0}
        for k, v in enumerate(cands):
            m2 = list(mapping); m2[u] = v
            extra[k, 2] = np.log1p(len(space.local_candidates(i + 1, m2, used | {v})))
    return extra


def make_examples(g, rng: np.random.Generator, min_size, max_size,
                  label_depth, budget):
    """One random-walk query -> list of (encoded state, extra (K,3), [(candidate, num_matches)])."""
    size = int(rng.integers(min_size, max_size + 1))
    start = int(rng.integers(g.n))
    walk = random_walk_vertices(g, start, size, rng)
    if walk is None:
        return []
    q = g.induced_subgraph(walk)
    cand = nlf_filter(q, g)
    if any(len(c) == 0 for c in cand):
        return []
    order = gql_order(q, cand)
    space = SearchSpace(q, g, cand, order)
    labels, _, complete = label_subtrees(space, label_depth, budget)
    if not complete:
        return []
    cand_count = [len(c) for c in cand]
    qenc = encode_query(q, euler_sequence(q), cand_count)
    out = []
    for key, cand_list in labels.items():
        if not cand_list:
            continue
        i = len(key)
        mapping = [-1] * q.n
        for j in range(i):
            mapping[order[j]] = key[j]
        u = order[i]
        state = encode_state(qenc, mapping, u, 0, g.n)
        extra = _candidate_extra(g, space, order, i, u, mapping,
                                 [v for v, _, _, _ in cand_list])
        out.append((state, extra, [(v, int(matches)) for v, _, _, matches in cand_list]))
    return out


class InductiveStream(IterableDataset):
    """Endless stream of (state, [(candidate, num_matches)]) examples."""

    def __init__(self, g, seed: int, min_size=5, max_size=15,
                 label_depth=3, budget=5_000_000):
        self.g, self.seed = g, seed
        self.min_size, self.max_size = min_size, max_size
        self.label_depth, self.budget = label_depth, budget

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, wid])
        while True:
            for ex in make_examples(self.g, rng, self.min_size, self.max_size,
                                    self.label_depth, self.budget):
                yield ex


class LabeledDataset(IterableDataset):
    """Yields (encoded state, [(candidate, num_matches)]) from a saved labeled
    set (see train/training_data.py). No enumeration at train time."""

    def __init__(self, path, g):
        self.data = load_labeled_set(path)
        self.g = g
        self.num_g = g.n
        self.queries = self.data["queries"]

    def __iter__(self):
        epoch = 0
        while True:
            rng = np.random.default_rng(epoch)
            for i in rng.permutation(len(self.queries)).tolist():
                qd = self.queries[i]
                q = Graph.from_edges(len(qd["labels"]), qd["edges"], qd["labels"])
                cand = nlf_filter(q, self.g)
                order = qd["order"]
                space = SearchSpace(q, self.g, cand, order)
                cand_count = np.asarray(qd["cand_count"], dtype=np.float32)
                qenc = encode_query(q, euler_sequence(q), cand_count)
                for st in qd["states"]:
                    mapping = [-1] * q.n
                    for j, img in enumerate(st["key"]):
                        mapping[order[j]] = img
                    u = st["target"]
                    state = encode_state(qenc, mapping, u, 0, self.num_g)
                    cands = [v for v, m in st["candidates"]]
                    if cands:
                        extra = _candidate_extra(self.g, space, order, len(st["key"]), u,
                                                 mapping, cands)
                        yield state, extra, [(v, m) for v, m in st["candidates"]]
            epoch += 1


def collate_inductive(items):
    batch = collate([s for s, _, _ in items])
    b = len(items)
    K = max(len(cs) for _, _, cs in items)
    cand = torch.zeros(b, K, dtype=torch.long)
    extra = torch.zeros(b, K, 3)
    target = torch.zeros(b, K)  # log(1 + num_matches) regression target
    mask = torch.zeros(b, K, dtype=torch.bool)
    for i, (_, ex, cs) in enumerate(items):
        for j, (v, matches) in enumerate(cs):
            cand[i, j] = v
            extra[i, j] = torch.from_numpy(ex[j])
            target[i, j] = float(np.log1p(matches))
            mask[i, j] = True
    batch["cand"], batch["extra"], batch["cand_mask"], batch["target"] = cand, extra, mask, target
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="hamster")
    ap.add_argument("--run", default="inductive")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--gcn-layers", type=int, default=2)
    ap.add_argument("--feat-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-token-labels", action="store_true")
    ap.add_argument("--no-gcn", action="store_true")
    ap.add_argument("--min-size", type=int, default=5)
    ap.add_argument("--max-size", type=int, default=15)
    ap.add_argument("--label-depth", type=int, default=3)
    ap.add_argument("--budget", type=int, default=5_000_000)
    ap.add_argument("--data-file", default=None,
                    help="labeled set JSON (train on saved data instead of on-the-fly)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    g = load(args.graph)
    num_labels = int(g.labels.max()) + 1
    cfg = InductiveConfig(
        num_labels=num_labels, d=args.d, layers=args.layers, heads=args.heads,
        ffn=args.ffn, gcn_layers=args.gcn_layers, feat_dim=args.feat_dim,
        dropout=args.dropout, token_labels=not args.no_token_labels,
        use_gcn=not args.no_gcn,
    )
    model = InductiveNeuGN(cfg, *g_features(g)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args.gamma)

    run_dir = CKPT_DIR / args.graph / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(dict(model=cfg.to_dict(), args=vars(args)), indent=1))

    if args.data_file:
        stream = LabeledDataset(args.data_file, g)
        workers = 0
    else:
        stream = InductiveStream(g, args.seed, args.min_size, args.max_size,
                                 args.label_depth, args.budget)
        workers = args.workers
    loader = DataLoader(stream, batch_size=args.batch, collate_fn=collate_inductive,
                        num_workers=workers, persistent_workers=workers > 0)
    batches = iter(loader)
    print(f"{args.graph}: {g.n} vertices, {num_labels} labels, "
          f"{sum(p.numel() for p in model.parameters()):,} params, {device}")

    with open(run_dir / "log.jsonl", "a") as log:
        for epoch in range(args.epochs):
            model.train()
            t0 = time.time()
            tot_loss = tot = tot_pos = 0
            for _ in range(args.steps_per_epoch):
                batch = {k: v.to(device) for k, v in next(batches).items()}
                s = model(batch)
                scores = model.score(s, batch["cand"], batch["extra"])
                m = batch["cand_mask"]
                target = batch["target"][m]  # log(1 + num_matches)
                loss = F.mse_loss(scores[m], target)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot_loss += loss.item() * int(m.sum())
                tot += int(m.sum())
                tot_pos += int((target > 0).sum())  # solvable candidates
            sched.step()
            rec = dict(epoch=epoch, loss=tot_loss / max(tot, 1), pos_rate=tot_pos / max(tot, 1),
                       lr=sched.get_last_lr()[0], seconds=time.time() - t0)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"epoch {epoch:3d}  loss {rec['loss']:.4f}  pos_rate {rec['pos_rate']:.3f}  "
                  f"{rec['seconds']:.1f}s", flush=True)
            if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
                save_checkpoint(run_dir / "model.pt", model, opt, sched, epoch, args)


if __name__ == "__main__":
    main()
