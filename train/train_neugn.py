"""CLI: train NeuGN on one data graph.

    python -m train.train_neugn --graph hamster [--epochs 1000] [--run NAME]

Writes checkpoints/<graph>/<run>/{config.json, log.jsonl, model.pt}.
`--resume` continues in the same directory. `--resume-from` starts a new
run directory from an existing training checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.loaders import load
from models.encoding import NUM_QVERT
from models.neugn import NeuGN, NeuGNConfig
from queries.storage import load_query_set
from train.dataset import TrainingStream, collate_examples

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


def load_model(path: Path, device: str | torch.device = "cpu") -> NeuGN:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = NeuGN(NeuGNConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def restore_training_state(model, opt, checkpoint):
    weights = checkpoint["model"]
    old_positions = weights["pos_emb.weight"]
    position_weight = model.pos_emb.weight
    old_rows = old_positions.shape[0]
    extra_rows = position_weight.shape[0] - old_rows
    if extra_rows:
        positions = position_weight.detach().to(device=old_positions.device, copy=True)
        positions[:old_rows].copy_(old_positions)
        weights = {**weights, "pos_emb.weight": positions}
    model.load_state_dict(weights)
    opt.load_state_dict(checkpoint["opt"])
    if extra_rows:
        state = opt.state.get(position_weight, {})
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if name in state:
                state[name] = torch.nn.functional.pad(state[name], (0, 0, 0, extra_rows))


def train_step(model, opt, batch, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    logits = model(batch)
    loss = torch.nn.functional.cross_entropy(logits, batch["target"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    with torch.no_grad():
        top = logits.topk(min(10, logits.shape[1]), dim=1).indices
        hit = top == batch["target"][:, None]
        count = len(batch["target"])
        return count, loss.item() * count, hit[:, 0].sum().item(), hit.any(1).sum().item()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="hamster")
    ap.add_argument("--run", default="default")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.999, help="ExponentialLR, per epoch")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--gcn-layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, help="Maximum Euler walk length. May be increased on resume.")
    ap.add_argument("--input-variant", choices=("legacy", "paper"),
                    help="NeuGN input and QSExtractor variant (default for new runs: legacy)")
    ap.add_argument("--no-token-labels", action="store_true")
    ap.add_argument("--no-gcn", action="store_true", help="ablation: without QSExtractor")
    ap.add_argument("--min-size", type=int, default=5)
    ap.add_argument("--max-size", type=int, default=19)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--keep-epochs", type=int, nargs="+", default=[],
                    help="Keep a numbered copy of the checkpoint at these completed epochs.")
    ap.add_argument("--exclude-query-bank", type=Path, help="Exclude test query image sets from training.")
    ap.add_argument("--steps-per-epoch", type=int, help="Override epoch length for smoke tests.")
    resume = ap.add_mutually_exclusive_group()
    resume.add_argument("--resume", action="store_true")
    resume.add_argument("--resume-from", help="Resume model, optimizer and scheduler into a new run.")
    args = ap.parse_args(argv)
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        ap.error("--steps-per-epoch must be positive")
    if args.max_len is not None and args.max_len < 1:
        ap.error("--max-len must be positive")
    if any(epoch < 1 or epoch > args.epochs for epoch in args.keep_epochs):
        ap.error("--keep-epochs values must be in 1..--epochs")

    run_dir = CKPT_DIR / args.graph / args.run
    ckpt_path = run_dir / "model.pt"
    if args.input_variant == "paper" and not (args.resume or args.resume_from):
        if ckpt_path.exists() or (run_dir / "log.jsonl").exists():
            ap.error("a fresh paper run needs a new --run directory")

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    if args.graph == "dblp_proxy15":
        from data.dblp import load_dblp_proxy15
        g = load_dblp_proxy15()
    else:
        g = load(args.graph)
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = NeuGNConfig(
        num_g=g.n, num_labels=int(g.labels.max()) + 1, d=args.d, layers=args.layers,
        heads=args.heads, ffn=args.ffn, gcn_layers=args.gcn_layers, dropout=args.dropout,
        token_labels=not args.no_token_labels, use_gcn=not args.no_gcn,
        input_variant=args.input_variant or "legacy",
        max_len=args.max_len or NeuGNConfig.max_len,
    )
    source = Path(args.resume_from) if args.resume_from else ckpt_path
    if args.resume_from and (source.resolve() == ckpt_path.resolve() or ckpt_path.exists()
                             or (run_dir / "log.jsonl").exists()):
        ap.error("--resume-from needs a fresh output run directory")
    ck = None
    if args.resume_from or (args.resume and source.exists()):
        ck = torch.load(source, map_location="cpu", weights_only=False)
        if args.exclude_query_bank is None and ck["args"].get("exclude_query_bank"):
            args.exclude_query_bank = Path(ck["args"]["exclude_query_bank"])
        source_variant = ck["config"].get("input_variant", "legacy")
        if args.input_variant is not None and args.input_variant != source_variant:
            ap.error("cannot change NeuGN input variant when resuming a checkpoint")
        if args.resume_from or source_variant == "paper":
            saved = ck["args"]
            if saved["graph"] != args.graph:
                ap.error("source checkpoint belongs to another graph")
            cfg = NeuGNConfig(**ck["config"])
            if (cfg.num_g, cfg.num_labels) != (g.n, int(g.labels.max()) + 1):
                ap.error("source checkpoint graph vocabulary does not match")
            args.seed, args.min_size, args.max_size = (saved[k] for k in ("seed", "min_size", "max_size"))
            args.lr, args.gamma = saved["lr"], ck["sched"]["gamma"]
            for key in ("d", "layers", "heads", "ffn", "gcn_layers", "dropout"):
                setattr(args, key, getattr(cfg, key))
            args.no_token_labels, args.no_gcn = not cfg.token_labels, not cfg.use_gcn
            torch.manual_seed(args.seed)
        saved_max_len = ck["config"].get("max_len", NeuGNConfig.max_len)
        if args.max_len is not None and args.max_len < saved_max_len:
            ap.error("--max-len cannot shrink a checkpoint's positional embeddings")
        cfg.max_len = args.max_len or saved_max_len
        if cfg.max_len > saved_max_len:
            print(f"Expanding Euler walk limit: {saved_max_len} -> {cfg.max_len}", flush=True)
    if cfg.paper_input and args.max_size > NUM_QVERT:
        ap.error(f"paper NeuGN supports up to {NUM_QVERT} query vertices")
    args.input_variant = cfg.input_variant
    args.max_len = cfg.max_len
    model = NeuGN(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=args.gamma)
    start_epoch = 0
    if ck is not None:
        restore_training_state(model, opt, ck)
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        del ck
        print(f"Resuming from {source}, {start_epoch} epochs already completed", flush=True)
    exclusions = set()
    if args.exclude_query_bank:
        queries, meta = load_query_set(args.exclude_query_bank)
        if meta.get("graph") != args.graph or any(len(q.origin) != q.graph.n for q in queries):
            ap.error("expected an exclusion bank from the training graph with saved query images")
        exclusions = {tuple(sorted(q.origin)) for q in queries}
        args.exclude_query_bank = str(args.exclude_query_bank.resolve())
    (run_dir / "config.json").write_text(json.dumps(dict(model=cfg.to_dict(), args=vars(args)), indent=1))

    stream = TrainingStream(g, args.seed, start_epoch, args.min_size, args.max_size,
                            paper_input=cfg.paper_input, excluded_images=exclusions)
    loader = DataLoader(stream, batch_size=args.batch, collate_fn=collate_examples,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    batches = iter(loader)
    steps = args.steps_per_epoch or stream.steps_per_epoch(args.batch)
    print(f"{args.graph}: {g.n} vertices, {len(stream.starts)} start vertices, "
          f"{steps} steps/epoch, {sum(p.numel() for p in model.parameters()):,} params, {device}")

    with open(run_dir / "log.jsonl", "a") as log:
        for epoch in range(start_epoch, args.epochs):
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            tot_loss = tot_top1 = tot_top10 = tot = 0
            for _ in range(steps):
                count, loss, top1, top10 = train_step(model, opt, next(batches), device)
                tot += count
                tot_loss += loss
                tot_top1 += top1
                tot_top10 += top10
            sched.step()
            rec = dict(epoch=epoch, loss=tot_loss / tot, top1=tot_top1 / tot,
                       top10=tot_top10 / tot, lr=sched.get_last_lr()[0],
                       seconds=time.time() - t0)
            if device.type == "cuda":
                rec["peak_cuda_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"epoch {epoch:4d}  loss {rec['loss']:.3f}  top1 {rec['top1']:.3f}  "
                  f"top10 {rec['top10']:.3f}  {rec['seconds']:.1f}s", flush=True)
            completed = epoch + 1
            if completed in args.keep_epochs:
                milestone = run_dir / f"model_epoch{completed:04d}.pt"
                save_checkpoint(milestone, model, opt, sched, epoch, args)
                latest = ckpt_path.with_suffix(".link")
                latest.unlink(missing_ok=True)
                os.link(milestone, latest)
                latest.replace(ckpt_path)
            elif completed % args.save_every == 0 or completed == args.epochs:
                save_checkpoint(ckpt_path, model, opt, sched, epoch, args)


if __name__ == "__main__":
    main()
