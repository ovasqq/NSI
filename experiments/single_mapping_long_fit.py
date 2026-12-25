"""Resumable training on cached trajectory banks."""

import json
from time import perf_counter

import torch

from experiments.single_mapping_long_data import loss, tensorize
from experiments.train_single_mapping import start_data, step_data
from models.single_mapping import ImagePolicy, StartPolicy


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def load_tensor(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def model_for(vocab, args, name):
    return ImagePolicy(vocab, args.vector_width, args.width, step=name == "step")


def load_policy(path, model, vectors, wrapper):
    checkpoint = load_tensor(path)
    model.load_state_dict(checkpoint["model"] if "vectors" in checkpoint else checkpoint)
    return wrapper(model, checkpoint.get("vectors", vectors).cpu())


def make_banks(name, splits, nlf, args, vectors, vocab, starter_path, wide_step_data):
    cache = (args.bank_from or args.out) / f"{name}-data.pt"
    if cache.exists():
        data = load_tensor(cache, args.device)
        (args.out / f"{name}-data.json").write_text(json.dumps(
            {key: data[key] for key in ("counts", "train_rows", "validation_rows")}, indent=2) + "\n")
        return data["training"], data["validation"]
    if args.bank_from:
        raise FileNotFoundError(cache)
    started = perf_counter()
    counts = {}
    training = []
    if name == "start":
        if not args.online:
            training = start_data(splits["train"], nlf, args.seed, args.pivots)
        validation = start_data(splits["validation"], nlf, args.seed+1, args.pivots)
    else:
        model = model_for(vocab, args, "start")
        starter = load_policy(starter_path, model, vectors, StartPolicy)
        validation, counts["wide_validation"] = wide_step_data(splits["validation"], nlf, args, 1, args.seed+3)
        if not args.online:
            training, counts["wide_train"] = wide_step_data(splits["train"], nlf, args, args.copies, args.seed+2)
            natural, counts["natural_train"] = step_data(splits["train"], nlf, args, starter, salt=4)
            training.extend(natural)
        natural_val, counts["natural_validation"] = step_data(splits["validation"], nlf, args, starter, salt=5)
        validation.extend(natural_val)
    train_tensors = None if args.online else tensorize(training, "cpu", step=name == "step")
    val_tensors = tensorize(validation, "cpu", step=name == "step")
    atomic_save(dict(training=train_tensors, validation=val_tensors, counts=counts,
                     train_rows=len(training), validation_rows=len(validation),
                     seconds=perf_counter()-started), cache)
    print(f"{name} data: {len(training)} train, {len(validation)} validation", flush=True)
    (args.out / f"{name}-data.json").write_text(json.dumps(dict(
        counts=counts, train_rows=len(training), validation_rows=len(validation)), indent=2) + "\n")
    data = load_tensor(cache, args.device)
    return data["training"], data["validation"]


def fit_stage(name, model, vectors, banks, args, milestones, online=None, *, embedding_lr=None):
    device = vectors.device
    training, validation = banks
    embedding = None
    groups = [{"params": model.parameters()}]
    if embedding_lr is not None:
        embedding = torch.nn.Parameter(vectors.detach().clone())
        groups.append({"params": [embedding], "lr": embedding_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=.01)
    state_path = args.out / f"{name}-state.pt"
    best_path = args.out / f"{name}-best.pt"
    log_path = args.out / f"{name}-epochs.jsonl"
    completed, best_loss, best_epoch, best_weights = 0, float("inf"), 0, None
    if state_path.exists():
        state = load_tensor(state_path, device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed, best_loss, best_epoch = state["epoch"], state["best_loss"], state["best_epoch"]
        best_weights = {k: v.cpu() for k, v in state["best_model"].items()}
        if embedding is not None:
            with torch.no_grad():
                embedding.copy_(state["vectors"])
            best_weights = dict(model=best_weights, vectors=state["best_vectors"].cpu())
        if online is not None:
            online.restore(state["online_history"])
            if len(online.history) != completed:
                raise ValueError("Online history and checkpoint epoch disagree")
        atomic_save(best_weights, best_path)
        print(f"{name}: resume after epoch {completed}", flush=True)
    val_n = len(validation[1])
    padding = torch.zeros_like(vectors[:1])
    bank = torch.cat((vectors, padding))
    generator = torch.Generator(device=device)
    for epoch in range(completed + 1, args.epochs + 1):
        started = perf_counter()
        if online is not None:
            training = online(epoch)
        train_n = len(training[1])
        model.train()
        generator.manual_seed(args.seed + epoch)
        order = torch.randperm(train_n, generator=generator, device=device)
        if args.samples_per_epoch:
            order = order[:args.samples_per_epoch]
        total = torch.zeros((), device=device)
        for indices in order.split(args.batch):
            if embedding is not None:
                bank = torch.cat((embedding, padding))
            term = loss(model, bank, training, indices)
            optimizer.zero_grad(set_to_none=True)
            term.backward()
            optimizer.step()
            total += term.detach() * len(indices)
        if epoch == 1 or epoch in milestones or epoch % args.validate_every == 0:
            model.eval()
            with torch.inference_mode():
                if embedding is not None:
                    bank = torch.cat((embedding, padding))
                valid_total = sum(loss(model, bank, validation, indices) * len(indices)
                                  for indices in torch.arange(val_n, device=device).split(args.batch))
            measured = (valid_total / val_n).item()
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if not all(torch.isfinite(v).all() for v in weights.values()):
                raise FloatingPointError(f"{name}: nonfinite weights at epoch {epoch}")
            snapshot = weights
            if embedding is not None:
                current_vectors = embedding.detach().cpu().clone()
                if not torch.isfinite(current_vectors).all():
                    raise FloatingPointError(f"{name}: nonfinite vectors at epoch {epoch}")
                snapshot = dict(model=weights, vectors=current_vectors)
            if measured < best_loss:
                best_loss, best_epoch = measured, epoch
                best_weights = snapshot
            if epoch in milestones:
                atomic_save(snapshot, args.out / f"{name}-epoch-{epoch}.pt")
            state = dict(epoch=epoch, model=weights, optimizer=optimizer.state_dict(),
                         best_loss=best_loss, best_epoch=best_epoch, best_model=best_weights)
            if embedding is not None:
                state.update(vectors=current_vectors, best_model=best_weights["model"],
                             best_vectors=best_weights["vectors"])
            if online is not None:
                state["online_history"] = online.history
            atomic_save(state, state_path)
            if best_epoch == epoch:
                atomic_save(best_weights, best_path)
            row = dict(epoch=epoch, train_loss=(total / len(order)).item(), validation_loss=measured,
                       best_epoch=best_epoch, epoch_seconds=perf_counter()-started, samples=len(order))
            if online is not None:
                row.update(new_queries=len(online.history[-1]["query_hashes"]), data_seconds=online.history[-1]["data_seconds"])
            with log_path.open("a") as stream:
                print(json.dumps(row), file=stream)
            print(f"{name}: epoch {epoch}/{args.epochs}, validation loss {measured:.4f}", flush=True)
    return best_epoch
