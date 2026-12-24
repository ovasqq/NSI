"""Training data and supervised objectives for the mapping policy experiment."""

from collections import Counter
from random import Random
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments.benchmark_embedding_repair import space_for
from models.single_mapping import features, move_row, start_row
from search.embedding_repair import RepairProblem
from search.single_mapping import MappingSpace, corrupted_start, move, search


NEGATIVES = 24


def candidate_pool(domain, positive, rng):
    negative = sorted(domain - {positive})
    return [positive, *rng.sample(negative, min(len(negative), NEGATIVES))]


def start_data(cases, nlf, seed, pivot_count):
    rng = Random(seed)
    data = []
    for case in cases:
        if not case.origin:
            continue
        problem = RepairProblem(space_for(case, nlf))
        if not problem.valid(case.origin):
            raise AssertionError("Generated training witness is invalid")
        examples = [(u, candidate_pool(problem.domains[u], v, rng)) for u, v in enumerate(case.origin)]
        data.append((start_row(problem, nlf.graph.n), examples, ()))
        pivots = {u: case.origin[u] for u in MappingSpace(problem).order[:pivot_count]}
        used = set(pivots.values())
        anchored = []
        for u, v in enumerate(case.origin):
            if u not in pivots:
                boundaries = [problem.target[pivots[w]] for w in problem.neighbors[u] if w in pivots]
                domain = problem.domains[u].intersection(*boundaries) - used
                anchored.append((u, candidate_pool(domain, v, rng)))
        data.append((start_row(problem, nlf.graph.n, pivots), anchored, ()))
    return data


def path_examples(problem, path, pivots, rng):
    for mapping, (u, v) in path:
        used = set(mapping)
        available = {i: free for i, domain in enumerate(problem.domains)
                     if i not in pivots and (free := domain - used)}
        if u not in available or v not in available[u]:
            raise AssertionError("Teacher path contains an inadmissible move")
        row = move_row(problem, mapping, problem.violations(mapping), pivots, available)
        yield row, [(u, candidate_pool(available[u], v, rng))], tuple(available)


def step_data(cases, nlf, args, start_policy, *, student=None, salt=0, include_corruption=True, progress=True):
    rng = Random(args.seed + salt)
    rows, counts = [], Counter()
    for case_index, case in enumerate(cases, 1):
        problem = RepairProblem(space_for(case, nlf))
        space = MappingSpace(problem)
        learned = space.initial(perf_counter() + args.teacher_seconds, case.query.n, score=start_policy)
        greedy = space.initial(perf_counter() + args.teacher_seconds, case.query.n)
        for mode, initial in (("greedy", greedy.mapping), ("learned", learned.mapping)):
            if initial is None:
                counts[f"{mode}_missing"] += 1
                continue
            pivots = space.pivots(initial, args.pivots) if rng.randrange(2) else ()
            if student is not None:
                attempt = search(problem, initial, pivots, perf_counter() + args.teacher_seconds, args.teacher_steps//2,
                                 policy=student, width=args.beam)
                if attempt.stalled is None:
                    continue
                initial, pivots, _ = attempt.stalled
            teacher = search(problem, initial, pivots, perf_counter() + args.teacher_seconds, args.teacher_steps,
                             width=args.teacher_beam, top=(4, 3), trace=True)
            counts[f"{mode}_attempts"] += 1
            if teacher.mapping is not None:
                counts[f"{mode}_found"] += 1
                rows.extend(path_examples(problem, teacher.path, pivots, rng))
        if case.origin and student is None and include_corruption:
            pivots = tuple(space.order[:args.pivots]) if rng.randrange(2) else ()
            initial, inverse = corrupted_start(problem, case.origin, pivots, rng.randint(1, 6), rng)
            path = []
            for action in inverse:
                if not problem.violations(initial):
                    break
                path.append((initial, action))
                initial = move(problem, initial, action, pivots)
            if not problem.valid(initial):
                raise AssertionError("Corruption reverse path must reach a witness")
            counts["reversible_paths"] += 1
            rows.extend(path_examples(problem, path, pivots, rng))
        if progress and (case_index % 36 == 0 or case_index == len(cases)):
            print(f"Teacher {case_index}/{len(cases)} queries, {len(rows)} labeled actions", flush=True)
    return rows, dict(counts)


def fit(model, vectors, training, validation, epochs, batch, seed):
    if not training or not validation:
        raise ValueError("Both training and validation must contain labeled actions")
    device = vectors.device
    rng = Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    bank = torch.cat((vectors, torch.zeros_like(vectors[:1])))

    def loss(rows):
        nodes, contexts = model.contexts(bank, features([row for row, _, _ in rows], device))
        batch_ids, choices, images = [], [], []
        for b, (_, examples, _) in enumerate(rows):
            for u, pool in examples:
                batch_ids.append(b)
                choices.append(u)
                images.append([*pool, *([-1] * (NEGATIVES + 1 - len(pool)))])
        images = torch.tensor(images, device=device)
        keys = model.image_key(vectors[images.clamp_min(0)])
        logits = (contexts[batch_ids, choices, None] * keys).sum(-1).masked_fill(images < 0, -1e4)
        image_term = F.cross_entropy(logits, torch.zeros(len(images), dtype=torch.long, device=device))
        if model.vertex is None:
            return image_term
        allowed = torch.zeros_like(nodes[..., 0], dtype=torch.bool)
        for b, (_, _, available) in enumerate(rows):
            allowed[b, list(available)] = True
        scores = model.vertex(nodes).squeeze(-1).masked_fill(~allowed, -1e4)
        return image_term + F.cross_entropy(scores, torch.tensor(choices, device=device))

    def validation_loss():
        model.eval()
        with torch.inference_mode():
            batches = [validation[i:i + batch] for i in range(0, len(validation), batch)]
            return sum(len(rows) * loss(rows).item() for rows in batches) / len(validation)

    best = validation_loss()
    weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    trace = [dict(epoch=0, validation_loss=best)]
    for epoch in range(1, epochs + 1):
        rng.shuffle(training)
        model.train()
        for offset in range(0, len(training), batch):
            term = loss(training[offset:offset + batch])
            optimizer.zero_grad(set_to_none=True)
            term.backward()
            optimizer.step()
        measured = validation_loss()
        trace.append(dict(epoch=epoch, validation_loss=measured))
        print(f"Epoch {epoch}/{epochs}, validation loss {measured:.4f}", flush=True)
        if measured < best:
            best = measured
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return trace
