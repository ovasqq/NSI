import json
from pathlib import Path
from types import SimpleNamespace

import torch

from data.loaders import load
from experiments.joint_search import benchmark, compare_pilot, paired_summary
from experiments.triple_search import Policy, throughput_summary
from models.joint_dfs import Inference, JointModel, vertex_features
from queries.storage import load_query_set
from search.nlf_index import NLFIndex
from search.pruning import check_fragment

torch.set_num_threads(1)
out = Path('experiments/results/nell_selector_cpu_iF1ryv')
weights_path = Path('experiments/results/eval.nw7SYE/results/joint_graph.pt')
weights = torch.load(weights_path, map_location='cpu', weights_only=True)
model = JointModel(weights['state.weight'].shape[1], weights['rank.weight'].shape[0],
                   weights['check.weight'].shape[0], width=weights['state.weight'].shape[0])
model.load_state_dict(weights)
graph = load('nell_planetoid')
index, features = NLFIndex(graph), vertex_features(graph)
test = []
for density in ('dense', 'sparse'):
    query_file = out / 'queries' / f'size32_{density}.json'
    queries, _ = load_query_set(query_file)
    test.extend((32, density, i, queries[i]) for i in range(80, 110))
def checker(space, domains, groups):
    return [check_fragment(space, domains, vertices, 4096) for vertices in groups]
modes = {
    'baseline': ('joint_graph_rank', {}),
    'heuristic': ('joint_graph_rank', {'triple_policy': Policy(None, checker)}),
    'learned_controller': ('joint_graph', {'margin': 0.}),
}
kwargs = {'graph_model': Inference.from_model(model)}
args = SimpleNamespace(device='cpu', seed=19, progress=True, seconds=1., budget=30000, depth=10, fragment_budget=4096)
result = dict(weights=str(weights_path), graph='nell_planetoid', seed=19, query_count=len(test),
              test_indices=[80, 109], first_budget_steps=30000, budget_seconds=1.,
              query_sizes=[32], first_repeats=2, throughput_repeats=1, controller_margin=0.)
with torch.no_grad():
    rows = benchmark(test, modes, index, None, features, args, kwargs, out/'test_records.jsonl', 2)
    result['summary'] = paired_summary(rows, modes)
    result['paired'] = compare_pilot(rows, modes, 'baseline')
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:(v['solved_by_repeat'],v['seconds']) for k,v in result['summary'].items()})
    args.budget = None
    enum_modes = {k:(m, {**params,'count_matches':True}) for k,(m,params) in modes.items()}
    rows = benchmark(test, enum_modes, index, None, features, args, kwargs, out/'throughput_records.jsonl', 1)
    result['throughput'] = throughput_summary(rows,modes,args.seconds)
    (out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result['throughput'])
