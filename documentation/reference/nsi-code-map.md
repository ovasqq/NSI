# Карта кода

Короткий указатель: какая папка за что отвечает. Подробное описание файлов — в тематических материалах, на которые ведут ссылки в таблицах.

| Папка | Этап | Назначение | Подробно |
|---|---|---|---|
| [data/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/data) | 0 | Скачивание и разбор графов данных G; кэш сырых архивов и сохранённые наборы запросов | [data/README.md](data-graphs-and-labels.md) |
| [search/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/search) | 1 | Классический точный поиск: граф, фильтры кандидатов, порядок φ, перебор с хуком переупорядочивания | [search/README.md](exact-dfs-and-residual-checks.md) |
| [queries/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/queries) | 2 | Генерация запросов случайным блужданием, хранение наборов, эйлерова сериализация для модели | [queries/README.md](query-generation-and-euler-encoding.md) |
| [experiments/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/experiments) | 2 | Скрипты замеров (FMS), результаты и логи | [experiments/README.md](experiment-entry-points-and-outputs.md) |
| [models/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/models) | 3 | Модель NeuGN (GCN + Transformer), формат входа, хук для перебора | [models/README.md](neugn-models-and-encoding.md) |
| [train/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/train) | 3 | Генерация обучающих примеров случайным блужданием и цикл обучения | [train/README.md](neugn-training-and-checkpoints.md) |
| [tests/](https://github.com/ovasqq/NSI/tree/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/tests) | 0–3 | Проверки каждого этапа (сверка с networkx, инварианты, модель) | [tests/README.md](test-suite-and-invariants.md) |
| `checkpoints/` | 3 | Обученные модели: `checkpoints/<graph>/<run>/{config.json, log.jsonl, model.pt}` (в `.gitignore`) | [train/README.md](neugn-training-and-checkpoints.md) |

## Как данные проходят через код

```
data/loaders.py ──► search.graph.Graph (G)
                         │
queries/random_walk.py ──┤  Query = (Graph Q, origin)
queries/generate.py  ────┴─► data/queries/<graph>/size<N>_<density>.json   (queries/storage.py)
                                         │
experiments/fms.py ── для каждого Q: ────┘
     search/filter.py   C(u)            кандидаты для каждой вершины Q
     search/order.py    φ               порядок сопоставления
     search/enumerate.py                перебор; хук reorder ◄── models/hook.py (NeuGN)
                         └─► experiments/results/<tag>.json

Обучение NeuGN:
data/loaders.py ─► train/dataset.py (блуждание → Q → эйлерова посл. → маски)
                     └─ models/encoding.py (токены) ─► models/neugn.py ◄─ train/train_neugn.py
                                                          └─► checkpoints/<graph>/<run>/model.pt
```

## Документы и конфигурация проекта

| Файл | Что в нём |
|---|---|
| [nsi-project-overview.md](nsi-project-overview.md) | Полный контекст проекта: задача, статья NeuGN, наши идеи, план этапов |
| [neugn-reproduction-decisions.md](neugn-reproduction-decisions.md) | Все решения, которых нет в статье (что выбрано и почему) |
| [subgraph-search-glossary.md](subgraph-search-glossary.md) | Терминология: задача, алгоритм, метрики (FMS и др.), NeuGN, обучение |
| [2026-10-29-data-and-dfs-baseline.md](../archive/project-log/2026-10-29-data-and-dfs-baseline.md), [2026-10-29-query-protocol-and-neugn-reproduction.md](../archive/project-log/2026-10-29-query-protocol-and-neugn-reproduction.md), [2026-10-30-probability-cost-ranking.md](../archive/project-log/2026-10-30-probability-cost-ranking.md) | Отчёты о ходе работ по этапам |
| [oracle-probability-cost-ranking.md](../experiments/hamster/oracle-probability-cost-ranking.md) | Оракульный эксперимент (этап 4, go/no-go): истинные p/c, что и как сделано, результаты и вердикт |
| [query-vertex-order-ablation.md](../experiments/hamster/query-vertex-order-ablation.md) | Замер порядка φ (этап 4b): есть ли запас в выборе порядка вершин (GQL/RI/случайный) |
| [inductive-candidate-scoring-design.md](../research/inductive-candidate-scoring-design.md), [inductive-candidate-scoring-and-rewired.md](../experiments/hamster/inductive-candidate-scoring-and-rewired.md) | Идея 2 (индуктивный скоринг): дизайн и результаты (Hamster, глубина, перенос на rewired) |
| [pyproject.toml](https://github.com/ovasqq/NSI/blob/7511ffe3fd34a430f5ef9ded99625f0ed6c21b7f/pyproject.toml) | Зависимости и настройки pytest (`pythonpath = ["."]`, поэтому импорты вида `from search.graph import Graph`) |
| `.gitignore` | Исключает `.venv/`, `data/raw/`, `checkpoints/`, `experiments/logs/` |

## Запуск

```bash
.venv/bin/python -m pytest                       # все тесты
.venv/bin/python -m queries.generate             # наборы запросов (≈1 мин)
.venv/bin/python -m experiments.fms --graph hamster --size 20 --density dense
.venv/bin/python -m train.train_neugn --graph hamster --run paper   # ≈1 ч на MPS
.venv/bin/python -m experiments.fms --graph hamster --size 20 --density dense \
    --method neugn --checkpoint checkpoints/hamster/paper/model.pt
.venv/bin/python -m experiments.oracle --graph hamster --sizes 8 10 --densities dense sparse \
    --count 100 --checkpoint checkpoints/hamster/paper/model.pt   # оракул (этап 4)
.venv/bin/python -m experiments.phi --graph hamster --sizes 8 10 --densities dense sparse   # замер φ
```
