# Карта веток NSI

Короткие SHA фиксируют проверенные версии экспериментов в `ovasqq/NSI`. Ветки могут продвигаться новыми коммитами. Правила запуска и работы с локальными результатами описаны в [руководстве Dexter](guides/dexter-server-runbook.md).

| Ветка | Что в ней лежит | Точка входа |
| --- | --- | --- |
| [`main`](https://github.com/ovasqq/NSI/tree/main) · `e8b9a40` | Основная ветка. Последняя проверенная серия на NELL Frontier включает обучение селекторов и контрфактический аудит решений DFS. | `experiments/launch_nell_frontier.sh` |
| [`nell-dblp-suite`](https://github.com/ovasqq/NSI/tree/nell-dblp-suite) · `598f51f` | Обучение NeuGN на NELL и сравнение поиска на NELL и DBLP. Также содержит ранние эксперименты выбора троек и подмножеств на WikiCS. | `NELL_DBLP_BENCH.md`, `experiments/launch_nell_suite.sh` |
| [`codex/dblp-branch-selector`](https://github.com/ovasqq/NSI/tree/codex/dblp-branch-selector) · `c0908c6` | Пилоты селектора ветвей на DBLP, ночной замер и сравнение Paper NeuGN на Hamster и WikiCS. | `documentation/DBLP_BRANCH_SELECTOR_BENCH_RESULTS.md`, `experiments/launch_branch_selector.sh`, `experiments/launch_neugn_small_graphs.sh` |
| [`codex/cloud-experiments`](https://github.com/ovasqq/NSI/tree/codex/cloud-experiments) · `bdc0163` | Снимок исследовательских экспериментов, документации, банков запросов и части результатов. От него ответвилась серия `proof-gate`. | `documentation/index.md`, `documentation/reference/nsi-code-map.md` |
| [`proof-gate`](https://github.com/ovasqq/NSI/tree/proof-gate) · `4345baf` | WikiCS/NELL: момент вызова проверки, повторное использование доказательств и символьное отсечение. WikiCS/DBLP: выбор проверяемого фрагмента и исправления для редких доказательств при разметке. | `experiments/launch_proof_gate_suite.sh`, `experiments/launch_dblp_proof_fragments.sh`, [отчёт](experiments/comparison/proof-gate-and-fragment-server-results.md) |
| [`wikics-neugn-forced-gate`](https://github.com/ovasqq/NSI/tree/wikics-neugn-forced-gate) · `92f812c` | Отдельный эксперимент на WikiCS. Замороженные представления NeuGN помогают решить, когда вызвать проверку вынужденной цепочки. | `experiments/launch_wikics_neugn_forced_gate.sh` |
| [`dblp-paper-vs-dfs`](https://github.com/ovasqq/NSI/tree/dblp-paper-vs-dfs) · `2cdc0ac` | Сравнение Paper NeuGN с динамическим DFS на DBLP 24/32 по времени, покрытию и шагам поиска. | `experiments/launch_dblp_paper_vs_dfs.sh`, [отчёт](experiments/dblp/paper-neugn-vs-dfs-results.md) |
| [`dblp-fms-paper-compare`](https://github.com/ovasqq/NSI/tree/dblp-fms-paper-compare) · `6e5f637` | Продолжение DBLP-сравнения. FMS для адаптивного DFS, DFS с GQL-порядком и NeuGN с GQL-порядком и остаточными доменами. Добавлены дедлайн на запрос и продолжение прогона. | `experiments/launch_dblp_fms.sh`, [отчёт](experiments/dblp/paper-neugn-vs-dfs-results.md) |
| [`pathlad-five`](https://github.com/ovasqq/NSI/tree/pathlad-five) · `dc9da27` | PathLAD+ против четырёх сочетаний C++ DFS на Classic: CPU/CUDA и эвристический/обучаемый вызов. Короткий профиль до 15 минут, счётчики и сохранение попыток в SQLite. | `experiments/launch_pathlad_five.sh`, [протокол запуска](experiments/comparison/pathlad-five-server-protocol.md), [результаты пилота](experiments/comparison/pathlad-five-15min-results.md) |
| [`codex/check-policy-matrix`](https://github.com/ovasqq/NSI/tree/codex/check-policy-matrix) · `b204a50` | Эвристические и обучаемые политики вызова проверок с DFS и NeuGN на WikiCS и DBLP, а также сравнение на Classic. | `experiments/launch_check_policy_matrix.sh`, [серверный протокол](experiments/comparison/check-policy-matrix-server.md) |
| [`codex/graph-check-selector`](https://github.com/ovasqq/NSI/tree/codex/graph-check-selector) · `e9c1d81` | Графовый селектор выбирает между продолжением поиска, локальными проверками и полной проверкой. Сравнения на WikiCS, DBLP и Classic. | `experiments/launch_graph_check_selector.sh`, [серверный протокол](experiments/comparison/graph-check-selector-server.md) |
| [`codex/graph-completion`](https://github.com/ovasqq/NSI/tree/codex/graph-completion) · `29360cd`, `ef17aff` | Отдельный графовый энкодер и GRU-декодер достраивают частичное сопоставление. WikiCS 16/24 и DBLP‑64 с ранней остановкой обучения. | `experiments/launch_completion.sh`, [результаты обоих прогонов](experiments/comparison/graph-completion-results.md) |
| `codex/neural-repair-cpu` · локальная ветка от `3e43896` | Жадное отображение, выбор блока нейросетью и точный локальный ремонт с возвратом к DFS на WikiCS. | `experiments/benchmark_embedding_repair.py`, [результаты](experiments/comparison/embedding-repair-cpu.md) |

## Как читать историю

```mermaid
flowchart TD
    dblp["codex/dblp-branch-selector"] --> cloud["codex/cloud-experiments"]
    cloud --> proof["proof-gate"]
    proof --> forced["wikics-neugn-forced-gate"]
    proof --> paper["dblp-paper-vs-dfs"]
    paper --> fms["dblp-fms-paper-compare"]
    fms --> pathlad["pathlad-five"]
    pathlad --> matrix["codex/check-policy-matrix"]
    matrix --> selector["codex/graph-check-selector"]
    selector --> completion["codex/graph-completion"]
    completion --> wiki["WikiCS 16/24 · 29360cd"]
    completion --> dblp64["DBLP 64 · ef17aff · ранняя остановка"]
    fixed["codex/proof-selectors · 3e43896"] --> repair["codex/neural-repair-cpu · WikiCS"]
```

Стрелки между ветками показывают происхождение кода. Два листа `codex/graph-completion` обозначают завершённые прогоны с точными SHA.

- `main` и `nell-dblp-suite` представляют параллельные линии с общей базой `9e19a94` относительно `pathlad-five`. Выбирайте их по лаунчеру из таблицы.
- `proof-gate-delivery` встречается в старой инструкции к Git bundle и может остаться среди локальных refs. На GitHub ветка с таким именем отсутствует. Коммит доставки `29b40a4` входит в опубликованную `proof-gate`.

## Как сверить код и результаты

```bash
git ls-remote --symref origin HEAD
git ls-remote --heads origin
git branch --show-current
git rev-parse HEAD
```

В отдельном worktree с `--detach` команда `git branch --show-current` выдаёт пустую строку. Для прогона используйте SHA из `git rev-parse HEAD` и сохраните его вместе с манифестом. Сами ветки определяют версию кода. Чекпойнты, локальные файлы графов и архивы Dexter могут храниться отдельно. Точные архивы и известные ограничения перечислены в [аудите артефактов](reference/experiment-artifact-audit.md).
