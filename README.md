# NSI · отчёты и справочник

[Карта веток Git](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) связывает эксперименты с кодом и лаунчерами. [Руководство Dexter](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dexter/dexter-server-runbook.md) описывает запуск в отдельном рабочем дереве. [Аудит артефактов](documentation/reference/experiment-artifact-audit.md) перечисляет архивы и файлы результатов.

Ветки с кодом содержат краткое описание своего эксперимента и точку запуска. Здесь собраны общие материалы, CPU-отчёты и журнал проекта. Серверные протоколы и отчёты о серверных прогонах открываются по ссылкам на `docs/server-protocols`.

## PathLAD+ и Classic

- [Результаты 15-минутного серверного замера пяти методов](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/classic/pathlad-five-15min-results.md)
- [Серверный протокол для пяти методов и 15-минутный профиль](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/classic/pathlad-five-server-protocol.md)
- [Локальное сравнение Python DFS и PathLAD+](documentation/experiments/comparison/pathlad-plus-classic-pilot.md)
- [Порт DFS на C++ и пилот обучаемого вызова](documentation/experiments/comparison/cpp-dfs-proof-gate.md)
- [Обучаемый вызов при исключении целых семейств Classic](documentation/experiments/comparison/cpp-proof-gate-held-out-families.md)

## DBLP

- [NeuGN Paper против DFS. Время и FMS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/paper-neugn-vs-dfs-results.md)
- [DBLP. Проверка фрагмента и разметка ранних состояний](documentation/experiments/dblp/fragment-propagation-and-early-labeling.md)
- [DBLP 48/64. Аудит доказательств FULL по глубине](documentation/experiments/dblp/full-depth-proof-audit.md)
- [DBLP 48/64. Абляции глубины и задержки FULL](documentation/experiments/dblp/full-policy-depth-and-delay-ablation.md)
- [GPU AC-3 и обучение NeuGN на DBLP](documentation/experiments/dblp/gpu-ac3-and-neugn-batch-benchmarks.md)
- [DBLP proxy15 · 120 запросов](documentation/experiments/dblp/joint-search-pilot-120-queries.md)
- [DBLP. Дообучение NeuGN и ночное сравнение селекторов](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/neugn-finetuning-and-selector-night-run.md)
- [DBLP. NeuGN, момент вызова FULL и выбор фрагмента](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/neugn-and-fragment-followup.md)
- [DBLP · масштабирование поиска и обучаемых проверок](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/search-and-check-scaling-protocol.md)
- [DBLP 48/64. Результаты замера селектора в шагах](documentation/experiments/dblp/transformer-selector-benchmark-48-64.md)
- [DBLP. Аудит проверок и самостоятельный Transformer-селектор](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/transformer-selector-design-and-training.md)

## NELL

- [NELL Frontier. Результаты `nell_frontier_q8WLSdGz`](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/nell/frontier-check-policies-results.md)

## WikiCS
- [WikiCS-32. Раздельные эмбеддинги для старта и хода](documentation/experiments/wikics/trainable-embeddings.md)

- [WikiCS-32. Длительное обучение и аудит двух голов политики](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/single-mapping-long.md)
- [Серверный протокол диагностики обучаемого старта, шага и пивотов](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/single-mapping-server.md)
- [План исследования обучаемого старта и шага в пространстве отображений](documentation/research/learned-mapping-start-and-step.md)
- [Поиск по полным отображениям с эвристическим и обучаемым лучом](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/mapping-beam-dexter.md)
- [Модель ценности отображения и серверный протокол Dexter](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/state-value-dexter.md)
- [CPU-пилот локального ремонта отображения с помощью Transformer](documentation/experiments/comparison/embedding-repair-cpu.md)
- [Селекторы точных доказательств для фиксированного G](documentation/experiments/comparison/fragment-proof-selectors.md)
- [Ночное сравнение архитектур на WikiCS](documentation/experiments/wikics/check-selector-architecture-comparison.md)
- [Переключение глубоких проверок на WikiCS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/wikics/deep-fragment-switch-protocol.md)
- [WikiCS · глубокий переключатель фрагментов](documentation/experiments/wikics/deep-fragment-switch-results.md)
- [WikiCS — совместное ранжирование и выбор проверок на всей глубине DFS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/wikics/joint-ranking-and-checks-protocol.md)
- [WikiCS · 640 запросов](documentation/experiments/wikics/joint-search-18-modes-results.md)
- [WikiCS · 120 запросов](documentation/experiments/wikics/joint-search-pilot-120-queries.md)
- [WikiCS. Аудит доказательств и абляции ранжировщика](documentation/experiments/wikics/joint-search-proof-audits-and-ranker-ablations.md)
- [Покрытие WikiCS при общем бюджете](documentation/experiments/wikics/ranker-portfolio-and-fallback-coverage.md)
- [Передача контекста по NeuGN и остаточному Transformer](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/wikics/residual-pair-transformer-handoff.md)
- [WikiCS · обучение выбора тройки для доказательства противоречия](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/wikics/triple-and-subset-selector-training.md)

## Hamster и rewired

- [Идея 2: индуктивный кандидат-скоринг — результаты](documentation/experiments/hamster/inductive-candidate-scoring-and-rewired.md)
- [Оракульный эксперимент (этап 4, go/no-go)](documentation/experiments/hamster/oracle-probability-cost-ranking.md)
- [Замер порядка сопоставления φ (этап 4b)](documentation/experiments/hamster/query-vertex-order-ablation.md)
- [Локальный пилот выбора тройки на Hamster](documentation/experiments/hamster/triple-selector-cpu-pilots.md)

## Сравнения между графами

- [Обучаемое управление точным поиском вложения](documentation/experiments/comparison/neurosymbolic-search-guide.md)
- [CPU-пилоты поиска первого вложения на WikiCS и Classic](documentation/experiments/comparison/cpu-search-research.md)
- [Графовый энкодер и декодер полного вложения на WikiCS и DBLP‑64](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/completion/graph-completion-results.md)
- [Аудит базовой линии NeuGN на WikiCS и LastFM](documentation/experiments/comparison/neugn-paper-baseline-audit.md)
- [Серверные прогоны проверок на WikiCS, NELL и DBLP](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/proof-gate-and-fragment-server-results.md)
- [Какую ветвь глубокого DFS можно закрыть выбором фрагмента](documentation/experiments/comparison/deep-fragment-oracle-hamster-wikics.md)
- [Стоимость решения о проверке в одном узле DFS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/dfs-check-decision-latency.md)
- [GPU-проверки на Hamster и WikiCS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/gpu-check-selectors-hamster-wikics.md)
- [NELL и DBLP. Протокол обучения и поиска](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/neugn/neugn-training-and-search-nell-dblp.md)
- [Старый и новый NeuGN на Hamster и WikiCS](documentation/experiments/comparison/neugn-legacy-vs-paper-hamster-wikics.md)
- [Сравнение методов поиска и выбора проверок](documentation/experiments/comparison/ranking-and-check-selection-results.md)

## Руководства

- [Карта веток Git](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md)
- [Работа с сервером Dexter](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dexter/dexter-server-runbook.md)

## Справочник проекта

- [data/ — графы данных G](documentation/reference/data-graphs-and-labels.md)
- [search/ — классический точный поиск подграфов](documentation/reference/exact-dfs-and-residual-checks.md)
- [Проверка артефактов экспериментов](documentation/reference/experiment-artifact-audit.md)
- [experiments/ — замеры](documentation/reference/experiment-entry-points-and-outputs.md)
- [models/ — модель NeuGN](documentation/reference/neugn-models-and-encoding.md)
- [Решения, не зафиксированные в статье NeuGN](documentation/reference/neugn-reproduction-decisions.md)
- [train/ — обучение NeuGN](documentation/reference/neugn-training-and-checkpoints.md)
- [Карта кода](documentation/reference/nsi-code-map.md)
- [Проект NSI: обучаемый порядок перебора в точном поиске подграфов](documentation/reference/nsi-project-overview.md)
- [queries/ — запросы Q](documentation/reference/query-generation-and-euler-encoding.md)
- [Терминология проекта](documentation/reference/subgraph-search-glossary.md)
- [tests/ — проверки этапов](documentation/reference/test-suite-and-invariants.md)

## Исследовательские идеи и литература

- [Селектор проверок на графах разного масштаба](documentation/research/check-selector-scaling-roadmap.md)
- [Идея 2: индуктивный кандидат-скоринг — дизайн](documentation/research/inductive-candidate-scoring-design.md)
- [Идея 2: трейд-офф «сила vs перенос» и выбранный путь](documentation/research/inductive-scoring-transfer-tradeoffs.md)
- [Литература по обучаемому subgraph matching — ключевые идеи](documentation/research/learned-subgraph-matching-literature.md)
- [Идеи для развития NeuGN](documentation/research/neugn-research-directions.md)
- [Маленький трансформер для выбора проверок](documentation/research/transformer-check-selection.md)

## Хронология проекта

- [Ход работ, часть 1](documentation/archive/project-log/2026-10-29-data-and-dfs-baseline.md)
- [Ход работ, часть 2](documentation/archive/project-log/2026-10-29-query-protocol-and-neugn-reproduction.md)
- [Ход работ, часть 3](documentation/archive/project-log/2026-10-30-probability-cost-ranking.md)
- [Синк 16–22 ноября 2026 · NeuGN и символьные отсечения](documentation/archive/project-log/2026-11-16-to-22-neugn-and-symbolic-pruning.md)

## Ранние материалы

- [DBLP 48/64. Результаты замера селектора в шагах](documentation/DBLP_BRANCH_SELECTOR_BENCH_RESULTS.md)
- [План экспериментов с вызовом точных проверок](documentation/archive/legacy/PROOF_GATE_EXPERIMENT_PLAN.md)
- [Когда окупается вызов проверки](documentation/archive/legacy/PROOF_GATE_RESEARCH.md)
- [Продолжение экспериментов с селектором проверок](documentation/archive/legacy/PROOF_SELECTOR_FOLLOWUP.md)
- [Селектор точных проверок до первого вложения](documentation/archive/legacy/PROOF_SELECTOR_RESEARCH.md)
- [Прежние редакции документов](documentation/archive/versions.md)
