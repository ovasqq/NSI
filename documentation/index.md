# Документация NSI

[Карта веток Git](git-branches.md) связывает эксперименты с кодом и лаунчерами. [Руководство Dexter](guides/dexter-server-runbook.md) описывает запуск в отдельном рабочем дереве. [Аудит артефактов](reference/experiment-artifact-audit.md) перечисляет архивы и файлы результатов.

## PathLAD+ и Classic

- [Результаты 15-минутного серверного замера пяти методов](experiments/comparison/pathlad-five-15min-results.md)
- [Серверный протокол для пяти методов и 15-минутный профиль](experiments/comparison/pathlad-five-server-protocol.md)
- [Локальное сравнение Python DFS и PathLAD+](experiments/comparison/pathlad-plus-classic-pilot.md)
- [Порт DFS на C++ и пилот обучаемого вызова](experiments/comparison/cpp-dfs-proof-gate.md)
- [Обучаемый вызов при исключении целых семейств Classic](experiments/comparison/cpp-proof-gate-held-out-families.md)

## DBLP

- [NeuGN Paper против DFS. Время и FMS](experiments/dblp/paper-neugn-vs-dfs-results.md)
- [DBLP. Проверка фрагмента и разметка ранних состояний](experiments/dblp/fragment-propagation-and-early-labeling.md)
- [DBLP 48/64. Аудит доказательств FULL по глубине](experiments/dblp/full-depth-proof-audit.md)
- [DBLP 48/64. Абляции глубины и задержки FULL](experiments/dblp/full-policy-depth-and-delay-ablation.md)
- [GPU AC-3 и обучение NeuGN на DBLP](experiments/dblp/gpu-ac3-and-neugn-batch-benchmarks.md)
- [DBLP proxy15 · 120 запросов](experiments/dblp/joint-search-pilot-120-queries.md)
- [DBLP. Дообучение NeuGN и ночное сравнение селекторов](experiments/dblp/neugn-finetuning-and-selector-night-run.md)
- [DBLP. NeuGN, момент вызова FULL и выбор фрагмента](experiments/dblp/neugn-and-fragment-followup.md)
- [DBLP · масштабирование поиска и обучаемых проверок](experiments/dblp/search-and-check-scaling-protocol.md)
- [DBLP 48/64. Результаты замера селектора в шагах](experiments/dblp/transformer-selector-benchmark-48-64.md)
- [DBLP. Аудит проверок и самостоятельный Transformer-селектор](experiments/dblp/transformer-selector-design-and-training.md)

## NELL

- [NELL Frontier. Результаты `nell_frontier_q8WLSdGz`](experiments/nell/frontier-check-policies-results.md)

## WikiCS

- [WikiCS-32. Длительное обучение и аудит двух голов политики](experiments/wikics/single-mapping-long.md)
- [Серверный протокол диагностики обучаемого старта, шага и пивотов](experiments/wikics/single-mapping-server.md)
- [План исследования обучаемого старта и шага в пространстве отображений](research/learned-mapping-start-and-step.md)
- [Поиск по полным отображениям с эвристическим и обучаемым лучом](experiments/wikics/mapping-beam-dexter.md)
- [Модель ценности отображения и серверный протокол Dexter](experiments/wikics/state-value-dexter.md)
- [CPU-пилот локального ремонта отображения с помощью Transformer](experiments/comparison/embedding-repair-cpu.md)
- [Селекторы точных доказательств для фиксированного G](experiments/comparison/fragment-proof-selectors.md)
- [Ночное сравнение архитектур на WikiCS](experiments/wikics/check-selector-architecture-comparison.md)
- [Переключение глубоких проверок на WikiCS](experiments/wikics/deep-fragment-switch-protocol.md)
- [WikiCS · глубокий переключатель фрагментов](experiments/wikics/deep-fragment-switch-results.md)
- [WikiCS — совместное ранжирование и выбор проверок на всей глубине DFS](experiments/wikics/joint-ranking-and-checks-protocol.md)
- [WikiCS · 640 запросов](experiments/wikics/joint-search-18-modes-results.md)
- [WikiCS · 120 запросов](experiments/wikics/joint-search-pilot-120-queries.md)
- [WikiCS. Аудит доказательств и абляции ранжировщика](experiments/wikics/joint-search-proof-audits-and-ranker-ablations.md)
- [Покрытие WikiCS при общем бюджете](experiments/wikics/ranker-portfolio-and-fallback-coverage.md)
- [Передача контекста по NeuGN и остаточному Transformer](experiments/wikics/residual-pair-transformer-handoff.md)
- [WikiCS · обучение выбора тройки для доказательства противоречия](experiments/wikics/triple-and-subset-selector-training.md)

## Hamster и rewired

- [Идея 2: индуктивный кандидат-скоринг — результаты](experiments/hamster/inductive-candidate-scoring-and-rewired.md)
- [Оракульный эксперимент (этап 4, go/no-go)](experiments/hamster/oracle-probability-cost-ranking.md)
- [Замер порядка сопоставления φ (этап 4b)](experiments/hamster/query-vertex-order-ablation.md)
- [Локальный пилот выбора тройки на Hamster](experiments/hamster/triple-selector-cpu-pilots.md)

## Сравнения между графами

- [Обучаемое управление точным поиском вложения](experiments/comparison/neurosymbolic-search-guide.md)
- [CPU-пилоты поиска первого вложения на WikiCS и Classic](experiments/comparison/cpu-search-research.md)
- [Графовый энкодер и декодер полного вложения на WikiCS и DBLP‑64](experiments/comparison/graph-completion-results.md)
- [Аудит базовой линии NeuGN на WikiCS и LastFM](experiments/comparison/neugn-paper-baseline-audit.md)
- [Серверные прогоны проверок на WikiCS, NELL и DBLP](experiments/comparison/proof-gate-and-fragment-server-results.md)
- [Какую ветвь глубокого DFS можно закрыть выбором фрагмента](experiments/comparison/deep-fragment-oracle-hamster-wikics.md)
- [Стоимость решения о проверке в одном узле DFS](experiments/comparison/dfs-check-decision-latency.md)
- [GPU-проверки на Hamster и WikiCS](experiments/comparison/gpu-check-selectors-hamster-wikics.md)
- [NELL и DBLP. Протокол обучения и поиска](experiments/comparison/neugn-training-and-search-nell-dblp.md)
- [Старый и новый NeuGN на Hamster и WikiCS](experiments/comparison/neugn-legacy-vs-paper-hamster-wikics.md)
- [Сравнение методов поиска и выбора проверок](experiments/comparison/ranking-and-check-selection-results.md)

## Руководства

- [Карта веток Git](git-branches.md)
- [Работа с сервером Dexter](guides/dexter-server-runbook.md)

## Справочник проекта

- [data/ — графы данных G](reference/data-graphs-and-labels.md)
- [search/ — классический точный поиск подграфов](reference/exact-dfs-and-residual-checks.md)
- [Проверка артефактов экспериментов](reference/experiment-artifact-audit.md)
- [experiments/ — замеры](reference/experiment-entry-points-and-outputs.md)
- [models/ — модель NeuGN](reference/neugn-models-and-encoding.md)
- [Решения, не зафиксированные в статье NeuGN](reference/neugn-reproduction-decisions.md)
- [train/ — обучение NeuGN](reference/neugn-training-and-checkpoints.md)
- [Карта кода](reference/nsi-code-map.md)
- [Проект NSI: обучаемый порядок перебора в точном поиске подграфов](reference/nsi-project-overview.md)
- [queries/ — запросы Q](reference/query-generation-and-euler-encoding.md)
- [Терминология проекта](reference/subgraph-search-glossary.md)
- [tests/ — проверки этапов](reference/test-suite-and-invariants.md)

## Исследовательские идеи и литература

- [Селектор проверок на графах разного масштаба](research/check-selector-scaling-roadmap.md)
- [Идея 2: индуктивный кандидат-скоринг — дизайн](research/inductive-candidate-scoring-design.md)
- [Идея 2: трейд-офф «сила vs перенос» и выбранный путь](research/inductive-scoring-transfer-tradeoffs.md)
- [Литература по обучаемому subgraph matching — ключевые идеи](research/learned-subgraph-matching-literature.md)
- [Идеи для развития NeuGN](research/neugn-research-directions.md)
- [Маленький трансформер для выбора проверок](research/transformer-check-selection.md)

## Хронология проекта

- [Ход работ, часть 1](archive/project-log/2026-10-29-data-and-dfs-baseline.md)
- [Ход работ, часть 2](archive/project-log/2026-10-29-query-protocol-and-neugn-reproduction.md)
- [Ход работ, часть 3](archive/project-log/2026-10-30-probability-cost-ranking.md)
- [Синк 16–22 ноября 2026 · NeuGN и символьные отсечения](archive/project-log/2026-11-16-to-22-neugn-and-symbolic-pruning.md)

## Материалы презентаций

- [Бриф для презентации, часть 1: воспроизведение NeuGN](archive/presentations/neugn-reproduction-brief.md)
- [Бриф для презентации, часть 2: ранжирование по p/c без дообучения](archive/presentations/probability-cost-ranking-brief.md)
