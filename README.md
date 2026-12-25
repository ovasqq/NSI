# Серверные протоколы NSI

[Карта экспериментов](experiments.md) связывает ветки, SHA и точки входа. [Индекс лаунчеров](launchers.md) содержит ссылки на версии скриптов.

Из карты или протокола возьмите SHA и создайте под него отдельное рабочее дерево. Команды запуска выполняются в дереве с кодом эксперимента. Перед запуском проверьте GPU, граф и чекпойнт. Сохраните SHA и каталог результатов.

## Окружение Dexter

- [Работа с сервером Dexter](protocols/dexter/dexter-server-runbook.md) · `c87705d`

## Classic и PathLAD+

- [PathLAD+ и четыре варианта C++ DFS на Classic](protocols/classic/pathlad-five-server-protocol.md) · `ee5c8ed`
- [PathLAD+ против четырёх вариантов C++ DFS на Classic](protocols/classic/pathlad-five-15min-results.md) · `ee5c8ed`

## Символьные проверки

- [WikiCS и NELL на GPU 0](protocols/selectors/PROOF_GATE_SERVER.md) · `4345baf`
- [Серверные прогоны проверок на WikiCS, NELL и DBLP](protocols/selectors/proof-gate-and-fragment-server-results.md) · `ee5c8ed`
- [Серверный прогон политик проверок](protocols/selectors/check-policy-matrix-server.md) · `b204a50`
- [Графовый селектор точных проверок](protocols/selectors/graph-check-selector-server.md) · `e9c1d81`
- [GPU-проверки на Hamster и WikiCS](protocols/selectors/gpu-check-selectors-hamster-wikics.md) · `1819cac`
- [Стоимость решения о проверке в одном узле DFS](protocols/selectors/dfs-check-decision-latency.md) · `1819cac`

## NeuGN

- [NELL и DBLP. Протокол обучения и поиска](protocols/neugn/NELL_DBLP_BENCH.md) · `598f51f`
- [NELL и DBLP. Протокол обучения и поиска](protocols/neugn/neugn-training-and-search-nell-dblp.md) · `1819cac`

## NELL

- [NELL Frontier. Результаты `nell_frontier_q8WLSdGz`](protocols/nell/frontier-check-policies-results.md) · `c87705d`

## DBLP

- [DBLP. NeuGN Paper против DFS на первом вложении](protocols/dblp/paper-neugn-vs-dfs-results.md) · `ee5c8ed`
- [DBLP · масштабирование поиска и обучаемых проверок](protocols/dblp/search-and-check-scaling-protocol.md) · `1819cac`
- [DBLP. Дообучение NeuGN и ночное сравнение селекторов](protocols/dblp/neugn-finetuning-and-selector-night-run.md) · `1819cac`
- [DBLP. NeuGN, момент вызова FULL и выбор фрагмента](protocols/dblp/neugn-and-fragment-followup.md) · `1819cac`
- [DBLP. Аудит проверок и самостоятельный Transformer-селектор](protocols/dblp/transformer-selector-design-and-training.md) · `1819cac`

## WikiCS

- [Переключение глубоких проверок на WikiCS](protocols/wikics/deep-fragment-switch-protocol.md) · `1819cac`
- [WikiCS — совместное ранжирование и выбор проверок на всей глубине DFS](protocols/wikics/joint-ranking-and-checks-protocol.md) · `1819cac`
- [Передача контекста по NeuGN и остаточному Transformer](protocols/wikics/residual-pair-transformer-handoff.md) · `1819cac`
- [WikiCS · обучение выбора тройки для доказательства противоречия](protocols/wikics/triple-and-subset-selector-training.md) · `1819cac`
- [WikiCS · обучение выбора тройки для доказательства противоречия](protocols/wikics/WIKICS_TRIPLE_SEARCH.md) · `1819cac`

## Достраивание вложений

- [Достраивание вложения на WikiCS и DBLP‑64](protocols/completion/graph-completion-results.md) · `1819cac`

## Полные отображения

- [WikiCS. Модель ценности отображения](protocols/mapping/state-value-dexter.md) · `af7af58`
- [WikiCS. Лучевой поиск по полным отображениям](protocols/mapping/mapping-beam-dexter.md) · `0d3be83`
- [WikiCS. Серверный эксперимент с обучаемым стартом, шагом и пивотами](protocols/mapping/single-mapping-server.md) · `ec734f4`
- [WikiCS-32. Проверка длительного обучения одиночных ходов](protocols/mapping/single-mapping-long.md) · `c87705d`

## Исторические инструкции

Ранние варианты команд запуска доступны в исходных ревизиях.
- [`CHECK_LATENCY_RUN.md`](https://github.com/ovasqq/NSI/blob/e8b9a40fc0ce00ca1a05c97da3e4e4b6dd0096a3/CHECK_LATENCY_RUN.md)
- [`DBLP_SCALING_EXPERIMENT.md`](https://github.com/ovasqq/NSI/blob/e8b9a40fc0ce00ca1a05c97da3e4e4b6dd0096a3/DBLP_SCALING_EXPERIMENT.md)
- [`FRAGMENT_SWITCH_RUN.md`](https://github.com/ovasqq/NSI/blob/e8b9a40fc0ce00ca1a05c97da3e4e4b6dd0096a3/FRAGMENT_SWITCH_RUN.md)
- [`GPU_SELECTOR_PILOT.md`](https://github.com/ovasqq/NSI/blob/e8b9a40fc0ce00ca1a05c97da3e4e4b6dd0096a3/GPU_SELECTOR_PILOT.md)
- [`WIKICS_JOINT_SEARCH_PLAN.md`](https://github.com/ovasqq/NSI/blob/e8b9a40fc0ce00ca1a05c97da3e4e4b6dd0096a3/WIKICS_JOINT_SEARCH_PLAN.md)
- [`WIKICS_ARCHITECTURE_NIGHT.md`](https://github.com/ovasqq/NSI/blob/598f51fed598e1388c62a5d82910f2a64fd79e23/WIKICS_ARCHITECTURE_NIGHT.md)
- [`DBLP_BRANCH_SELECTOR_BENCH_RESULTS.md`](https://github.com/ovasqq/NSI/blob/c0908c6895f9d4ea1ba6049517bcb27893db285a/documentation/DBLP_BRANCH_SELECTOR_BENCH_RESULTS.md)
