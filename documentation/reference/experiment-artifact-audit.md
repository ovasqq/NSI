# Проверка артефактов экспериментов

Проверены относительные ссылки в Markdown и содержимое доступных JSON и JSONL. Для результатов вне репозитория сверены имена архивов, пути внутри них и возможность прочитать записи. Готовые результаты, параметры воспроизведения и ожидаемые выходы будущего прогона имеют разные статусы.

Все 12 прямых ссылок на JSON и JSONL открываются в текущем рабочем дереве. Из них Git отслеживает только `experiments/results/wikics_full_depth_cpu/test_records.jsonl`. Остальные 11 ссылок зависят от локальных артефактов в `experiments/results/`: три файла протоколов DBLP, три файла пилотов Hamster и пять файлов сравнения архитектур и покрытия WikiCS. Чтобы ссылки открывались в свежем клоне, понадобятся эти артефакты по тем же путям.

## Архивы последних сравнений

| Эксперимент | Архив | Что смотреть |
| --- | --- | --- |
| [Достраивание вложения на WikiCS 16/24 и DBLP‑64](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/completion/graph-completion-results.md) | `wikics-reports.tar.gz` и `dblp_proxy15-reports.tar.gz` | `revision.txt`, `settings.json`, `training.json` и `teacher-summary.json`, 1536 и 768 записей соответственно в `records.jsonl`, агрегаты в `summary.json` |
| [DBLP FMS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/paper-neugn-vs-dfs-results.md) | `dblp_fms_paper_9pbfxWsx_reports.tar.gz` | `manifest.json`, `queries.json`, `summary.json`, `records.jsonl`, `run.log`, `exit_code` |
| [Момент вызова на WikiCS и NELL](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/proof-gate-and-fragment-server-results.md) | `proof_gate_suite_c0N9QUT7_json.tar.gz` | `manifest.json`, `summary.json` и `records.jsonl` в каталогах этапов |
| [Выбор фрагментов на DBLP](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/proof-gate-and-fragment-server-results.md) | `proof_fragments_retry_dOq6UuEA_reports.tar.gz` | `dblp/test.json`, `dblp/fragment_audit.json`, `dblp/label_counts.json` |
| [WikiCS и LastFM](../experiments/comparison/neugn-paper-baseline-audit.md) | `neugn-paper-baseline-audit.tar.gz` | По графу и конфигурации сохранены `queries.json`, `summary.json` и `records.jsonl` |
| [Локальный пилот Classic](../experiments/comparison/pathlad-plus-classic-pilot.md) | `pathlad-classic-paired-results.tar.gz` | `classic-1s/` и `phase-5s/`, в каждом есть сводка и записи |
| [C++ DFS и обучаемый вызов](../experiments/comparison/cpp-dfs-proof-gate.md) | `cpp-dfs-proof-gate-results.tar.gz` | `classic-base-1s.jsonl`, `pilot-3x/summary.json`, `pilot-3x/records.jsonl` |
| [C++ DFS на исключённых семействах](../experiments/comparison/cpp-proof-gate-held-out-families.md) | `cpp-proof-held-out-families.tar.gz` | `pairs.json`, модели по семействам, записи пилота |
| [Пять методов на Classic, 15-минутный пилот](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/classic/pathlad-five-15min-results.md) | `pathlad-five-15min-reports.tar.gz` | Все 340 попыток в `records.jsonl` и `runs.sqlite`, а также `summary.json`, `manifest.json`, `bank.json`, `calibration.json` и `progress.json` |

Доступные архивы относятся к перечисленным сериям. [Протокол пяти методов](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/classic/pathlad-five-server-protocol.md) · [Карта веток](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md)

## Подтверждённые источники DBLP

| Эксперимент | Архив в `~/Downloads` | Файлы внутри архива |
|---|---|---|
| [Ночной прогон с дообучением NeuGN](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/neugn-finetuning-and-selector-night-run.md) | `dblp_night_uO5v5B74.tar` | `run.log` с маркером завершения, `rank/selection.json`, `rank/best.pt`, `rank_comparison.json`, `calibration.json`, `after_test_large/summary.json` и 8 320 уникальных попыток в `after_test_large/trials.jsonl` |
| Валидация после дообучения | `dblp_validation_20261209-144550_reports.tar.gz` | `neugn/validation_comparison.json`, `selector/validation_comparison.json`, `selector/validation_labels.jsonl` |
| Проверка замороженного селектора | `dblp_selector_benchmark_20261209-193331_reports.tar.gz` | Каталог `dblp_selector_benchmark_20261209-193331/` с `test_summary.json`, `audit_summary.json`, 3840 строками в `test_queries.jsonl` и 2920 строками в `test_calls.jsonl` |
| Аудит FULL по глубинам | `dblp_full_depths_reports.tar.gz` | Каталог `dblp_full_depths_20261209-224031/` с `by_depth.json`, `by_depth.csv`, 160 строками в `queries.jsonl` и 6276 строками в `states.jsonl` |
| Абляция глубины и задержки FULL | `dblp_full_policies_reports.tar.gz` | Каталог `dblp_full_policies_20261210-001850/` с `summary.json`, `query_bank.json` и 7200 строками в `trials.jsonl` |
| Пилот совместного поиска | `dblp_joint_nSJxkNOn.tar.gz` | `dblp_joint_nSJxkNOn/results/{results.json,calibration.json,test_records.jsonl}` |
| Ранжирование и фильтр вызова в NeuGN | `dblp_neugn_gate_c8L8wBgG.tar.gz` | `results/{protocol.json,thresholds.json,attempts.jsonl}` |

## Подтверждённые источники NELL и WikiCS

| Эксперимент | Архив в `~/Downloads` | Проверенные материалы |
|---|---|---|
| NELL Frontier | `nell_frontier_q8WLSdGz_reports.tar.gz` | `results/complete.json`, по 57 600 строк в `query_records.jsonl` для dynamic, NeuGN и MLP, их `online_summary.json`, `audit_summary.json` и `summary.json` |
| WikiCS, совместный поиск | `wikics_joint_search_jNG8cO40.tar.gz` и `wikics_joint_search_SvKjkQeB.tar.gz` | `results/{results.json,calibration.json,test_records.jsonl}` соответственно на 120 и 640 запросах |
| WikiCS, указатель тройки | `wikics_triple_search_C9nT2pvn.tar.gz` | `results/{results.json,test_records.jsonl,selector_table.csv}` |
| WikiCS, проверки фрагментов | `wikics_fragment_20261118_191816.tar.gz` и `wikics_fragment_switch_20261119_002329_uQCw0F.tar.gz` | Протоколы и калибровка, тестовые JSON, включая три повтора переключателя |

## Несостыковки и неполные источники

- Документация называла аудит глубин DBLP незавершённым. Скачанный архив содержит завершённый результат A100. В частности, на глубине 32 после задержки 128 получено 17 доказательств из 43 выбранных состояний. В этой группе точная медиана сэкономленных шагов цензурирована на 30 000. [Аудит по глубине](../experiments/dblp/full-depth-proof-audit.md)
- У локального аудита DBLP исходный `protocol.json` описывает сбор разметки, а параметры отдельной калибровки диапазонов находятся в `ranges_protocol.json`. Теперь указаны оба источника. [Аудит и селектор](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/transformer-selector-design-and-training.md#локальный-аудит-на-cpu)
- Абляция `FULL` описывает исходный протокол на 160 запросах и расширенный завершённый прогон на 480. Числа в таблицах относятся к расширенному прогону. [Абляция FULL](../experiments/dblp/full-policy-depth-and-delay-ablation.md)
- Для старого `dblp_batch_sweep_khhBs8eW/batch_sweep.json` в документации есть значения из серверной консоли. Сам исходный JSON среди доступных файлов не найден. [Замеры GPU и батчей](../experiments/dblp/gpu-ac3-and-neugn-batch-benchmarks.md)
