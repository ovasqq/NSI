# WikiCS и NELL на GPU 0

Код уже опубликован в `proof-gate`. Для воспроизведения исходной серии из отчёта можно зафиксировать её SHA `29b40a4`. Актуальная версия ветки также включает более поздние эксперименты выбора фрагментов. Команды на Dexter выполняет пользователь. [Карта веток](documentation/git-branches.md) · [Отчёт по прогону](documentation/experiments/comparison/proof-gate-and-fragment-server-results.md)

## Dexter

Первый запуск в отдельном рабочем дереве.

```bash
cd "$HOME/subgraph_isomorphism-git" &&
git fetch origin refs/heads/proof-gate:refs/remotes/origin/proof-gate &&
git worktree add --detach "$HOME/subgraph_isomorphism-proof-gate" origin/proof-gate &&
nvidia-smi -i 0
```

В этом дереве должны быть доступны данные WikiCS и NELL. Если они лежат в `data/raw` основной копии, можно добавить ссылку при подготовке дерева. Команда `ln -sT` остановится, если целевой путь уже занят.

```bash
ln -sT "$HOME/subgraph_isomorphism-git/data/raw" \
  "$HOME/subgraph_isomorphism-proof-gate/data/raw"
```

Когда GPU 0 свободен, запустите всю серию в одной сессии.

```bash
tmux new -s proof-gate -c "$HOME/subgraph_isomorphism-proof-gate" \
  'PYTHON="$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python" WIKICS_CHECKPOINT="$HOME/subgraph_isomorphism-git/checkpoints/wikics/paper1000_seed0/model.pt" bash experiments/launch_proof_gate_suite.sh'
```

Скрипт проверяет оба чекпойнта, выбирает физический GPU 0 по UUID и выполняет этапы последовательно. NELL по умолчанию использует `neugn/model.pt` из прежнего запуска `nell_planetoid_gpu_selector_sAIrIzGU`. Переопределить пути можно переменными `WIKICS_CHECKPOINT` и `NELL_CHECKPOINT`. Команда `DRY_RUN=1 bash experiments/launch_proof_gate_suite.sh` печатает все вызовы с аргументами. Запуск одного графа задаётся переменной `GRAPH=wikics` или `GRAPH=nell_planetoid`.

## Что запускается

| Этап | Задача |
| --- | --- |
| `*_timing` | Сравнить правила момента вызова с фиксированным NeuGN отдельно для вынужденной цепочки, пары и портфеля. Для пары включены `topology` и `topology_gain`. На каждом графе свои обучающие, валидационные и тестовые запросы. |
| `*_cuts_sat` | Сравнить повторное использование доказательств и отсечение на предке. Тестовые SAT-запросы совпадают с тестом `*_timing`, включая тот же seed и пропуск первых 20 запросов каждого размера и плотности. |
| `*_extra_edges` | Сравнить завершённые SAT, UNSAT и остановки по бюджету на запросах с усиленными ограничениями. Добавление рёбер само по себе не устанавливает UNSAT. |
| `nell_odd_cycle` | Отдельно проверить структурный UNSAT на нечётных запросах в двудольном NELL. |

В каталоге `proof_gate_suite_*` под `/raid/ovasqq/neugn-runs` сохраняются SHA коммита и UUID GPU, отдельные логи и подкаталоги с `manifest.json`, `records.jsonl` и `summary.json`. У этапов выбора момента вызова также сохраняются `models.json` и `offline.json`. При ошибке скрипт завершает серию, сохраняя результаты уже пройденных этапов. [План экспериментов](PROOF_GATE_EXPERIMENT_PLAN.md)
