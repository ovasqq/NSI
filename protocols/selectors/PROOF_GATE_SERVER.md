# WikiCS и NELL на GPU 0

> Снимок протокола из `4345baf`. [Оригинал в этой ревизии](https://github.com/ovasqq/NSI/blob/4345bafcd084b8c84994155ba33b9a02b7aed987/PROOF_GATE_SERVER.md)


Команды публикации выполняются на ноутбуке, обновление и прогоны — в терминале Dexter. `servers.md` запрещает подключение к Dexter из облачного окружения.

## Ноутбук

Скачайте `proof-gate-bdc0163.bundle`. Он содержит коммит эксперимента поверх опубликованной ветки `proof-gate` с базой `bdc0163`.

```bash
git switch proof-gate &&
git bundle verify "$HOME/Downloads/proof-gate-bdc0163.bundle" &&
git fetch "$HOME/Downloads/proof-gate-bdc0163.bundle" refs/heads/proof-gate-delivery &&
git merge --ff-only FETCH_HEAD &&
git push origin proof-gate
```

## Dexter

В рабочей копии со своими изменениями сначала сохраните их в отдельной ветке. Для чистой копии выполните

```bash
cd "$HOME/subgraph_isomorphism-git"
git fetch origin refs/heads/proof-gate:refs/remotes/origin/proof-gate
if git show-ref --verify --quiet refs/heads/proof-gate; then
  git switch proof-gate
else
  git switch -c proof-gate --track origin/proof-gate
fi
git pull --ff-only origin proof-gate
nvidia-smi -i 0
```

Когда GPU 0 свободен, запустите всю серию в одной сессии.

```bash
bash experiments/launch_proof_gate_suite.sh
```

Скрипт проверяет оба чекпойнта, выбирает физический GPU 0 по UUID и выполняет этапы последовательно. WikiCS по умолчанию использует `checkpoints/wikics/paper1000_seed0/model.pt`. NELL использует `neugn/model.pt` из прежнего запуска `nell_planetoid_gpu_selector_sAIrIzGU`. Пути можно задать переменными `WIKICS_CHECKPOINT` и `NELL_CHECKPOINT`. Переменная `PYTHON` заменяет `.venv-gpu/bin/python`. Команда `DRY_RUN=1 bash experiments/launch_proof_gate_suite.sh` печатает все вызовы с аргументами. Запуск одного графа задаётся переменной `GRAPH=wikics` или `GRAPH=nell_planetoid`.

## Что запускается

| Этап | Задача |
| --- | --- |
| `*_timing` | Сравнить правила момента вызова с фиксированным NeuGN отдельно для вынужденной цепочки, пары и портфеля. Для пары включены `topology` и `topology_gain`. На каждом графе свои обучающие, валидационные и тестовые запросы. |
| `*_cuts_sat` | Сравнить повторное использование доказательств и отсечение на предке. Тестовые SAT-запросы совпадают с тестом `*_timing`, включая тот же seed и пропуск первых 20 запросов каждого размера и плотности. |
| `*_extra_edges` | Сравнить завершённые SAT, UNSAT и остановки по бюджету на запросах с усиленными ограничениями. Добавление рёбер само по себе не устанавливает UNSAT. |
| `nell_odd_cycle` | Отдельно проверить структурный UNSAT на нечётных запросах в двудольном NELL. |

В каталоге `proof_gate_suite_*` под `/raid/ovasqq/neugn-runs` сохраняются SHA коммита и UUID GPU, отдельные логи и подкаталоги с `manifest.json`, `records.jsonl` и `summary.json`. У этапов выбора момента вызова также сохраняются `models.json` и `offline.json`. При ошибке скрипт завершает серию, сохраняя результаты уже пройденных этапов. [План экспериментов](https://github.com/ovasqq/NSI/blob/4345bafcd084b8c84994155ba33b9a02b7aed987/PROOF_GATE_EXPERIMENT_PLAN.md)
