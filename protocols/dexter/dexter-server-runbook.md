# Работа с сервером Dexter

> Снимок протокола из `c87705d`. [Оригинал в этой ревизии](https://github.com/ovasqq/NSI/blob/c87705d1ec2ba7a791d41492e2caaa4c0b9af08e/documentation/guides/dexter-server-runbook.md)


Ветку и лаунчер выбирайте по [карте веток](https://github.com/ovasqq/NSI/blob/c87705d1ec2ba7a791d41492e2caaa4c0b9af08e/documentation/git-branches.md). Отчёты по экспериментам собраны в [оглавлении](https://github.com/ovasqq/NSI/blob/c87705d1ec2ba7a791d41492e2caaa4c0b9af08e/documentation/index.md).

## Кто выполняет серверные действия

Пользователь явно попросил агента самостоятельно не подключаться к Dexter. Это ограничение действует на SSH, scp, удалённый запуск, остановку процессов и мониторинг через любые инструменты.

Агент читает и меняет локальный код, проверяет его локально, анализирует скачанные пользователем архивы, составляет команды и объясняет результаты. Пользователь запускает команды на сервере и передаёт вывод. Если пользователь позже явно изменит это правило, учитывать новое разрешение в его указанном объёме.

Сервер общий. Выбор GPU в одном из старых сообщений не подтверждает его текущую доступность. Перед запуском пользователь проверяет загрузку. Существующие чужие процессы, окружения, данные и GPU-настройки не трогать. Останавливать свой foreground-процесс можно Ctrl+C. Перед командами с PID необходимо установить, что процесс принадлежит этому прогону пользователя.

## Адреса и пути

| Объект | Путь или значение |
| --- | --- |
| SSH | `ovasqq@195.70.199.18` |
| Имя машины | `Dexter-DGX-Station-A100` |
| Ключ на ноутбуке пользователя | `~/.ssh/id_ed25519_server` |
| Репозиторий на ноутбуке | `/Users/ovasqq/subgraph_isomorphism` |
| Репозиторий GitHub | `https://github.com/ovasqq/NSI.git` |
| Серверная рабочая папка | `~/subgraph_isomorphism-git` |
| Абсолютный путь из серверного traceback | `/raid/ovasqq/subgraph_isomorphism-git` |
| Python с CUDA | `~/subgraph_isomorphism-git/.venv-gpu/bin/python` |
| Корень больших прогонов | `/raid/ovasqq/neugn-runs` |
| WikiCS | `data/raw/wikics.json` относительно репозитория |
| Исходный checkpoint WikiCS | `checkpoints/wikics/paper1000_seed0/model.pt` |
| Абсолютный путь checkpoint из серверного запуска | `/raid/ovasqq/subgraph_isomorphism-git/checkpoints/wikics/paper1000_seed0/model.pt` |
| Источник тестовых запросов и протокола | `/raid/ovasqq/neugn-runs/wikics_deep_ac3_20261118_140911` |
| Старые результаты FMS | `experiments/results/` в репозитории |
| Локальный Python для тестов | `.venv/bin/python` |

Окружение `.venv-gpu` уже работало с A100 и проверено настоящей операцией CUDA. В начале сессии использовалась CPU-сборка torch, и CUDA была недоступна. Не заменять рабочий GPU-Python на произвольный python. Версия CUDA в nvidia-smi описывает возможности драйвера и сама по себе не подтверждает CUDA-сборку torch.

На сервере несколько устройств, включая A100 80 ГБ и display-GPU. Для пилота PathLAD+ выбран физический GPU 0. Перед каждым запуском проверьте загрузку нужного устройства через `nvidia-smi`.

Секретные ключи и passphrase остаются у пользователя. Для диагностики их содержимое не требуется.

## Обычный рабочий процесс

1. Выберите ветку и лаунчер по [карте веток](https://github.com/ovasqq/NSI/blob/c87705d1ec2ba7a791d41492e2caaa4c0b9af08e/documentation/git-branches.md).
2. Проверьте локальный diff и тесты. В коммит включайте явный список файлов эксперимента. Публикуйте проверенный коммит в согласованную ветку.
3. На Dexter выполните `git fetch` и подготовьте отдельное рабочее дерево. Для уже чистой копии на нужной ветке подходит `git pull --ff-only`.
4. Запустите эксперимент в `tmux`, укажите рабочий Python, GPU и каталог вывода.
5. Сохраните SHA из `git rev-parse HEAD` рядом с результатами и скачайте отчёты для анализа.

Пользователь может поручить агенту commit и push в GitHub. Подключение к Dexter и его команды по-прежнему выполняет пользователь.

### Отдельное рабочее дерево

Если `git switch` сообщает, что переключение перезапишет локальные правки или незатреканные результаты, Git остановился до смены ветки. Создайте отдельное дерево из опубликованного коммита. Пример для первого запуска PathLAD+.

```bash
cd "$HOME/subgraph_isomorphism-git" &&
git fetch origin refs/heads/pathlad-five:refs/remotes/origin/pathlad-five &&
git worktree add --detach "$HOME/subgraph_isomorphism-pathlad-five" origin/pathlad-five
```

Если дерево уже создано, для новой ревизии обновите только его после завершения запущенного в нём эксперимента. Сначала посмотрите `git status --short` в этом дереве. Следующие команды рассчитаны на чистую копию.

```bash
cd "$HOME/subgraph_isomorphism-git" &&
git fetch origin refs/heads/pathlad-five:refs/remotes/origin/pathlad-five &&
git -C "$HOME/subgraph_isomorphism-pathlad-five" switch --detach origin/pathlad-five
```

Рабочее дерево получает файлы из Git. Для существующего CUDA-окружения передайте абсолютный путь через `PYTHON`. Если лаунчер использует локальные графы или чекпойнты, проверьте их расположение по протоколу ветки. Замер PathLAD+ подготавливает авторский Classic сам. [Команда запуска и просмотр прогресса](../classic/pathlad-five-server-protocol.md#запуск-на-dexter)

## Подключение и tmux

Все блоки серверного доступа в этом документе предназначены пользователю.

На ноутбуке:

```bash
ssh -o IdentitiesOnly=yes -i ~/.ssh/id_ed25519_server   ovasqq@195.70.199.18
```

На сервере посмотреть сессии и при необходимости создать новую:

```bash
tmux ls
tmux new -s neugn-pair
```

Для возвращения к существующей сессии:

```bash
tmux attach -t neugn-pair
```

Ранее использовалось имя `neugn-gpu`, фактическое имя смотрится через tmux ls. Не создавать вложенную tmux-сессию, если уже находимся внутри нужной.

Отсоединение — Ctrl+B, затем D. На Mac это Control, а не Command. Отсоединение сохраняет работающий процесс. Ctrl+C останавливает foreground-команду. Выход из SSH и уничтожение tmux-сессии имеют разные последствия. Не советовать tmux kill-session для сохранения незавершённого обучения.

## Проверка GPU и Python

На сервере:

```bash
cd ~/subgraph_isomorphism-git
nvidia-smi
PYTHON="$HOME/subgraph_isomorphism-git/.venv-gpu/bin/python"
GPU=0

export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

"$PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda); x=torch.ones(1, device="cuda:0"); print(torch.cuda.get_device_name(0), (x+1).item())'
```

После выбора физического GPU через CUDA_VISIBLE_DEVICES этот единственный видимый устройству Python GPU имеет индекс cuda:0. Аргумент Python для единственного видимого GPU — `--device cuda:0` независимо от его физического индекса.

Проверка UUID через nvidia-smi возвращает нужное устройство независимо от наличия display-GPU в общей нумерации.

## Launcher нового Transformer

`experiments/launch_pair_search.sh` переходит в корень репозитория, находит исходный WikiCS checkpoint по SHA-256 из SOURCE_RUN/protocol.json, копирует исходные query JSON и запускает обучение.

Поддерживаемые переменные окружения:

| Переменная | Смысл |
| --- | --- |
| GPU | Физический индекс GPU. По умолчанию в скрипте 4, в последних командах явно 2 |
| PYTHON | Python с torch CUDA. По умолчанию .venv-gpu/bin/python |
| SOURCE_RUN | Источник protocol.json и queries/. По умолчанию старый WikiCS deep-AC3 прогон |
| CHECKPOINT | Позволяет явно задать checkpoint учителя и baseline |
| TAG | Имя папки прогона |
| OUT | Внутренне вычисляется как /raid/ovasqq/neugn-runs/$TAG, внешнее значение скрипт не использует |

Launcher по умолчанию передаёт from-scratch, online-states, 1000 эпох, lr=0.0003, размеры 10 16 24 32 и 3 тестовых повтора. Дополнительные аргументы команды стоят в конце и могут переопределять значения обычных CLI-параметров.

Без явного TAG создаётся `wikics_pair_scratch1000_<дата>_<время>`. Для короткой диагностики нужно задавать собственное понятное имя. Имя не гарантирует, что обучение действительно длилось 1000 эпох, смотреть protocol.json.

### Новый короткий профиль

```bash
cd ~/subgraph_isomorphism-git
git pull --ff-only &&
GPU=2 TAG="wikics_pair_nlf_profile_$(date +%Y%m%d_%H%M%S)"   bash experiments/launch_pair_search.sh     --epochs 3 --phase profile --profile-training     --batch-size 128 --accumulate 2 --workers 4
```

Профиль генерирует 11 392 состояния на каждую эпоху. После обучения сохраняет training_progress.pt, protocol.json и timings.json, затем завершается. Калибровки, pair_transformer.pt и test_rep*/ в этом режиме нет.

Диагностический --profile-training синхронизирует CUDA на границах этапов. Для обычного обучения его можно отключить. Это допустимое изменение при resume.

### Длинный запуск с нуля

Последний разговор остановился перед решением продолжать ли долгое обучение. Для справки команда ниже запускает запрошенные 1000 эпох. При последнем диагностическом темпе это около 8,2 часа плюс последующие этапы.

```bash
cd ~/subgraph_isomorphism-git
git pull --ff-only &&
GPU=2 bash experiments/launch_pair_search.sh   --batch-size 128 --accumulate 2 --workers 4
```

### Продолжение существующего профиля

Сначала пользователь определяет точную папку:

```bash
ls -td /raid/ovasqq/neugn-runs/wikics_pair_nlf_profile_*/
```

Пример автоматического выбора самого нового совпадения:

```bash
cd ~/subgraph_isomorphism-git
TAG=$(basename "$(ls -td /raid/ovasqq/neugn-runs/wikics_pair_nlf_profile_*/ | head -n 1)")
test -s "/raid/ovasqq/neugn-runs/$TAG/training_progress.pt"

GPU=2 TAG="$TAG" bash experiments/launch_pair_search.sh   --resume --epochs 1000 --phase all   --batch-size 128 --accumulate 2 --workers 4
```

Самая новая папка может оказаться неудавшимся прогоном. Перед resume проверить training_progress.pt и последние training.jsonl. TAG должен относиться к нужному эксперименту. Точные теги последних успешных профилей в чат не передавались.

Epochs — итоговое количество эпох, а не число дополнительных эпох. После профиля из трёх эпох resume с epochs=1000 продолжит с четвёртой. Сохраняются model, optimizer и индекс завершённой эпохи. Состояние внутри незавершённой эпохи не сохраняется.

При resume можно менять физический batch_size, workers, accumulate, profile_training и итоговое epochs. Остальные параметры сверяются с сохранённым протоколом. Для test-only сверка строже и требует протокол калиброванного checkpoint. SOURCE_RUN и CHECKPOINT должны соответствовать исходному прогону.

Важно — run.log открывается через tee без -a. Повторный запуск в ту же папку перезапишет этот текстовый лог, training.jsonl дописывается. Если старый run.log нужен, перед resume пользователь может сохранить копию. Не менять эту особенность молча в новой инструкции или считать старый лог полным после resume.

### Фазы

| Значение phase | Что выполняется |
| --- | --- |
| all | Обучение, калибровка, тестирование |
| train | Обучение и калибровка с сохранением pair_transformer.pt |
| profile | Только обучение и диагностические файлы |
| test | Загрузка калиброванного pair_transformer.pt и тестирование |

Профильный checkpoint training_progress.pt и финальный калиброванный pair_transformer.pt имеют разное назначение. Phase=test не принимает training_progress.pt напрямую.

## Файлы результатов

| Файл | Содержимое |
| --- | --- |
| run.log | stdout/stderr запуска, TAG, путь checkpoint, commit, устройство |
| protocol.json | Параметры эксперимента и digest checkpoint, записывается при штатном завершении нужной фазы |
| training.jsonl | Отдельная JSON-строка на завершённую эпоху |
| training_progress.pt | Модель и optimizer последней завершённой эпохи, атомарное сохранение через .tmp |
| timings.json | Времена setup/обучения/калибровки |
| calibration.json | Проверенные пороги и выбранный результат, если выполнялась калибровка |
| pair_transformer.pt | Финальные веса и порог после калибровки |
| test_rep{1,2,3}/summary.csv | Агрегаты теста |
| test_rep*/size{10,16,24,32}_{dense,sparse}_{neugn,forward,manual_deep,pair_rank,pair_joint}.json | Записи по отдельным запросам |
| queries/size*.json | Использованные наборы запросов, скопированные из SOURCE_RUN |
| collection.json, traces.pt | Используются офлайн-веткой без online-states. В online-профиле их может не быть |

Тест по умолчанию содержит 640 запросов на режим в каждом повторе. Пять режимов, восемь групп, три повтора дают 120 JSON с тестовыми результатами и три CSV.

## Диагностика текущего процесса

Команды выполняет пользователь в другом серверном терминале, оставляя обучение в tmux.

```bash
RUN=$(ls -td /raid/ovasqq/neugn-runs/wikics_pair_nlf_profile_*/ | head -n 1)
tail -n 3 "$RUN/training.jsonl"
tail -n 20 "$RUN/run.log"
nvidia-smi
quota -s
df -h /raid/ovasqq
```

Если первая эпоха не закончилась, training.jsonl может отсутствовать. Смотреть run.log. Строки вида Epoch ... 1024/11392 states означают прогресс внутри эпохи.

input_wait_seconds измеряет ожидание и получение примеров в основном процессе. preparation_worker_seconds — сумма по параллельным задачам воркеров. Сумма CPU-времён может превышать wall time эпохи. При выключенном profile-training словарь stage_seconds пустой, остальные метрики сохраняются.

synchronized_timing=True означает диагностические CUDA-барьеры. stage_seconds — wall time этапов, а не чистое время GPU-ядер. padding_fraction показывает долю padding-позиций, её нельзя прямо объявлять долей потерянного времени.

## Скачивание на ноутбук

Архив пользователь создаёт на сервере, затем забирает на ноутбук. Список файлов зависит от выполненной фазы. Ниже профиль архивации без обязательного наличия test_rep*/.

На сервере, подставив нужный TAG:

```bash
TAG=имя_нужного_прогона
BASE=/raid/ovasqq/neugn-runs

tar -czf "$BASE/$TAG.logs.tar.gz" -C "$BASE/$TAG"   run.log protocol.json timings.json training.jsonl
```

Если процесс завершился аварийно и части файлов нет, сначала ls выбранной папки, затем перечислить реально существующие файлы. Не объявлять полный набор результатов готовым по наличию одной папки.

Для завершённого all-прогона:

```bash
tar -czf "$BASE/$TAG.results.tar.gz" -C "$BASE/$TAG"   run.log protocol.json timings.json training.jsonl calibration.json   test_rep1 test_rep2 test_rep3
```

На ноутбуке:

```bash
TAG=имя_нужного_прогона

scp -o IdentitiesOnly=yes -i ~/.ssh/id_ed25519_server   "ovasqq@195.70.199.18:/raid/ovasqq/neugn-runs/$TAG.logs.tar.gz"   ~/Downloads/
```

Для архива результатов заменить logs на results. Большие checkpoint добавлять отдельно, когда они действительно нужны для локального анализа или воспроизводимости. Для таблиц и графиков обычно достаточно JSON, CSV и логов.

Указывать весь удалённый путь в кавычках, особенно с wildcard. Каждый удалённый источник должен иметь полный префикс user@host:. В прошлой сессии неудачная команда scp привела к копированию только run.log.

## Известные ошибки и технические ограничения

- AttributeError cache_graph возник после неполного коммита зависимых файлов. Нужно синхронизировать весь патч, включая новые modules, а не исправлять вызов метода отдельно.
- CPU-сборка torch даёт CUDA unavailable при исправном nvidia-smi. Использовать рабочую .venv-gpu.
- В первых версиях поток был поштучным, затем частично батчевым. Сейчас QSExtractor, токены, отношения, head и loss обрабатываются батчем. Проверять commit перед сравнениями.
- Накопление градиентов и физический батч — разные параметры. 128 × 2 даёт эффективный батч 256. Замена 128 × 2 на 64 × 4 сохраняет этот размер при нехватке GPU-памяти.
- Проверка локального CPU smoke не подтверждает ускорение или потребление памяти на A100. Такие утверждения делать только по реальному серверному выводу.
- Если нужен короткий профиль, явно ставить phase=profile и epochs=3. Launcher без этих параметров запускает долгую цепочку.
- Вся работа этого серверного пайплайна использует уже имеющийся исходный NeuGN как teacher/baseline. From-scratch относится к новому остаточному Transformer.
- Текущее широкое расписание вызовов нового Transformer может сделать инференс дорогим. Его latency ещё нужно измерить до окончательных выводов.

## Что передать следующему агенту

Прочитать этот файл и [residual-pair-transformer-handoff.md](../wikics/residual-pair-transformer-handoff.md). Затем проверить локальный git status, фактические параметры CLI и имеющиеся скачанные результаты. Пользователь уже дал запрет на самостоятельное подключение к серверу. Локальные полезные действия выполнять автономно, серверные команды отдавать пользователю готовыми блоками.
