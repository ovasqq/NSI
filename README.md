# WikiCS-32 · 1000 эпох со свежими запросами

Генератор создаёт новую порцию запросов на каждой эпохе. По умолчанию это 240 запросов для инициализатора и 96 для политики хода. Валидация и тест фиксированы. По отпечаткам исключаются отложенные и уже использованные запросы.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
GPU=0 TAG=wikics_single_mapping_32_online_e1000_repro bash experiments/launch_wikics_single_mapping_long.sh --online
```

- [`launch_wikics_single_mapping_long.sh`](experiments/launch_wikics_single_mapping_long.sh)

## Результаты и материалы

Аудит сохраняет отпечатки и время генерации в `online-epochs.jsonl.gz`. При возобновлении используются тот же тег и `--online`. Итоги онлайн-прогона в этой ветке пока не опубликованы.

- [WikiCS-32. Проверка длительного обучения одиночных ходов · онлайн-режим](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/single-mapping-long.md#онлайн-режим)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
