# WikiCS · лучевой поиск по полным отображениям

Луч проходит по полным инъективным отображениям с соблюдением меток и исходных доменов. Соседи строятся заменой образа, обменом или парой замен. Transformer учится предсказывать стоимость продолжения по траекториям эвристического луча. В тесте обе политики получают одинаковые старт, ширину и бюджеты.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
GPU=0 TAG=wikics_mapping_beam_128_repro bash experiments/launch_wikics_mapping_beam.sh
```

- [`launch_wikics_mapping_beam.sh`](experiments/launch_wikics_mapping_beam.sh)

## Результаты и материалы

Серверная серия завершила 432 попытки. В `/raid/ovasqq/neugn-runs/wikics_mapping_beam_128/results` сохраняются сводка, FMS, записи по запросам и журнал обучения. Исчерпание луча оставляет запрос нерешённым.

- [WikiCS. Лучевой поиск по полным отображениям](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/mapping-beam-dexter.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
