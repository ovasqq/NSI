# WikiCS · старт, одиночный ход и пивоты

Заново обученные эмбеддинги используются для старта и выбора одиночных ходов. Сравниваются одинаковые старты и продолжения с пивотами, без них и с образами пивотов из проверенного вложения. Точная проверка подтверждает итоговое сопоставление.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
GPU=0 TAG=wikics_single_mapping_128_repro bash experiments/launch_wikics_single_mapping.sh
```

- [`launch_wikics_single_mapping.sh`](experiments/launch_wikics_single_mapping.sh)

## Результаты и материалы

Завершены 1728 основных и 1419 диагностических попыток. В `/raid/ovasqq/neugn-runs/wikics_single_mapping_128/analysis.tar.gz` собраны парный FMS, расстояние до ближайшего известного вложения, совместимость масок пивотов и аудит первых ходов.

- [WikiCS. Серверный эксперимент с обучаемым стартом, шагом и пивотами](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/single-mapping-server.md)
- [Обучаемый старт и обучаемый шаг](https://github.com/ovasqq/NSI/blob/docs/research/documentation/research/learned-mapping-start-and-step.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
