# Classic · PathLAD+ и четыре конфигурации C++ DFS

Общий протокол для PathLAD+ и сочетаний CPU/CUDA с эвристическим/обучаемым вызовом проверок. Пилот фиксирует прогресс и сохраняет отдельные попытки в SQLite.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_pathlad_five.sh
```

- [`launch_pathlad_five.sh`](experiments/launch_pathlad_five.sh)

## Результаты и материалы

Отдельный отчёт содержит результаты 15-минутного профиля по пяти методам и ограничения этого сравнения.

- [PathLAD+ и четыре варианта C++ DFS на Classic](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/classic/pathlad-five-server-protocol.md)
- [PathLAD+ против четырёх вариантов C++ DFS на Classic](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/classic/pathlad-five-15min-results.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
