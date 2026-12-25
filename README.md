# WikiCS · вызов проверки вынужденной цепочки

Эксперимент добавляет замороженные представления NeuGN к признакам состояния, по которым селектор решает, делать ли точную проверку вынужденных назначений.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_wikics_neugn_forced_gate.sh
```

- [`launch_wikics_neugn_forced_gate.sh`](experiments/launch_wikics_neugn_forced_gate.sh)

## Результаты и материалы

Сравнение учитывает время инференса и проверки, назначения DFS и покрытие при общем бюджете.

- [Серверные прогоны проверок на WikiCS, NELL и DBLP](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/proof-gate-and-fragment-server-results.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
