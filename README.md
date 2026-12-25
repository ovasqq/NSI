# NSI · поиск вложений подграфов

Базовый код точного поиска и воспроизведения NeuGN. Основная серия этой ветки — NELL Frontier. В ней сравниваются ранжирование кандидатов, выбор проверок и контрфактическое переигрывание решений DFS.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_nell_frontier.sh
```

- [`launch_nell_frontier.sh`](experiments/launch_nell_frontier.sh)

## Результаты и материалы

Сводка по 20 режимам и трём ранжировщикам приведена в отчёте NELL Frontier. Код по папкам: [поиск](search/), [модели](models/), [обучение](train/), [данные](data/), [запросы](queries/), [замеры](experiments/) и [тесты](tests/).

- [NELL Frontier. Результаты `nell_frontier_q8WLSdGz`](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/nell/frontier-check-policies-results.md)
- [Карта кода](https://github.com/ovasqq/NSI/blob/docs/research/documentation/reference/nsi-code-map.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
