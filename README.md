# NELL и DBLP · обучение и оценка NeuGN

Обучение NeuGN на размеченном NELL и сравнение поиска на NELL и DBLP Proxy15. В ветке также есть ранние ночные замеры выбора троек и подмножеств на WikiCS.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_nell_suite.sh
```

- [`launch_nell_suite.sh`](experiments/launch_nell_suite.sh)

## Результаты и материалы

Протокол задаёт исходные графы, банки, параметры обучения и режимы сравнения. Ночные опыты WikiCS описаны в отдельном отчёте.

- [NELL и DBLP. Протокол обучения и поиска](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/neugn/neugn-training-and-search-nell-dblp.md)
- [Ночное сравнение архитектур на WikiCS](https://github.com/ovasqq/NSI/blob/docs/research/documentation/experiments/wikics/check-selector-architecture-comparison.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
