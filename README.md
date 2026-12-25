# CPU · битовые домены и порядок поиска

Сравнение динамического Python DFS с битовыми доменами, возвратом по конфликту, мемоизацией и эвристиками выбора образа на WikiCS и Classic.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
python -m experiments.benchmark_cpu_search --suite wikics --count 16 --repeats 3 --seed 92071 --seconds .4 --modes dfs bits bits-jump bits-degree bits-degree-jump bits-restart --out runs/cpu-wikics-confirm
```

- [`benchmark_cpu_search.py`](experiments/benchmark_cpu_search.py)

## Результаты и материалы

На WikiCS порядок по степени с битовыми доменами нашёл 288 из 288 вложений за 1,75 с суммарно. Исходный DFS нашёл 282 за 10,65 с. Результаты Classic и команды для точного воспроизведения есть в отчёте.

- [CPU-пилоты поиска первого вложения](https://github.com/ovasqq/NSI/blob/docs/research/documentation/experiments/comparison/cpu-search-research.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
