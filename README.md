# CPU · обучаемое управление точным поиском

Три места для обучаемого решения: пробы перед выбором кандидата, переключение стратегии DFS, выбор нативного решателя. Верификацию выполняет выбранный точный решатель.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
python -m experiments.benchmark_branch_guide --suite wikics --train 48 --validation 16 --test 24 --repeats 3 --seconds .30 --out runs/wikics-branch
python -m experiments.benchmark_search_portfolio --help
python -m experiments.benchmark_engine_guide --help
```

- [`benchmark_branch_guide.py`](experiments/benchmark_branch_guide.py)
- [`benchmark_search_portfolio.py`](experiments/benchmark_search_portfolio.py)
- [`benchmark_engine_guide.py`](experiments/benchmark_engine_guide.py)

## Результаты и материалы

На сложном банке WikiCS фиксированное действие после пробы дало 411 вложений за 8,10 с, модель — 411 за 8,36 с. На Classic выбор решателя сетью улучшил результат относительно отдельных решателей в пилоте, а в повторе был близок к дереву глубины 2.

- [Обучаемое управление точным поиском вложения](https://github.com/ovasqq/NSI/blob/docs/research/documentation/experiments/comparison/neurosymbolic-search-guide.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
