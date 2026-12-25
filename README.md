# WikiCS · локальный ремонт отображений

Жадное приближение уточняется одиночными заменами или ремонтом блока перед DFS. Transformer ранжирует блоки и, в отдельном режиме, кандидатные образы. Сравнение включает эвристику, адаптивный DFS и NeuGN.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
python -m experiments.benchmark_embedding_repair --train-only --out runs/repair-train
```

- [`benchmark_embedding_repair.py`](experiments/benchmark_embedding_repair.py)

## Результаты и материалы

На основном CPU-банке эвристический ремонт блока дал медианный FMS 49,5 и 9,26 мс против 51 и 11,36 мс у Transformer выбора блоков. На трудном банке лучшую совокупность покрытия и FMS дал DFS с ранжированием по поддержкам.

- [Локальный ремонт вложения на WikiCS](https://github.com/ovasqq/NSI/blob/docs/research/documentation/experiments/comparison/embedding-repair-cpu.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
