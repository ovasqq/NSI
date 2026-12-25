# WikiCS · селекторы точных доказательств

Сравниваются выбор фрагмента и момент проверки через MLP, дерево, указатель на вершины и эвристики. Решатель проверяет Hall, цепочки, треугольники и звёзды по точным остаточным доменам.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
python -m experiments.benchmark_fragment_portfolio --sizes 24 32 40 --test-sizes 28 36 44 --train 27 --validation 10 --test 12 --seed 90457 --out runs/proof-menu
python -m experiments.benchmark_bit_proofs --out runs/bit-proofs
```

- [`benchmark_fragment_portfolio.py`](experiments/benchmark_fragment_portfolio.py)
- [`benchmark_bit_proofs.py`](experiments/benchmark_bit_proofs.py)

## Результаты и материалы

В одном битовом банке MLP сократила число назначений на 16%. Для сквозного времени обучаемый выбор не показал устойчивого выигрыша. FMS и стоимость точного доказательства отсутствия вложения учитываются отдельно.

- [Селекторы точных доказательств для фиксированного G](https://github.com/ovasqq/NSI/blob/docs/research/documentation/experiments/comparison/fragment-proof-selectors.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
