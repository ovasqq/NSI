# Точное отсечение · допуск и выбор фрагмента

На WikiCS и NELL сравнивается момент вызова проверки и повторное использование доказательств. На WikiCS и DBLP селектор дополнительно выбирает фрагмент. Закрытие ветви подтверждает точный решатель.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_proof_gate_suite.sh
bash experiments/launch_dblp_proof_fragments.sh
```

- [`launch_proof_gate_suite.sh`](experiments/launch_proof_gate_suite.sh)
- [`launch_dblp_proof_fragments.sh`](experiments/launch_dblp_proof_fragments.sh)

## Результаты и материалы

В отчёте отдельно приведены шаги, время и число доказательств по каждому графу. При редких доказательствах разметка использует отдельные проверки пригодности банка.

- [WikiCS и NELL на GPU 0](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/PROOF_GATE_SERVER.md)
- [Серверные прогоны проверок на WikiCS, NELL и DBLP](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/proof-gate-and-fragment-server-results.md)
- [Когда окупается вызов проверки](https://github.com/ovasqq/NSI/blob/docs/research/documentation/archive/legacy/PROOF_GATE_RESEARCH.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
