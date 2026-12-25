# Ранний снимок экспериментов NSI

Общий снимок до ветки proof-gate. В нём собраны CPU/GPU-пилоты, банки запросов, замеры NeuGN и первые обучаемые селекторы проверок на Hamster, WikiCS, NELL и DBLP.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_neugn_small_graphs.sh
```

- [`launch_neugn_small_graphs.sh`](experiments/launch_neugn_small_graphs.sh)

## Результаты и материалы

Отчёты и сверенные артефакты перечислены в аудите. Дальнейшие серии выделены в отдельные ветки в карте экспериментов.

- [Проверка артефактов экспериментов](https://github.com/ovasqq/NSI/blob/docs/research/documentation/reference/experiment-artifact-audit.md)
- [GPU-проверки на Hamster и WikiCS](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/gpu-check-selectors-hamster-wikics.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
