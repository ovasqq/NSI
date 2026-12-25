# DBLP · пилот селектора ветвей

Первые пилоты выбора проверок в DFS на DBLP. Ветка также содержит Paper NeuGN для сравнительного прогона на Hamster и WikiCS.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_branch_selector.sh
bash experiments/launch_neugn_small_graphs.sh
```

- [`launch_branch_selector.sh`](experiments/launch_branch_selector.sh)
- [`launch_neugn_small_graphs.sh`](experiments/launch_neugn_small_graphs.sh)

## Результаты и материалы

На DBLP селектор сократил объём DFS с 17,56 до 10,64 млн шагов и решил 716 из 960 попыток против 672 у DFS. Полный прогон занял 622,3 с против 602,8 с у DFS.

- [DBLP 48/64. Результаты замера селектора в шагах](https://github.com/ovasqq/NSI/blob/docs/research/documentation/DBLP_BRANCH_SELECTOR_BENCH_RESULTS.md)
- [NeuGN. Аудит базовой линии на WikiCS и LastFM](https://github.com/ovasqq/NSI/blob/docs/research/documentation/experiments/comparison/neugn-paper-baseline-audit.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
