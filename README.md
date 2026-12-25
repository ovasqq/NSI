# WikiCS · модель ценности состояния

Модель оценивает остаточную стоимость продолжения из полного отображения. Разметка использует точное поисковое продолжение. Эвристика и модель сравниваются на общем генераторе ходов.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
GPU=0 TAG=wikics_state_value_128_repro bash experiments/launch_wikics_state_value.sh
```

- [`launch_wikics_state_value.sh`](experiments/launch_wikics_state_value.sh)

## Результаты и материалы

В CPU-пилоте медианный FMS среди успехов составил 104,5 у модели и 116 у эвристики. На общих успехах медиана парного отношения FMS равна 1,0. Среднее время составило 120,1 против 92,2 мс. Серверная серия завершила 1728 парных попыток в `/raid/ovasqq/neugn-runs/wikics_state_value_128/results`.

- [WikiCS. Модель ценности отображения](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/state-value-dexter.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
