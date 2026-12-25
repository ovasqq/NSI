# WikiCS и DBLP-64 · достраивание вложений

Графовый энкодер и обучаемый декодер предлагают продолжения частичных отображений. Точный DFS проверяет варианты и служит резервным путём.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_completion.sh
```

- [`launch_completion.sh`](experiments/launch_completion.sh)

## Результаты и материалы

В опубликованном замере модель с лучом ширины 1 нашла столько же вложений, сколько DFS. Среднее время выросло с 50,6 до 68,4 мс на WikiCS и с 1121,8 до 1195,1 мс на DBLP-64.

- [Достраивание вложения на WikiCS и DBLP‑64](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/completion/graph-completion-results.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
