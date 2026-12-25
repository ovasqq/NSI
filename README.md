# Графовый селектор точных проверок

Графовая модель оценивает остаточную задачу и выбирает продолжение поиска, локальную проверку или FULL. В протоколе есть сравнение с заданными политиками и проверка на Classic.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_graph_check_selector.sh
```

- [`launch_graph_check_selector.sh`](experiments/launch_graph_check_selector.sh)

## Результаты и материалы

Результат проверяется по числу закрытых ветвей и времени всей попытки с учётом инференса.

- [Графовый селектор точных проверок](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/graph-check-selector-server.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
