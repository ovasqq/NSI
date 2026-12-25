# DBLP · парный замер FMS

Сравнение адаптивного DFS, DFS с GQL-порядком и NeuGN с GQL-порядком и остаточными доменами. Добавлены дедлайн на запрос и возобновление замера.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_dblp_fms.sh
```

- [`launch_dblp_fms.sh`](experiments/launch_dblp_fms.sh)

## Результаты и материалы

Отчёт отделяет FMS на общих успехах от покрытия и времени. Дедлайн может менять набор успешных запросов.

- [DBLP. NeuGN Paper против DFS на первом вложении](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/paper-neugn-vs-dfs-results.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
