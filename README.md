# DBLP · Paper NeuGN против адаптивного DFS

Сравнение первого вложения на запросах DBLP размеров 24 и 32. Ранжирование Paper NeuGN сопоставляется с динамическим выбором очередной вершины и кандидатов в DFS.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_dblp_paper_vs_dfs.sh
```

- [`launch_dblp_paper_vs_dfs.sh`](experiments/launch_dblp_paper_vs_dfs.sh)

## Результаты и материалы

Отчёт показывает время, покрытие и шаги, включая результаты на общих успешных запросах.

- [DBLP. NeuGN Paper против DFS на первом вложении](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/dblp/paper-neugn-vs-dfs-results.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
