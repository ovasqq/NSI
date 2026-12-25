# Матрица политик вызова точных проверок

Сопоставление эвристических и обучаемых политик в сочетании с DFS и NeuGN на WikiCS и DBLP, а также с точными решателями Classic.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
bash experiments/launch_check_policy_matrix.sh
```

- [`launch_check_policy_matrix.sh`](experiments/launch_check_policy_matrix.sh)

## Результаты и материалы

Парные замеры ведутся раздельно по ранжировщикам и банкам. Сводка запуска учитывает FMS, вердикты и стоимость проверок.

- [Серверный прогон политик проверок](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/selectors/check-policy-matrix-server.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
