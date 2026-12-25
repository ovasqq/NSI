# WikiCS · история поиска по полным отображениям

Историческая ветка объединяет модель ценности с точным продолжением, лучевой поиск, одиночные ходы и пивоты, длительное обучение на фиксированном банке и онлайн-генерацию запросов.

## Запуск

Команды выполняются из рабочего дерева эксперимента. Для воспроизведения используйте SHA и параметры из протокола. Для нового серверного прогона задайте свободный GPU и уникальный тег, если его принимает лаунчер.

```bash
GPU=0 TAG=wikics_single_mapping_32_online_e1000_repro bash experiments/launch_wikics_single_mapping_long.sh --online
```

- [`launch_wikics_single_mapping_long.sh`](experiments/launch_wikics_single_mapping_long.sh)

## Результаты и материалы

Для воспроизведения отдельного этапа выберите соответствующий SHA в карте экспериментов. Текущая версия кода совпадает с `experiments/wikics-online-training`.

- [WikiCS. Модель ценности отображения](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/state-value-dexter.md)
- [WikiCS. Лучевой поиск по полным отображениям](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/mapping-beam-dexter.md)
- [WikiCS. Серверный эксперимент с обучаемым стартом, шагом и пивотами](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/single-mapping-server.md)
- [WikiCS-32. Проверка длительного обучения одиночных ходов](https://github.com/ovasqq/NSI/blob/docs/server-protocols/protocols/mapping/single-mapping-long.md)

[Карта экспериментов и SHA](https://github.com/ovasqq/NSI/blob/docs/server-protocols/experiments.md) · [Серверные протоколы](https://github.com/ovasqq/NSI/tree/docs/server-protocols) · [Отчёты и справочник](https://github.com/ovasqq/NSI/tree/docs/research)
