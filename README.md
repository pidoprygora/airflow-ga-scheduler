# 🧬 Лабораторна робота: Генетичні алгоритми

## 📋 Опис

Ця лабораторна робота демонструє практичне застосування генетичних алгоритмів (ГА) для розв'язання двох задач оптимізації:

1. **Оптимізація функції Розенброка** (безперервна оптимізація з бінарним кодуванням)
2. **Планування розкладу ETL в Airflow** (цілочисельне кодування розкладів)

## 🎯 Мета роботи

- Вивчити основні принципи роботи генетичних алгоритмів
- Реалізувати різні типи кодування хромосом (бінарне та перестановочне)
- Порівняти ефективність ГА на різних типах задач
- Візуалізувати процес еволюції та результати оптимізації

## 📁 Структура проекту

```
genetic_algorithm/
├── binary_ga.py                          # Бінарний ГА для оптимізації функцій
├── airflow_schedule_ga.py                # ГА для планування ETL розкладів (Airflow)
├── airflow_config_test.json              # Приклад складного конфігу DAG-ів і пулів
├── ga_airflow_schedule.json              # Зразок вихідного розкладу (JSON)
├── README.md                             # Цей файл
└── ga_rosenbrock_convergence.png         # Результати оптимізації Розенброка
```

---

## Планування розкладу ETL в Airflow

### Опис задачі

Підібрати стартові часи (зсуви у хвилинах) для DAG-ів у межах їхніх вікон запуску та частот, щоб мінімізувати конкуренцію за ресурси, порушення залежностей і SLA, зберігаючи задані обмеження (вікна, `pools`, `max_active_runs` неявно через ліміти пулів тощо).

### Особливості реалізації

#### 🧬 Кодування
- **Тип:** Цілочисельне кодування
- **Хромосома:** Вектор зсувів у хвилинах для кожного DAG: `offset_i ∈ [0, period_i-1]`

#### 🎯 Функція пристосованості (мінімізуємо штраф)
- Порушення вікон запуску (offset поза дозволеним інтервалом)
- Перевищення місткості пулів у хвилинній дискретизації доби
- Порушення залежностей (upstream не встиг завершитись)
- Порушення SLA-дедлайнів (якщо вказано)

#### 🔧 Генетичні оператори
- Турнірна селекція
- Рівномірний кросовер (uniform) з проєкцією у межі
- Мутація цілих: випадковий зсув ±k або рандомізація гена
- Елітизм + легкий repair у вікна запуску

#### 📊 Параметри алгоритму (типові)

| Параметр | Значення | Опис |
|----------|----------|------|
| `pop_size` | 150 | Розмір популяції |
| `generations` | 300-500 | Кількість поколінь |
| `pc` | 0.9 | Імовірність кросовера |
| `pm` | 0.2-0.3 | Імовірність мутації гена |
| `elite_size` | 3-5 | Кількість елітних особин |

### Простий приклад (мінімальний конфіг)

```json
{
  "dags": {
    "hourly_raw":         { "period_min": 60,   "window": [0, 60],    "duration": 8,   "pool": "io",      "weight": 1 },
    "transform_hourly":   { "period_min": 60,   "window": [10, 50],   "duration": 15,  "pool": "compute", "weight": 2, "deps": ["hourly_raw"] },
    "daily_snapshot":     { "period_min": 1440, "window": [120, 240], "duration": 45,  "pool": "db",      "weight": 2 },
    "daily_report":       { "period_min": 1440, "window": [360, 600], "duration": 20,  "pool": "compute", "weight": 3, "deps": ["transform_hourly", "daily_snapshot"], "sla_deadline": 660 }
  },
  "pools": { "io": 2, "compute": 2, "db": 1 }
}
```

Запуск на простому конфігу:

```bash
python airflow_schedule_ga.py --config airflow_config_simple.json --out ga_airflow_schedule.json
```

### Конфігурація DAG-ів (JSON)

Файл `airflow_config_test.json` містить складний приклад з різними періодами (15 хв, hourly, daily, weekly), залежностями та кількома пулами:

```json
{
  "dags": {
    "raw_ingest_hourly":      { "period_min": 60,   "window": [0, 60],    "duration": 12,  "pool": "ingest", "weight": 1 },
    "clickstream_15min":      { "period_min": 15,   "window": [0, 15],    "duration": 5,   "pool": "ingest", "weight": 1 },
    "db_snapshot_daily":      { "period_min": 1440, "window": [120, 240], "duration": 60,  "pool": "db",     "weight": 2 },
    "transform_core_hourly":  { "period_min": 60,   "window": [10, 50],   "duration": 20,  "pool": "compute","weight": 3, "deps": ["raw_ingest_hourly","clickstream_15min"] },
    "feature_store_hourly":   { "period_min": 60,   "window": [20, 55],   "duration": 15,  "pool": "compute","weight": 3, "deps": ["transform_core_hourly"] },
    "daily_sales_agg":        { "period_min": 1440, "window": [300, 420], "duration": 45,  "pool": "compute","weight": 4, "deps": ["db_snapshot_daily","transform_core_hourly"], "sla_deadline": 600 },
    "ml_training_daily":      { "period_min": 1440, "window": [360, 600], "duration": 120, "pool": "gpu",    "weight": 5, "deps": ["daily_sales_agg"], "sla_deadline": 720 },
    "reports_daily":          { "period_min": 1440, "window": [600, 720], "duration": 30,  "pool": "compute","weight": 3, "deps": ["ml_training_daily"], "sla_deadline": 780 },
    "billing_hourly":         { "period_min": 60,   "window": [5, 25],    "duration": 10,  "pool": "billing","weight": 2 },
    "dimension_sync_daily":   { "period_min": 1440, "window": [60, 180],  "duration": 30,  "pool": "db",     "weight": 2, "deps": ["db_snapshot_daily"] },
    "ad_hoc_weekly":          { "period_min": 10080,"window": [600, 900], "duration": 60,  "pool": "compute","weight": 1 }
  },
  "pools": { "ingest": 3, "compute": 4, "db": 2, "gpu": 1, "billing": 1 }
}
```

### Запуск

```bash
python airflow_schedule_ga.py --config airflow_config_test.json --out ga_airflow_schedule.json
```

Параметри CLI: `--pop`, `--gen`, `--pc`, `--pm`, `--elite`, `--seed`. Якщо `--config` не задано — буде використано вбудований приклад.

### Результат

У консоль виводиться таблиця з найкращими зсувами, HH:MM, тривалістю та пулом для кожного DAG-а, а також cron (для hourly/daily). Повний розклад зберігається у `ga_airflow_schedule.json`.

### Візуалізації

- **Збіжність (статичний графік):** `ga_airflow_convergence.png` — лінійна шкала, показує найкращий і середній штраф по поколіннях.
- **Анімація збіжності популяції:** `ga_airflow_convergence_anim.gif` — на кожному кадрі штрафи всіх особин; зверху наростаючі криві best/avg. Якщо немає Pillow, автоматично спробує створити MP4 (потрібен ffmpeg).
- **Поверхня цільової функції + збіжність точок:** `ga_airflow_surface.gif` — контурна карта штрафу за двома обраними DAG-ами (інші фіксовані в найкращих зсувах) та рух точок популяції по поколіннях.
  - Запуск з вибором пар DAG-ів для осей (приклад):
    ```bash
    python airflow_schedule_ga.py --config airflow_config_test.json --surface_dags transform_core_hourly,daily_sales_agg --surface_grid 60
    ```
  - Червона зірка на поверхні — проєкція найкращого розв’язку по цих двох вимірах.

