import argparse
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


# --------------------------- Data models ---------------------------

@dataclass
class DagMeta:
    name: str
    period_min: int                  # період запуску в хвилинах (60 для hourly, 1440 для daily, ін.)
    window_start: int                # початок дозволеного вікна (хв від початку доби)
    window_end: int                  # кінець дозволеного вікна (невключно)
    duration_min: int                # прогнозна тривалість одного запуску (хв)
    pool: str                        # назва пулу (ресурсного ліміту)
    weight: float = 1.0              # важливість DAG-а у штрафах
    deps: Optional[List[str]] = None # список імен DAG-ів, що мають завершитись до старту цього DAG-а
    sla_deadline: Optional[int] = None  # дедлайн завершення (хв від початку доби)

    def valid_offset_range(self) -> Tuple[int, int]:
        # Дозволений старт: [window_start, window_end - duration_min]
        # Якщо вікно коротше за duration, повертаємо нульовий діапазон (буде штраф)
        hi = max(self.window_start, self.window_end - self.duration_min)
        return (self.window_start, hi)


# --------------------------- Helpers ---------------------------

def minutes_to_hhmm(m: int) -> str:
    m = m % 1440
    hh = m // 60
    mm = m % 60
    return f"{hh:02d}:{mm:02d}"


def cron_for_period_and_offset(period_min: int, offset_min: int) -> Optional[str]:
    """
    Повертає cron-рядок для простих випадків:
      - hourly (60 хв):  "M * * * *"
      - daily (1440 хв): "M H * * *"
    Для інших періодів повертає None (краще використовувати Timetable в Airflow).
    """
    if period_min == 60:
        m = offset_min % 60
        return f"{m} * * * *"
    if period_min == 1440:
        h = (offset_min // 60) % 24
        m = offset_min % 60
        return f"{m} {h} * * *"
    return None


def generate_launches_for_day(offset: int, period_min: int, day_minutes: int = 1440) -> List[int]:
    """
    Генерує моменти стартів протягом доби [0..day_minutes) для заданих offset і period.
    """
    offset = offset % period_min
    return list(range(offset, day_minutes, period_min))


def repair_offset_into_window(offset: int, meta: DagMeta) -> int:
    """
    Простий repair: якщо offset поза дозволеним вікном, проектуємо у найближчу межу.
    Не виправляє залежності та перевищення ресурсів — це роль fitness.
    """
    low, high = meta.valid_offset_range()
    if meta.window_end <= meta.window_start or meta.window_end - meta.window_start < meta.duration_min:
        # Некоректне або занадто вузьке вікно — не чіпаємо, хай fitness карає
        return offset % meta.period_min
    off = offset % meta.period_min
    if off < low:
        return low
    if off > high:
        return high
    return off


# --------------------------- Fitness ---------------------------

def schedule_penalty(
    offsets: List[int],
    dag_order: List[str],
    dags: Dict[str, DagMeta],
    pool_limits: Dict[str, int],
    day_minutes: int = 1440,
) -> float:
    """
    Обчислює сумарний штраф розкладу.
    Компоненти:
      - Вихід за вікно запуску
      - Порушення пула ресурсів (перевищення ліміту)
      - Порушення залежностей (upstream не встиг завершитись)
      - Порушення SLA-дедлайнів (якщо задано)
    """
    # Підготовка
    pool_usage: Dict[str, List[int]] = {}
    for pool_name, _ in pool_limits.items():
        pool_usage[pool_name] = [0] * day_minutes

    penalty = 0.0

    # Розклад запусків
    launches_by_dag: Dict[str, List[Tuple[int, int]]] = {}  # name -> [(start, finish), ...]
    for idx, name in enumerate(dag_order):
        meta = dags[name]
        off = offsets[idx] % meta.period_min

        # 1) Штраф за вихід за вікно
        low, high = meta.valid_offset_range()
        if not (low <= off <= high):
            penalty += meta.weight * 50.0

        # 2) Генеруємо старти на добу
        starts = generate_launches_for_day(off, meta.period_min, day_minutes)
        windows = []
        for s in starts:
            f = min(s + meta.duration_min, day_minutes)
            windows.append((s, f))
            # Облік ресурсів
            limit = pool_limits.get(meta.pool, None)
            if limit is None:
                # Невідомий пул — легкий штраф та вважаємо ліміт нескінченним
                penalty += meta.weight * 5.0
            else:
                for t in range(s, f):
                    pool_usage[meta.pool][t] += 1
        launches_by_dag[name] = windows

    # 3) Перевищення лімітів пулів
    for pool_name, limit in pool_limits.items():
        usage = pool_usage[pool_name]
        for c in usage:
            if c > limit:
                penalty += (c - limit) * 10.0

    # 4) Перевірка залежностей
    for name in dag_order:
        meta = dags[name]
        if not meta.deps:
            continue
        my_launches = launches_by_dag[name]
        for s, _ in my_launches:
            for up_name in meta.deps:
                up_meta = dags[up_name]
                up_launches = launches_by_dag.get(up_name, [])
                # Знайти останній запуск upstream, що стартував не пізніше s
                prev_up = None
                for us, uf in up_launches:
                    if us <= s:
                        prev_up = (us, uf)
                    else:
                        break  # списки у зростанні
                if prev_up is None:
                    # Нема доступного upstream запуску до цього старту — сильний штраф
                    penalty += (meta.weight + up_meta.weight) * 80.0
                else:
                    us, uf = prev_up
                    if uf > s:
                        # Upstream не встиг завершитись
                        penalty += (meta.weight + up_meta.weight) * (5.0 + (uf - s) * 0.5)

    # 5) SLA-дедлайни
    for name, windows in launches_by_dag.items():
        meta = dags[name]
        if meta.sla_deadline is None:
            continue
        for s, f in windows:
            if f > meta.sla_deadline:
                penalty += meta.weight * (2.0 + (f - meta.sla_deadline) * 0.3)

    return penalty


# --------------------------- GA (integer vector) ---------------------------

def init_population_int(pop_size: int, n_vars: int, bounds: List[Tuple[int, int]]) -> List[List[int]]:
    pop = []
    for _ in range(pop_size):
        indiv = []
        for (low, high) in bounds:
            if low > high:
                low, high = high, low
            indiv.append(random.randint(low, high))
        pop.append(indiv)
    return pop


def tournament_select(pop: List[List[int]], fits: List[float], k: int = 3) -> List[int]:
    n = len(pop)
    best_idx = None
    for _ in range(k):
        i = random.randrange(n)
        if best_idx is None or fits[i] < fits[best_idx]:  # мінімізуємо штраф
            best_idx = i
    return pop[best_idx][:]


def uniform_crossover(a: List[int], b: List[int], pc: float, bounds: List[Tuple[int, int]]) -> Tuple[List[int], List[int]]:
    if random.random() >= pc or len(a) != len(b):
        return a[:], b[:]
    c1, c2 = a[:], b[:]
    for i in range(len(a)):
        if random.random() < 0.5:
            c1[i], c2[i] = c2[i], c1[i]
        # Проєкція у межі
        low, high = bounds[i]
        c1[i] = min(max(c1[i], low), high)
        c2[i] = min(max(c2[i], low), high)
    return c1, c2


def mutate_offsets(chrom: List[int], pm_gene: float, bounds: List[Tuple[int, int]], max_shift: int = 15) -> None:
    """
    Мутація цілих зсувів:
      - з ймовірністю pm_gene для кожного гена: зміщення на [-max_shift..max_shift] або повна рандомізація (10%).
    """
    for i in range(len(chrom)):
        if random.random() < pm_gene:
            if random.random() < 0.1:
                # повна рандомізація в межах змінної
                low, high = bounds[i]
                chrom[i] = random.randint(low, high)
            else:
                delta = random.randint(-max_shift, max_shift)
                chrom[i] += delta
                low, high = bounds[i]
                chrom[i] = min(max(chrom[i], low), high)


def elitism(pop: List[List[int]], fits: List[float], elite_size: int) -> List[List[int]]:
    if elite_size <= 0:
        return []
    idxs = sorted(range(len(pop)), key=lambda i: fits[i])[:elite_size]  # мінімізуємо
    return [pop[i][:] for i in idxs]


def evolve_schedule(
    dags: Dict[str, DagMeta],
    pool_limits: Dict[str, int],
    pop_size: int = 120,
    generations: int = 300,
    pc: float = 0.9,
    pm_gene: float = 0.2,
    tournament_k: int = 4,
    elite_size: int = 3,
    seed: int = 42,
    day_minutes: int = 1440,
    repair_probability: float = 0.4,
    store_pop_history: bool = False,
):
    """
    ГА для підбору зсувів (offset у хв) запусків DAG-ів.
    """
    random.seed(seed)
    dag_order = sorted(dags.keys())

    # Межі для кожного offset: [0 .. period-1], а потім можна частково "підтягувати" у вікно repair-ом
    var_bounds: List[Tuple[int, int]] = []
    for name in dag_order:
        period = dags[name].period_min
        var_bounds.append((0, max(0, period - 1)))

    # Ініціалізація популяції зі схильністю потрапляти у вікна
    pop: List[List[int]] = []
    for _ in range(pop_size):
        indiv: List[int] = []
        for name in dag_order:
            meta = dags[name]
            low, high = meta.valid_offset_range()
            period = meta.period_min
            if high >= low and (meta.window_end - meta.window_start) >= meta.duration_min:
                # вибираємо всередині дозволеного вікна з імовірністю 0.8
                if random.random() < 0.8:
                    indiv.append(random.randint(low, high))
                else:
                    indiv.append(random.randint(0, max(0, period - 1)))
            else:
                indiv.append(random.randint(0, max(0, period - 1)))
        pop.append(indiv)

    def eval_pop(p: List[List[int]]) -> List[float]:
        fits = []
        for chrom in p:
            # необов'язковий легкий repair у вікна
            rep_chrom = chrom[:]
            if repair_probability > 0.0:
                for i, name in enumerate(dag_order):
                    if random.random() < repair_probability:
                        rep_chrom[i] = repair_offset_into_window(rep_chrom[i], dags[name])
            fits.append(
                schedule_penalty(rep_chrom, dag_order, dags, pool_limits, day_minutes=day_minutes)
            )
        return fits

    fits = eval_pop(pop)
    best_hist = []
    avg_hist = []
    fits_history: List[List[float]] = []
    # зберігаємо початкову оцінку популяції
    fits_history.append(fits[:])
    pop_history: List[List[List[int]]] = []
    if store_pop_history:
        pop_history.append([indiv[:] for indiv in pop])

    for gen in range(generations):
        elites = elitism(pop, fits, elite_size)
        new_pop: List[List[int]] = elites[:]

        while len(new_pop) < pop_size:
            p1 = tournament_select(pop, fits, k=tournament_k)
            p2 = tournament_select(pop, fits, k=tournament_k)
            c1, c2 = uniform_crossover(p1, p2, pc, var_bounds)
            mutate_offsets(c1, pm_gene, var_bounds)
            mutate_offsets(c2, pm_gene, var_bounds)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        pop = new_pop
        fits = eval_pop(pop)
        best_hist.append(min(fits))
        avg_hist.append(sum(fits) / len(fits))
        fits_history.append(fits[:])
        if store_pop_history:
            pop_history.append([indiv[:] for indiv in pop])

        if (gen + 1) % max(1, generations // 6) == 0:
            print(f"Покоління {gen + 1}/{generations}: найкращий штраф = {best_hist[-1]:.2f}")

    # Результат
    best_idx = min(range(len(pop)), key=lambda i: fits[i])
    best = pop[best_idx][:]
    best_penalty = fits[best_idx]

    return {
        "dag_order": dag_order,
        "best_offsets": best,
        "best_penalty": best_penalty,
        "history": {"best": best_hist, "avg": avg_hist},
        "fits_history": fits_history,
        "pop_history": pop_history if store_pop_history else None,
    }


# --------------------------- I/O and CLI ---------------------------

def plot_convergence(history: Dict[str, List[float]], out_path: str = "ga_airflow_convergence.png") -> None:
    """
    Один графік збіжності (лінійна шкала) для найкращого та середнього штрафу.
    """
    best = history.get("best", [])
    avg = history.get("avg", [])
    gens = list(range(1, len(best) + 1))

    if not best:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(gens, best, label="Найкращий штраф", linewidth=2, color="tab:green")
    if avg:
        ax.plot(gens, avg, label="Середній штраф", linewidth=2, color="tab:orange", alpha=0.8)
    ax.set_xlabel("Покоління")
    ax.set_ylabel("Штраф (менше — краще)")
    ax.set_title("Збіжність (лінійна шкала)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Графік збіжності збережено: {out_path}")


def animate_convergence(fits_history: List[List[float]], out_path: str = "ga_airflow_convergence_anim.gif", fps: int = 15) -> None:
    """
    Анімація збіжності: кожен кадр — штрафи усієї популяції у поколінні.
    Зберігає GIF через PillowWriter (потрібен пакет Pillow).
    """
    if not fits_history:
        return

    # Вісь X — індекси особин
    max_pop = max(len(f) for f in fits_history)
    xs = list(range(max_pop))

    fig, ax = plt.subplots(figsize=(8, 5))
    scat = ax.scatter([], [], c="tab:blue", alpha=0.6, s=20, edgecolors="none")
    best_line, = ax.plot([], [], color="tab:green", linewidth=2, label="Найкращий штраф")
    avg_line, = ax.plot([], [], color="tab:orange", linewidth=2, alpha=0.8, label="Середній штраф")

    # Встановлюємо стабільні межі по Y
    all_vals = [v for gen in fits_history for v in gen]
    y_min = 0.0
    y_max = max(all_vals) if all_vals else 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0
    ax.set_xlim(-1, max_pop)
    ax.set_ylim(y_min, y_max * 1.05)
    ax.set_xlabel("Індекс особини")
    ax.set_ylabel("Штраф")
    ax.set_title("Анімація збіжності популяції")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    best_vals = []
    avg_vals = []

    def init():
        # Порожній масив форми (0,2) запобігає помилці "list index out of range"
        scat.set_offsets(np.empty((0, 2)))
        best_line.set_data([], [])
        avg_line.set_data([], [])
        return scat, best_line, avg_line

    def update(frame_idx):
        fits = fits_history[frame_idx]
        # доповнимо до max_pop для стабільного scatter
        ys = fits + [float("nan")] * (max_pop - len(fits))
        # Використовуємо NumPy-матрицю N×2
        points = np.column_stack((xs, ys))
        scat.set_offsets(points)

        # накопичувальні криві best/avg
        best_vals.append(min(fits))
        avg_vals.append(sum(fits) / len(fits))
        gens = list(range(1, len(best_vals) + 1))
        best_line.set_data(gens, best_vals)
        avg_line.set_data(gens, avg_vals)
        ax.set_xlim(-1, max_pop)
        return scat, best_line, avg_line

    anim = FuncAnimation(fig, update, frames=len(fits_history), init_func=init, blit=False, interval=1000 // max(1, fps))

    try:
        from matplotlib.animation import PillowWriter
        writer = PillowWriter(fps=fps)
        anim.save(out_path, writer=writer)
        print(f"Анімацію збіжності збережено: {out_path}")
    except Exception as e:
        # Спробувати зберегти MP4 (потрібен ffmpeg у PATH)
        try:
            from matplotlib.animation import FFMpegWriter
            mp4_path = out_path.rsplit(".", 1)[0] + ".mp4"
            writer = FFMpegWriter(fps=fps)
            anim.save(mp4_path, writer=writer)
            print(f"GIF не збережено (можливо, без Pillow). MP4 збережено: {mp4_path}")
        except Exception as e2:
            print("Не вдалося зберегти GIF/MP4. Встановіть Pillow або ffmpeg. Помилка:", e, "|", e2)


def surface_projection_animation(
    dags: Dict[str, DagMeta],
    pool_limits: Dict[str, int],
    dag_order: List[str],
    best_offsets: List[int],
    pop_history: Optional[List[List[List[int]]]],
    dag_x: str,
    dag_y: str,
    grid_size: int = 60,
    out_path: str = "ga_airflow_surface.gif",
    fps: int = 10,
) -> None:
    """
    Будує поверхню цільової функції за двома вибраними DAG-ами (інші фіксуємо на best_offsets),
    та анімує рух популяції на цій поверхні по поколіннях.
    """
    if pop_history is None or len(pop_history) == 0:
        return
    if dag_x not in dag_order or dag_y not in dag_order:
        print("Вказані DAG-и для проєкції не знайдено в конфігурації.")
        return

    ix = dag_order.index(dag_x)
    iy = dag_order.index(dag_y)
    meta_x = dags[dag_x]
    meta_y = dags[dag_y]

    # Дискретизація по осях
    step_x = max(1, meta_x.period_min // grid_size)
    step_y = max(1, meta_y.period_min // grid_size)
    xs = np.arange(0, meta_x.period_min, step_x, dtype=int)
    ys = np.arange(0, meta_y.period_min, step_y, dtype=int)

    # Обчислюємо поверхню раз (інші DAG-и фіксуємо на best_offsets)
    fixed = {name: best_offsets[i] for i, name in enumerate(dag_order)}
    Z = np.zeros((len(ys), len(xs)), dtype=float)
    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            fixed[dag_x] = int(xv)
            fixed[dag_y] = int(yv)
            chrom = [fixed[name] for name in dag_order]
            Z[j, i] = schedule_penalty(chrom, dag_order, dags, pool_limits)

    # Підготовка фігури
    fig, ax = plt.subplots(figsize=(8, 6))
    # Використовуємо contourf для плавної карти
    cf = ax.contourf(xs, ys, Z, levels=30, cmap="viridis")
    plt.colorbar(cf, ax=ax, label="Штраф")
    ax.set_xlabel(f"{dag_x} (offset, хв)")
    ax.set_ylabel(f"{dag_y} (offset, хв)")
    ax.set_title("Поверхня цільової функції + збіжність популяції")
    ax.grid(True, alpha=0.2)

    scat = ax.scatter([], [], c="white", s=18, edgecolors="black", linewidths=0.5, alpha=0.8, label="Популяція")
    best_marker, = ax.plot([], [], marker="*", color="red", markersize=12, linestyle="None", label="Найкраще (проєкція)")
    ax.legend(loc="upper right")

    def init():
        scat.set_offsets(np.empty((0, 2)))
        best_marker.set_data([], [])
        return scat, best_marker

    def update(frame_idx):
        pop = pop_history[frame_idx]
        pts = np.array([[ind[ix] % meta_x.period_min, ind[iy] % meta_y.period_min] for ind in pop], dtype=float)
        scat.set_offsets(pts)
        best_marker.set_data([best_offsets[ix] % meta_x.period_min], [best_offsets[iy] % meta_y.period_min])
        return scat, best_marker

    anim = FuncAnimation(fig, update, frames=len(pop_history), init_func=init, blit=False, interval=1000 // max(1, fps))

    try:
        from matplotlib.animation import PillowWriter
        writer = PillowWriter(fps=fps)
        anim.save(out_path, writer=writer)
        print(f"Анімацію поверхні збережено: {out_path}")
    except Exception as e:
        try:
            from matplotlib.animation import FFMpegWriter
            mp4_path = out_path.rsplit(".", 1)[0] + ".mp4"
            writer = FFMpegWriter(fps=fps)
            anim.save(mp4_path, writer=writer)
            print(f"GIF не збережено (можливо, без Pillow). MP4 збережено: {mp4_path}")
        except Exception as e2:
            print("Не вдалося зберегти поверхню GIF/MP4. Встановіть Pillow або ffmpeg. Помилка:", e, "|", e2)


def load_config(path: Optional[str]) -> Tuple[Dict[str, DagMeta], Dict[str, int]]:
    """
    Завантажує конфіг з JSON, або повертає демонстраційний.
    Формат:
    {
      "dags": {
        "daily_sales": {"period_min":1440,"window":[60,360],"duration":45,"pool":"io","weight":3,"deps":["hourly_raw"],"sla_deadline":540},
        "hourly_raw":  {"period_min":60,  "window":[0,60],  "duration":10,"pool":"io","weight":1},
        "ml_training": {"period_min":1440,"window":[120,540],"duration":120,"pool":"gpu","weight":5,"deps":["daily_sales"],"sla_deadline":600}
      },
      "pools": {"io":4,"gpu":1}
    }
    """
    if path:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {
            "dags": {
                "daily_sales":   {"period_min": 1440, "window": [60, 360],  "duration": 45,  "pool": "io",  "weight": 3, "deps": ["hourly_raw"], "sla_deadline": 540},
                "hourly_raw":    {"period_min": 60,   "window": [0, 60],    "duration": 10,  "pool": "io",  "weight": 1},
                "ml_training":   {"period_min": 1440, "window": [120, 540], "duration": 120, "pool": "gpu", "weight": 5, "deps": ["daily_sales"], "sla_deadline": 600},
            },
            "pools": {"io": 4, "gpu": 1},
        }

    dags: Dict[str, DagMeta] = {}
    for name, meta in cfg["dags"].items():
        w = meta.get("window", [0, 1440])
        deps = meta.get("deps", None)
        dags[name] = DagMeta(
            name=name,
            period_min=int(meta["period_min"]),
            window_start=int(w[0]),
            window_end=int(w[1]),
            duration_min=int(meta["duration"]),
            pool=str(meta["pool"]),
            weight=float(meta.get("weight", 1.0)),
            deps=list(deps) if deps else None,
            sla_deadline=int(meta["sla_deadline"]) if "sla_deadline" in meta else None,
        )
    pool_limits: Dict[str, int] = {k: int(v) for k, v in cfg["pools"].items()}
    return dags, pool_limits


def build_output(dags: Dict[str, DagMeta], dag_order: List[str], best_offsets: List[int]) -> Dict:
    rows = []
    for i, name in enumerate(dag_order):
        meta = dags[name]
        off = best_offsets[i] % meta.period_min
        cron = cron_for_period_and_offset(meta.period_min, off)
        rows.append({
            "dag": name,
            "period_min": meta.period_min,
            "offset_min": off,
            "offset_hhmm": minutes_to_hhmm(off),
            "duration_min": meta.duration_min,
            "pool": meta.pool,
            "cron": cron,
            "deps": meta.deps or [],
            "window": [meta.window_start, meta.window_end],
            "sla_deadline": meta.sla_deadline,
        })
    return {"schedule": rows}


def print_table(out: Dict):
    print("\nНайкращий знайдений розклад:")
    print("-" * 80)
    print(f"{'DAG':24} {'Period':>7} {'Offset':>7} {'HH:MM':>6} {'Dur':>5} {'Pool':>6}  Cron/Timetable")
    print("-" * 80)
    for r in out["schedule"]:
        dag = r["dag"]
        period = r["period_min"]
        off = r["offset_min"]
        hhmm = r["offset_hhmm"]
        dur = r["duration_min"]
        pool = r["pool"]
        cron = r["cron"]
        cron_str = cron if cron is not None else "(custom Timetable recommended)"
        print(f"{dag:24} {period:7d} {off:7d} {hhmm:>6} {dur:5d} {pool:>6}  {cron_str}")
    print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="ГА для планування ETL (Airflow DAG) з урахуванням вікон, пулів і залежностей.")
    parser.add_argument("--config", type=str, default=None, help="Шлях до JSON конфігурації DAG-ів і пулів.")
    parser.add_argument("--pop", type=int, default=150, help="Розмір популяції.")
    parser.add_argument("--gen", type=int, default=400, help="Кількість поколінь.")
    parser.add_argument("--pc", type=float, default=0.9, help="Ймовірність кросовера.")
    parser.add_argument("--pm", type=float, default=0.25, help="Ймовірність мутації одного гена.")
    parser.add_argument("--elite", type=int, default=4, help="Розмір еліти.")
    parser.add_argument("--seed", type=int, default=42, help="Зерно випадковості.")
    parser.add_argument("--out", type=str, default="ga_airflow_schedule.json", help="Файл для збереження результату.")
    parser.add_argument("--surface_dags", type=str, default=None, help="Два DAG-и для 2D-проєкції поверхні, формат: dagX,dagY")
    parser.add_argument("--surface_grid", type=int, default=60, help="Розмір сітки поверхні на вісь (за замовчуванням 60).")
    args = parser.parse_args()

    dags, pool_limits = load_config(args.config)

    print("=" * 72)
    print("Генетичний розклад ETL (Airflow)")
    print("=" * 72)
    print(f"DAG-ів: {len(dags)} | Пули: {', '.join(f'{k}={v}' for k,v in pool_limits.items())}")

    result = evolve_schedule(
        dags=dags,
        pool_limits=pool_limits,
        pop_size=args.pop,
        generations=args.gen,
        pc=args.pc,
        pm_gene=args.pm,
        elite_size=args.elite,
        seed=args.seed,
        store_pop_history=bool(args.surface_dags),
    )

    output = build_output(dags, result["dag_order"], result["best_offsets"])
    # Виведення з кращою точністю: наукова нотація (e)
    print(f"\nНайкращий штраф: {result['best_penalty']:.6e}")
    print_table(output)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nЗбережено у файл: {args.out}")

    # Підказка щодо інтеграції cron
    unsupported = [r for r in output["schedule"] if r["cron"] is None]
    if unsupported:
        print("\nДля DAG-ів з нестандартним періодом рекомендується власний Timetable або ExternalTask + покроковий запуск.")

    # Побудова графіка збіжності
    plot_convergence(result["history"], out_path="ga_airflow_convergence.png")
    # Анімація збіжності популяції (GIF)
    animate_convergence(result.get("fits_history", []), out_path="ga_airflow_convergence_anim.gif", fps=15)
    # Поверхня цільової функції (2D-проєкція) + анімація точок популяції
    if args.surface_dags:
        try:
            dag_x, dag_y = [s.strip() for s in args.surface_dags.split(",")]
            surface_projection_animation(
                dags=dags,
                pool_limits=pool_limits,
                dag_order=result["dag_order"],
                best_offsets=result["best_offsets"],
                pop_history=result.get("pop_history"),
                dag_x=dag_x,
                dag_y=dag_y,
                grid_size=max(10, int(args.surface_grid)),
                out_path="ga_airflow_surface.gif",
                fps=10,
            )
        except Exception as e:
            print("Не вдалося побудувати поверхню/анімацію проєкції. Помилка:", e)


if __name__ == "__main__":
    main()


