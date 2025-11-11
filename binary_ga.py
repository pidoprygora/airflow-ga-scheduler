
import random
import math
from typing import Callable, List, Tuple
import matplotlib.pyplot as plt
import numpy as np

# ----------------------- Encoding helpers -----------------------
def bits_to_real(bits: List[int], low: float, high: float) -> float:
    """
    Перетворює список бітів у дійсне число в діапазоні [low, high].
    Використовує беззнакове цілочисельне декодування.
    """
    n = len(bits)
    if n == 0:
        raise ValueError("Empty bitstring for a variable")
    intval = 0
    for b in bits:
        intval = (intval << 1) | (1 if b else 0)
    max_int = (1 << n) - 1
    return low + (high - low) * (intval / max_int)

def decode(chrom: List[int], n_vars: int, bits_per_var: int, bounds: List[Tuple[float, float]]) -> List[float]:
    """
    Декодує повну хромосому (бінарний вектор) у список дійсних змінних.
    Кожна змінна представлена bits_per_var бітами.
    """
    assert len(chrom) == n_vars * bits_per_var
    xs = []
    for i in range(n_vars):
        start = i * bits_per_var
        end = start + bits_per_var
        low, high = bounds[i]
        xs.append(bits_to_real(chrom[start:end], low, high))
    return xs

# ----------------------- Test functions -------------------------
def rosenbrock(x: List[float]) -> float:
    """
    Функція Розенброка (мінімум в точці [1,1,...,1] зі значенням 0).
    Класична тестова функція для оптимізації.
    """
    s = 0.0
    for i in range(len(x) - 1):
        s += 100.0 * (x[i+1] - x[i]**2) ** 2 + (1 - x[i]) ** 2
    return s

# ----------------------- GA core --------------------------------
def init_population(pop_size: int, chrom_len: int) -> List[List[int]]:
    """
    Ініціалізує популяцію випадковими бінарними хромосомами.
    """
    return [[random.randint(0,1) for _ in range(chrom_len)] for _ in range(pop_size)]

def fitness_wrapper(xeval: Callable[[List[float]], float], minimize: bool = True) -> Callable[[List[float]], float]:
    """
    Обгортає цільову функцію у функцію пристосованості для максимізації.
    Для задач мінімізації: менше значення -> більша пристосованість.
    """
    if minimize:
        # Smaller is better -> fitness in (0,1]
        return lambda x: 1.0 / (1.0 + xeval(x))
    else:
        return lambda x: xeval(x)

def tournament_select(pop: List[List[int]], fits: List[float], k: int = 3) -> List[int]:
    """
    Турнірна селекція: обирає k випадкових особин та повертає найкращу.
    """
    n = len(pop)
    best_idx = None
    for _ in range(k):
        i = random.randrange(n)
        if best_idx is None or fits[i] > fits[best_idx]:
            best_idx = i
    return pop[best_idx][:]

def one_point_crossover(a: List[int], b: List[int], pc: float) -> Tuple[List[int], List[int]]:
    """
    Одноточковий кросоувер: обмінює частини двох хромосом у випадковій точці.
    pc - ймовірність схрещування.
    """
    if random.random() >= pc or len(a) < 2:
        return a[:], b[:]
    point = random.randint(1, len(a)-1)
    return a[:point] + b[point:], b[:point] + a[point:]

def bitflip_mutation(chrom: List[int], pm: float) -> None:
    """
    Бітова мутація: кожен біт змінюється з ймовірністю pm.
    """
    for i in range(len(chrom)):
        if random.random() < pm:
            chrom[i] = 1 - chrom[i]

def elitism(pop: List[List[int]], fits: List[float], elite_size: int) -> List[List[int]]:
    """
    Елітизм: зберігає elite_size найкращих особин для наступного покоління.
    """
    if elite_size <= 0:
        return []
    idxs = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)[:elite_size]
    return [pop[i][:] for i in idxs]

def evolve(
    obj_fn: Callable[[List[float]], float],
    bounds: List[Tuple[float, float]],
    pop_size: int = 100,
    bits_per_var: int = 16,
    generations: int = 200,
    pc: float = 0.9,
    pm: float = 1.0/64.0,
    tournament_k: int = 3,
    elite_size: int = 2,
    minimize: bool = True,
    seed: int = 42,
    track_history: bool = True,
):
    """
    Основна функція генетичного алгоритму з бінарним кодуванням.
    
    Параметри:
    - obj_fn: Цільова функція для оптимізації
    - bounds: Межі для кожної змінної [(min1, max1), (min2, max2), ...]
    - pop_size: Розмір популяції (кількість особин)
    - bits_per_var: Кількість бітів для кодування однієї змінної
    - generations: Кількість поколінь еволюції
    - pc: Ймовірність схрещування (crossover probability)
    - pm: Ймовірність мутації одного біта (mutation probability)
    - tournament_k: Розмір турніру для селекції
    - elite_size: Кількість найкращих особин, що переходять в наступне покоління
    - minimize: True для мінімізації, False для максимізації
    - seed: Зерно для генератора випадкових чисел
    - track_history: Чи зберігати історію еволюції
    """
    random.seed(seed)
    n_vars = len(bounds)
    chrom_len = n_vars * bits_per_var

    # Initialize
    pop = init_population(pop_size, chrom_len)
    fit_fn = fitness_wrapper(lambda xs: obj_fn(xs), minimize=minimize)

    best_hist = []
    avg_hist = []
    decode_cache = [None] * pop_size

    def eval_population(pop):
        fits = []
        for i, chrom in enumerate(pop):
            xs = decode(chrom, n_vars, bits_per_var, bounds)
            decode_cache[i] = xs
            fits.append(fit_fn(xs))
        return fits

    fits = eval_population(pop)

    for gen in range(generations):
        # Elitism: copy elites
        elites = elitism(pop, fits, elite_size)

        # Create next population
        new_pop = elites[:]
        while len(new_pop) < pop_size:
            p1 = tournament_select(pop, fits, k=tournament_k)
            p2 = tournament_select(pop, fits, k=tournament_k)
            c1, c2 = one_point_crossover(p1, p2, pc)
            bitflip_mutation(c1, pm)
            bitflip_mutation(c2, pm)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        pop = new_pop
        fits = eval_population(pop)

        if track_history:
            best = max(fits)
            avg = sum(fits) / len(fits)
            best_hist.append(best)
            avg_hist.append(avg)

    # Final best
    best_idx = max(range(pop_size), key=lambda i: fits[i])
    best_chrom = pop[best_idx][:]
    best_x = decode(best_chrom, n_vars, bits_per_var, bounds)
    best_fitness = fits[best_idx]
    best_value = obj_fn(best_x)

    return {
        "best_x": best_x,
        "best_value": best_value,
        "best_fitness": best_fitness,
        "best_chromosome": best_chrom,
        "final_population": pop,
        "final_population_decoded": [decode(chrom, n_vars, bits_per_var, bounds) for chrom in pop],
        "history": {"best": best_hist, "avg": avg_hist},
        "config": {
            "pop_size": pop_size,
            "bits_per_var": bits_per_var,
            "generations": generations,
            "pc": pc,
            "pm": pm,
            "tournament_k": tournament_k,
            "elite_size": elite_size,
            "bounds": bounds,
        }
    }

# ----------------------- Demo: Rosenbrock (2D) -------------------
def main():
    """
    Демонстрація роботи генетичного алгоритму на 2D функції Розенброка.
    """
    # Оптимізація 2D функції Розенброка (мінімум в точці [1, 1] зі значенням 0)
    result = evolve(
        obj_fn=rosenbrock,                  # Цільова функція для оптимізації
        bounds=[(-2.0, 2.0), (-1.0, 3.0)], # Межі пошуку для x1 і x2
        pop_size=120,                       # Розмір популяції (120 особин)
        bits_per_var=18,                    # 18 біт на змінну (висока точність)
        generations=250,                    # 250 поколінь еволюції
        pc=0.9,                             # 90% ймовірність схрещування
        pm=1.0/ (18*2),                     # Ймовірність мутації ~2.8% (1 біт на хромосому в середньому)
        tournament_k=3,                     # Турнір з 3 особин
        elite_size=2,                       # Зберігаємо 2 найкращі особини
        minimize=True,                      # Задача мінімізації
        seed=7,                             # Зерно для відтворюваності
        track_history=True,                 # Зберігаємо історію еволюції
    )

    print("Найкраща знайдена точка x:", [round(v, 6) for v in result["best_x"]])
    print("Значення функції Розенброка:", result["best_value"])

    # Створюємо фігуру з двома графіками
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Графік 1: Збіжність алгоритму
    ax1.plot(result["history"]["best"], label="Найкраща пристосованість", linewidth=2)
    ax1.plot(result["history"]["avg"], label="Середня пристосованість", linewidth=2, alpha=0.7)
    ax1.set_xlabel("Покоління", fontsize=12)
    ax1.set_ylabel("Пристосованість (fitness)", fontsize=12)
    ax1.set_title("Збіжність генетичного алгоритму", fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Графік 2: 2D візуалізація функції Розенброка з точками популяції
    bounds = result["config"]["bounds"]
    x1_range = np.linspace(bounds[0][0], bounds[0][1], 200)
    x2_range = np.linspace(bounds[1][0], bounds[1][1], 200)
    X1, X2 = np.meshgrid(x1_range, x2_range)
    
    # Обчислюємо значення функції Розенброка для сітки
    Z = np.zeros_like(X1)
    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            Z[i, j] = rosenbrock([X1[i, j], X2[i, j]])
    
    # Використовуємо логарифмічну шкалу для кращої візуалізації
    Z_log = np.log10(Z + 1)
    
    # Малюємо контури функції
    contour = ax2.contourf(X1, X2, Z_log, levels=30, cmap='viridis', alpha=0.8)
    ax2.contour(X1, X2, Z_log, levels=10, colors='black', alpha=0.2, linewidths=0.5)
    
    # Додаємо точки фінальної популяції
    final_pop = result["final_population_decoded"]
    pop_x1 = [point[0] for point in final_pop]
    pop_x2 = [point[1] for point in final_pop]
    ax2.scatter(pop_x1, pop_x2, c='red', s=30, alpha=0.6, edgecolors='darkred', 
                linewidths=1, label='Фінальна популяція', zorder=5)
    
    # Позначаємо найкращу знайдену точку
    ax2.scatter(result["best_x"][0], result["best_x"][1], c='lime', s=200, 
                marker='*', edgecolors='black', linewidths=2, 
                label='Найкраще рішення', zorder=10)
    
    # Позначаємо глобальний оптимум
    ax2.scatter(1.0, 1.0, c='white', s=150, marker='X', 
                edgecolors='black', linewidths=2, 
                label='Глобальний оптимум [1,1]', zorder=10)
    
    ax2.set_xlabel("x₁", fontsize=12)
    ax2.set_ylabel("x₂", fontsize=12)
    ax2.set_title("Функція Розенброка з результатами GA", fontsize=14, fontweight='bold')
    ax2.legend(fontsize=9, loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Додаємо колорбар
    cbar = plt.colorbar(contour, ax=ax2)
    cbar.set_label('log₁₀(f(x) + 1)', fontsize=10)

    plt.tight_layout()
    plt.savefig("ga_rosenbrock_convergence.png", dpi=150, bbox_inches='tight')
    print("\nГрафік збережено у файл: ga_rosenbrock_convergence.png")
    plt.show()

if __name__ == "__main__":
    main()
