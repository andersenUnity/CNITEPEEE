# Расчёт установившихся режимов ЭЭС

Лабораторные работы по курсу «Электрические сети и системы»: расчёт
установившегося режима итерационными методами (метод узловых напряжений).
Результаты сверяются с RastrWin3.

Задание — [docs/assignment.md](docs/assignment.md) (фото методички —
[docs/assignment/](docs/assignment/)).

## Структура

```
input/scheme.py       ДАННЫЕ схемы: элементы-объекты (узлы, линии, тр-ры, генераторы, нагрузки, БСК)
                      + результаты RastrWin3
lab01/main.py         Задание 1: данные → Y, S, U0 → 3 метода → таблицы, сравнение с RastrWin3
src/powerflow/        общая часть
    elements.py         объекты элементов; каждый сам добавляет свой вклад в Y или S
    core.py             методы Ньютона, градиентный, Левенберга–Марквардта на массивах numpy
    model.py            сборка Y, S(U), U0 из элементов; расчёт с пределами Q; перетоки
    report.py           таблицы: узлы, ветви, баланс, таблица 1, сравнение с RastrWin3, УУР
docs/
    assignment.md       задание (расшифровка методички)
    methods.md          алгоритмы методов, базисно-балансирующий узел, СХН, АРВ
```

Данные отделены от расчёта: схема меняется только в `input/scheme.py`,
`lab01/main.py` её импортирует.

## Установка

Нужен Python 3.12 или новее.

**Вариант 1 — [uv](https://docs.astral.sh/uv/) (рекомендуется):**

```bash
uv sync
```

**Вариант 2 — pip:**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
pip install -e .
```

## Порядок работы

1. **Данные.** Внести схему в `input/scheme.py` — каждый элемент объектом:
   `Node(1, U_nom=10)`, `Generator(1, P=80, U_set=10.5, Q_min=-25, Q_max=65)`,
   `Load(2, P=40, Q=19, characteristic=SHN_1)`, `Shunt(5, B=272109)`,
   `Line(2, 3, R=6.36, X=10.325, B=109.88)`,
   `Transformer(2, 1, R=0.37, X=12.3, G=8.196, B=-46.957, kt=0.0868)` —
   и добавить в схему: `scheme.add(...)`. Знаки проводимостей —
   аналитические: ёмкостная с плюсом, индуктивная с минусом (в RastrWin3 наоборот).
   Результаты RastrWin3 для сравнения — `scheme.rastr` в том же файле.
2. **Задание 1:** `uv run python lab01/main.py` — см. [lab01/README.md](lab01/README.md).
Результаты пишутся в `lab01/results/` (в git не попадают).

## Методы расчёта УР

Алгоритмы с пояснениями — [docs/methods.md](docs/methods.md). Вектор невязок
(небалансов мощности) — `f`; точность **ε = 0,001** МВА (`max |f_i| < ε`).

| Функция                    | Метод                                              |
|----------------------------|----------------------------------------------------|
| `core.newton`              | Ньютона (полярные координаты)                      |
| `core.gradient`            | градиентный (наискорейший спуск по антиградиенту)  |
| `core.levenberg_marquardt` | Левенберга–Марквардта                              |

Методы работают только с массивами:

```python
from powerflow import core

U, converged, iterations, history = core.newton(Y, S, U0, pv, pq, tol=0.001)
#   Y  — матрица проводимостей n×n (complex), См
#   S  — задающие мощности (Pг − Pн) + j(Qг − Qн), МВА (массив или функция S(|U|) для СХН)
#   U0 — начальные напряжения; pv, pq — индексы генераторных и нагрузочных узлов
```

Матрицы из элементов схемы — каждый элемент сам добавляет свой вклад:

```python
import numpy as np
from powerflow.elements import Line, Transformer

index = {2: 0, 3: 1}                   # номер узла → строка матрицы
Y = np.zeros((2, 2), dtype=complex)
Line(2, 3, R=6.36, X=10.325, B=109.88).add_to_Y(Y, index)   # Yii += y + jB/2, Yij −= y
```

Вся схема из `input/scheme.py`:

```python
import powerflow as pf

from input.scheme import scheme       # объект Scheme со всеми элементами
model = pf.build_model(scheme)         # model["Y"], model["S"], model["U0"], model["pv"], model["pq"]
result = pf.solve(scheme, "newton")    # расчёт с учётом пределов Q генераторов
print(pf.report.node_table(result))    # U, δ, генерация, нагрузка, БСК
print(pf.report.branch_table(result))  # перетоки, потери, токи
```

## Библиотеки

| Библиотека   | Для чего                                         |
|--------------|--------------------------------------------------|
| numpy        | матрицы, комплексные числа, линейная алгебра     |
| pandas       | таблицы результатов                              |
| openpyxl     | запись таблиц в Excel                            |

## Базисно-балансирующий узел

В схеме один такой узел (`Scheme(base=…, U_base=…)` в `input/scheme.py`):

* **базисный** — его напряжение задано по модулю и фазе, это точка отсчёта
  для напряжений остальных узлов;
* **балансирующий** — его мощность не задаётся, а получается из расчёта:
  она покрывает потери в сети, которые заранее неизвестны.

Подробно — [docs/methods.md, раздел 1](docs/methods.md#1-базисно-балансирующий-узел).
