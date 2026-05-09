import numpy as np
import matplotlib
matplotlib.use('TkAgg')   # для окремих вікон; якщо не працює — спробуй 'Qt5Agg'
import matplotlib.pyplot as plt

# ============================================================
# Лабораторна робота №10
# Методи Рунге-Кутта та прогнозу і корекції Адамса
# ============================================================

def f(x, y):
    return x + y

def exact(x):
    return 2 * np.exp(x) - x - 1

a  = 0.0
b  = 1.0
y0 = 1.0

h_adams = 0.1   # Крок для методу Адамса
h_rk    = 0.01  # Крок для методу ( пункт 6)


# ============================================================
# ЧАСТИНА 1 — Метод прогнозу і корекції Адамса 2-го порядку
# ============================================================

def adams2(f, a, b, y0, h):
    N = int(round((b - a) / h))
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    y[0] = y0

    k1 = h * f(x[0],       y[0])
    k2 = h * f(x[0] + h/2, y[0] + k1/2)
    k3 = h * f(x[0] + h/2, y[0] + k2/2)
    k4 = h * f(x[0] + h,   y[0] + k3)
    y[1] = y[0] + (k1 + 2*k2 + 2*k3 + k4) / 6

    for n in range(1, N):
        fn   = f(x[n],   y[n])
        fn_1 = f(x[n-1], y[n-1])

        y_pred = y[n] + h/2 * (3*fn - fn_1)
        for _ in range(2):
            f_pred = f(x[n+1], y_pred)
            y_pred = y[n] + h/2 * (f_pred + fn)
        y[n+1] = y_pred

    return x, y


def adams2_with_error_estimate(f, a, b, y0, h):
    N = int(round((b - a) / h))
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    err_est = np.zeros(N + 1)
    y[0] = y0

    k1 = h * f(x[0],       y[0])
    k2 = h * f(x[0] + h/2, y[0] + k1/2)
    k3 = h * f(x[0] + h/2, y[0] + k2/2)
    k4 = h * f(x[0] + h,   y[0] + k3)
    y[1] = y[0] + (k1 + 2*k2 + 2*k3 + k4) / 6

    for n in range(1, N):
        fn   = f(x[n],   y[n])
        fn_1 = f(x[n-1], y[n-1])

        y_forecast = y[n] + h/2 * (3*fn - fn_1)
        y_pred = y_forecast

        for _ in range(2):
            f_pred = f(x[n+1], y_pred)
            y_corr = y[n] + h/2 * (f_pred + fn)
            y_pred = y_corr

        err_est[n+1] = abs(y_forecast - y_pred)
        y[n+1] = y_pred

    return x, y, err_est


def adams2_auto_step(f, a, b, y0, h_init, tol=1e-5):
    x_vals = [a]
    y_vals = [y0]
    h_vals = []

    h = h_init
    x_cur = a
    y_cur = y0

    k1 = h * f(x_cur,       y_cur)
    k2 = h * f(x_cur + h/2, y_cur + k1/2)
    k3 = h * f(x_cur + h/2, y_cur + k2/2)
    k4 = h * f(x_cur + h,   y_cur + k3)
    x_prev = x_cur
    y_prev = y_cur
    y_cur  = y_cur + (k1 + 2*k2 + 2*k3 + k4) / 6
    x_cur  = x_cur + h
    x_vals.append(x_cur)
    y_vals.append(y_cur)
    h_vals.append(h)

    while x_cur < b - 1e-12:
        if x_cur + h > b:
            h = b - x_cur

        fn   = f(x_cur,  y_cur)
        fn_1 = f(x_prev, y_prev)

        y_forecast = y_cur + h/2 * (3*fn - fn_1)
        y_pred = y_forecast

        for _ in range(2):
            f_pred = f(x_cur + h, y_pred)
            y_pred = y_cur + h/2 * (f_pred + fn)

        err = abs(y_forecast - y_pred)

        if err > tol:
            h /= 2
            k1 = h * f(x_cur,       y_cur)
            k2 = h * f(x_cur + h/2, y_cur + k1/2)
            k3 = h * f(x_cur + h/2, y_cur + k2/2)
            k4 = h * f(x_cur + h,   y_cur + k3)
            y_prev = y_cur + (k1 + 2*k2 + 2*k3 + k4) / 6
            x_prev = x_cur + h
            continue
        elif err < tol / 32:
            h *= 2

        y_prev = y_cur
        x_prev = x_cur
        y_cur  = y_pred
        x_cur  = x_cur + h
        x_vals.append(x_cur)
        y_vals.append(y_cur)
        h_vals.append(h)

    return np.array(x_vals), np.array(y_vals), np.array(h_vals)



# — Метод Рунге-Кутта 4-го порядку
# ============================================================

def runge_kutta4(f, a, b, y0, h):
    N = int(round((b - a) / h))
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    y[0] = y0

    for n in range(N):
        k1 = h * f(x[n],       y[n])
        k2 = h * f(x[n] + h/2, y[n] + k1/2)
        k3 = h * f(x[n] + h/2, y[n] + k2/2)
        k4 = h * f(x[n] + h,   y[n] + k3)
        y[n+1] = y[n] + (k1 + 2*k2 + 2*k3 + k4) / 6

    return x, y


def runge_error_rk4(f, a, b, y0, h):
    x_h,  y_h  = runge_kutta4(f, a, b, y0, h)
    x_h2, y_h2 = runge_kutta4(f, a, b, y0, h / 2)
    y_h2_on_h = y_h2[::2]

    err = np.abs(y_h2_on_h - y_h) * 16 / 15
    return x_h, err


def rk4_auto_step(f, a, b, y0, h_init, tol=1e-5):
    x_vals = [a]
    y_vals = [y0]
    h_vals = []

    h = h_init
    x_cur = a
    y_cur = y0

    while x_cur < b - 1e-12:
        if x_cur + h > b:
            h = b - x_cur

        # --- один крок h ---
        k1 = h * f(x_cur,       y_cur)
        k2 = h * f(x_cur + h/2, y_cur + k1/2)
        k3 = h * f(x_cur + h/2, y_cur + k2/2)
        k4 = h * f(x_cur + h,   y_cur + k3)
        y_h = y_cur + (k1 + 2*k2 + 2*k3 + k4) / 6

        # --- два кроки h/2 ---
        hh = h / 2
        k1 = hh * f(x_cur,        y_cur)
        k2 = hh * f(x_cur + hh/2, y_cur + k1/2)
        k3 = hh * f(x_cur + hh/2, y_cur + k2/2)
        k4 = hh * f(x_cur + hh,   y_cur + k3)
        y_mid = y_cur + (k1 + 2*k2 + 2*k3 + k4) / 6

        k1 = hh * f(x_cur + hh,        y_mid)
        k2 = hh * f(x_cur + hh + hh/2, y_mid + k1/2)
        k3 = hh * f(x_cur + hh + hh/2, y_mid + k2/2)
        k4 = hh * f(x_cur + hh + hh,   y_mid + k3)
        y_hh = y_mid + (k1 + 2*k2 + 2*k3 + k4) / 6

        err = abs(y_hh - y_h) * 16 / 15

        if err > tol:
            h /= 2
            continue
        elif err < tol / 32:
            h *= 2

        x_cur += h
        y_cur  = y_hh
        x_vals.append(x_cur)
        y_vals.append(y_cur)
        h_vals.append(h)

    return np.array(x_vals), np.array(y_vals), np.array(h_vals)


# ============================================================
# Обчислення та вивід у консоль
# ============================================================

print("=" * 60)
print(" РЕЗУЛЬТАТИ ВИКОНАННЯ ЛАБОРАТОРНОЇ РОБОТИ №10")
print("=" * 60)
print(f"Відрізок: [{a}, {b}], Початкова умова: y({a}) = {y0}\n")

# --- Частина 1 (h = 0.1) ---
print("-" * 60)
print(" ЧАСТИНА 1. Метод Адамса 2-го порядку")
print("-" * 60)
x_ad,  y_ad              = adams2(f, a, b, y0, h_adams)
x_ad2, y_ad2, err_est    = adams2_with_error_estimate(f, a, b, y0, h_adams)
x_auto, y_auto, h_auto   = adams2_auto_step(f, a, b, y0, h_init=0.1, tol=1e-5)

max_err_adams = np.max(np.abs(exact(x_ad) - y_ad))
max_est_adams = np.max(err_est[2:])

print(f"[Завдання 3] Похибка порівняно з точним розв'язком (h={h_adams}):")
print(f"  Максимальна локальна похибка: {max_err_adams:.4e}")

print(f"\n[Завдання 4] Оцінка похибки (прогноз - корекція):")
print(f"  Максимальна різниця між прогнозом і корекцією: {max_est_adams:.4e}")

print(f"\n[Завдання 5] Автоматичний вибір кроку (tol=1e-5):")
print(f"  Кількість обчислених точок: {len(x_auto)}")
print(f"  Мінімальний крок: {np.min(h_auto):.6f}")
print(f"  Максимальний крок: {np.max(h_auto):.6f}")
print(f"  Останнє значення y(1.0) = {y_auto[-1]:.6f} (Точне: {exact(1.0):.6f})\n")


# --- Частина 2 (h = 0.01) ---
print("-" * 60)
print(" ЧАСТИНА 2. Метод Рунге-Кутта 4-го порядку (РК4)")
print("-" * 60)
x_rk,  y_rk              = runge_kutta4(f, a, b, y0, h_rk)
x_re,  runge_err         = runge_error_rk4(f, a, b, y0, h_rk)
x_rk_auto, y_rk_auto, h_rk_auto = rk4_auto_step(f, a, b, y0, h_init=0.01, tol=1e-5)

max_err_rk = np.max(np.abs(exact(x_rk) - y_rk))
print(f"[Завдання 7а] Похибка порівняно з точним розв'язком (h={h_rk}):")
print(f"  Максимальна локальна похибка: {max_err_rk:.4e}")

print(f"\n[Завдання 7б] Залежність максимальної похибки РК4 від кроку h:")
h_list   = [0.2, 0.1, 0.05, 0.025, 0.0125]
err_list = []
print(f"  {'h':>8} | {'max |error|':>14}")
print("  ---------+---------------")
for h_test in h_list:
    xr, yr = runge_kutta4(f, a, b, y0, h_test)
    err_val = np.max(np.abs(exact(xr) - yr))
    err_list.append(err_val)
    print(f"  {h_test:>8.4f} | {err_val:>14.2e}")

eps = 1e-5
p   = 4
max_runge = np.max(runge_err)
h_opt = h_rk * (eps / max_runge) ** (1/p) if max_runge > 0 else h_rk

print(f"\n[Завдання 8] Оцінка похибки за методом Рунге:")
print(f"  Максимальна оцінка Рунге (при h={h_rk}): {max_runge:.4e}")
print(f"  Оптимальний крок для досягнення точності {eps}: ≈ {h_opt:.6f}")

print(f"\n[Завдання 9] Автоматичний вибір кроку для РК4 (tol=1e-5):")
print(f"  Кількість обчислених точок: {len(x_rk_auto)}")
print(f"  Мінімальний крок: {np.min(h_rk_auto):.6f}")
print(f"  Максимальний крок: {np.max(h_rk_auto):.6f}")
print(f"  Останнє значення y(1.0) = {y_rk_auto[-1]:.6f} (Точне: {exact(1.0):.6f})")
print("=" * 60)


# ============================================================
# Графіки (відмальовуються після виводу в консоль)
# ============================================================

x_ex = np.linspace(a, b, 300)
y_ex = exact(x_ex)

plt.figure(num='Графік 0 — Розв\'язки', figsize=(8, 5))
plt.plot(x_ex, y_ex,  'k-',    linewidth=2,  label='Точний розв\'язок')
plt.plot(x_rk, y_rk,  'b--o', markersize=3, label=f'RK4  (h={h_rk})')
plt.plot(x_ad, y_ad,  'r--s', markersize=5, label=f'Адамс 2-го порядку  (h={h_adams})')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Зведений графік: точний розв\'язок та чисельні методи')
plt.legend()
plt.grid(True)
plt.tight_layout()

error_exact_ad = np.abs(exact(x_ad) - y_ad)
plt.figure(num='Графік 1 — Завдання 3', figsize=(8, 4))
plt.plot(x_ad, error_exact_ad, 'b-o', markersize=4, label='|y_exact − y_adams|')
plt.xlabel('x')
plt.ylabel('Похибка')
plt.title('Завдання 3. Локальна похибка Адамса 2-го порядку\n'
          f'(порівняно з точним розв\'язком, h = {h_adams})')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure(num='Графік 2 — Завдання 4', figsize=(8, 4))
plt.plot(x_ad2[2:], err_est[2:], 'r-o', markersize=4, label='|прогноз − корекція|')
plt.xlabel('x')
plt.ylabel('Оцінка похибки')
plt.title('Завдання 4. Оцінка похибки Адамса\n'
          f'(різниця прогноз − корекція, h = {h_adams})')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure(num='Графік 3 — Завдання 5', figsize=(8, 4))
plt.step(x_auto[1:], h_auto, where='post', color='green')
plt.plot(x_auto[1:], h_auto, 'g-o', markersize=4)
plt.xlabel('x')
plt.ylabel('Крок h')
plt.title('Завдання 5. Крок h(x) при автоматичному виборі\n'
          '(Адамс 2-го порядку, tol = 1e-5)')
plt.grid(True)
plt.tight_layout()

error_exact_rk = np.abs(exact(x_rk) - y_rk)
plt.figure(num='Графік 4 — Завдання 7а', figsize=(8, 4))
plt.plot(x_rk, error_exact_rk, 'b-o', markersize=3, label='|y_exact − y_rk4|')
plt.xlabel('x')
plt.ylabel('Похибка')
plt.title('Завдання 7а. Локальна похибка RK4\n'
          f'(порівняно з точним розв\'язком, h = {h_rk})')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure(num='Графік 5 — Завдання 7б', figsize=(7, 4))
plt.loglog(h_list, err_list, 'b-o', markersize=6, label='max |error|')
h_ref = np.array(h_list)
plt.loglog(h_ref, err_list[0] * (h_ref / h_list[0])**4, 'k--', label='O(h⁴) теорія')
plt.xlabel('h')
plt.ylabel('max |похибка|')
plt.title('Завдання 7б. Залежність похибки RK4 від кроку h\n'
          '(логарифмічна шкала)')
plt.legend()
plt.grid(True, which='both')
plt.tight_layout()

plt.figure(num='Графік 6 — Завдання 8', figsize=(8, 4))
plt.plot(x_re, runge_err, 'm-o', markersize=3,
         label='Оцінка Рунге (16/15) * |y^{h/2} − y^h|')
plt.xlabel('x')
plt.ylabel('Оцінка похибки')
plt.title('Завдання 8. Оцінка похибки RK4 по методу Рунге\n'
          f'h = {h_rk},  h_opt для tol=1e-5 ≈ {h_opt:.4f}')
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.figure(num='Графік 7 — Завдання 9', figsize=(8, 4))
plt.step(x_rk_auto[1:], h_rk_auto, where='post', color='darkcyan')
plt.plot(x_rk_auto[1:], h_rk_auto, 'c-o', markersize=4)
plt.xlabel('x')
plt.ylabel('Крок h')
plt.title('Завдання 9. Крок h(x) при автоматичному виборі\n'
          '(RK4, оцінка Рунге, tol = 1e-5)')
plt.grid(True)
plt.tight_layout()

plt.show()