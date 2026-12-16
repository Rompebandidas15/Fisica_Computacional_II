# Complemento Actividad 10: Evolucion por iteraciones y paso a paso Box-Counting
# Andres Felipe Rojas Tafur 070400372024
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

np.random.seed(42)
N_max = 2000000
x = np.zeros(N_max)
y = np.zeros(N_max)
P = np.array([0.5, 0.0])

for n in range(N_max):
    r = np.random.random()
    xn, yn = P[0], P[1]
    if r < 0.10:
        P = np.array([0.05 * xn, 0.6 * yn])
    elif r < 0.20:
        P = np.array([0.05 * xn, -0.5 * yn + 1.0])
    elif r < 0.40:
        P = np.array([0.46 * xn - 0.15 * yn, 0.39 * xn + 0.38 * yn + 0.6])
    elif r < 0.60:
        P = np.array([0.47 * xn - 0.15 * yn, 0.17 * xn + 0.42 * yn + 1.1])
    elif r < 0.80:
        P = np.array([0.43 * xn + 0.28 * yn, -0.25 * xn + 0.45 * yn + 1.0])
    else:
        P = np.array([0.42 * xn + 0.26 * yn, -0.35 * xn + 0.31 * yn + 0.7])
    x[n], y[n] = P[0], P[1]

# 1. Estructura geometrica para diferentes numeros de iteraciones
fig1, axes1 = plt.subplots(1, 4, figsize=(15, 4.8), sharex=True, sharey=True)
iters = [10000, 100000, 500000, 2000000]

for ax, ni in zip(axes1, iters):
    ax.plot(x[:ni], y[:ni], ',', color='#e6007e', alpha=0.75)
    ax.set_title(rf"$N = {ni:,}$", fontsize=11, fontweight='bold')
    ax.set_xlim(-0.55, 0.85)
    ax.set_ylim(-0.05, 2.05)
    ax.set_aspect('equal')
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.set_xlabel('x')
axes1[0].set_ylabel('y')
fig1.suptitle("Evolución estructural del Fractal Ocobo según el número de iteraciones", fontweight='bold')
plt.tight_layout()
plt.savefig("ocobo_iteraciones.png", dpi=300, bbox_inches='tight')

# 2. Paso a paso del conteo de cajas (cuadriculas superpuestas)
xmin, xmax = x.min(), x.max()
ymin, ymax = y.min(), y.max()
eps_demo = [0.25, 0.125, 0.0625, 0.03125]

fig2, axes2 = plt.subplots(1, 4, figsize=(15, 5.0), sharex=True, sharey=True)
for ax, eps in zip(axes2, eps_demo):
    ax.plot(x[::4], y[::4], ',', color='#e6007e', alpha=0.5)
    ix = np.floor((x - xmin) / eps).astype(int)
    iy = np.floor((y - ymin) / eps).astype(int)
    cajas = set(zip(ix, iy))
    for bx, by in cajas:
        rect = Rectangle((xmin + bx * eps, ymin + by * eps), eps, eps,
                         linewidth=0.45, edgecolor='navy', facecolor='cyan', alpha=0.18)
        ax.add_patch(rect)
    ax.set_title(rf"$\epsilon = {eps}$" + f"\n$N(\\epsilon) = {len(cajas)}$", fontsize=10, fontweight='bold')
    ax.set_xlim(-0.55, 0.85)
    ax.set_ylim(-0.05, 2.05)
    ax.set_aspect('equal')
    ax.set_xlabel('x')
axes2[0].set_ylabel('y')
fig2.suptitle("Paso a paso del método Box-Counting: cobertura del fractal por tamaño de caja", fontweight='bold')
plt.tight_layout()
plt.savefig("ocobo_boxcounting_paso_a_paso.png", dpi=300, bbox_inches='tight')
plt.show()