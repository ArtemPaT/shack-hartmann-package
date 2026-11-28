import numpy as np
import matplotlib.pyplot as plt
from scipy.special import binom


#реализация полиномов цернике
def zernike_radial(n, m, r):
    R = np.zeros_like(r)
    for k in range((n - abs(m)) // 2 + 1):
        R += (-1)**k * binom(n - k, k) * \
              binom(n - 2*k, (n - abs(m))//2 - k) * r**(n - 2*k)
    return R

def zernike(n, m, r, phi):
    R = zernike_radial(n, m, r)
    if m >= 0:
        return np.sqrt(n + 1) * R * np.cos(m * phi)
    else:
        return np.sqrt(n + 1) * R * np.sin(-m * phi)

def zernike_coeffs(phase, r_grid, phi_grid, n):
    coeffs = {} #словарь для полиномов
    #"дифференциалы"
    dr = np.mean(np.diff(r_grid[:, 0])) 
    dphi = np.mean(np.diff(phi_grid[0, :])) 
    for i in range(0, n + 1):
        for j in range(-i, i + 1):
            if (i - abs(j)) % 2 == 0: #проверка на существование полинома
                z = zernike(i, j, r_grid, phi_grid) #поиск полинома 
                c = np.sum(phase * z * r_grid) * dr * dphi # приближение интеграла
                coeffs[(i, j)] = c
    return coeffs


#реконструкция фазы по коэффициентам цернике

def recphase(coeffs, r_grid, phi_grid):
    prec = np.zeros_like(r_grid)
    for (i, j), c in coeffs.items():
        z = zernike(i, j, r_grid, phi_grid)
        prec += c*z
    return prec


#полярные координаты
r = np.linspace(0, 1, 100)
phi = np.linspace(0, 2*np.pi, 100)
r_grid, phi_grid = np.meshgrid(r, phi, indexing='ij')

#генерация тестовой фазы (суперпозиция аберраций) - дефокусировка, кома, астигматизм(4)
pTest = 1.0 * zernike(2, 0, r_grid, phi_grid) + 1.0 * zernike(3, -1, r_grid, phi_grid) + 1.5 * zernike(4, 2, r_grid, phi_grid)

coeffs = zernike_coeffs(pTest, r_grid, phi_grid, n=4)
pRec = recphase(coeffs, r_grid, phi_grid)

#визуализация
plt.figure(figsize=(18, 12))

plt.subplot(2, 3, 1)
plt.imshow(pTest, cmap='RdBu', vmin=-3, vmax=3, extent=[0, 2*np.pi, 0, 1])
plt.title("Исходная фаза (модель)")
plt.xlabel("φ (рад)")
plt.ylabel("r")
plt.colorbar(label="Фаза (рад)")

plt.subplot(2, 3, 2)
plt.imshow(pRec, cmap='RdBu', vmin=-3, vmax=3, extent=[0, 2*np.pi, 0, 1])
plt.title("Реконструированная фаза")
plt.xlabel("φ (рад)")
plt.ylabel("r")
plt.colorbar(label="Фаза (рад)")


#ошибка реконструкции
plt.subplot(2, 3, 3)
plt.imshow(pTest - pRec, cmap='Reds', vmin=-0.1, vmax=0.1, extent=[0, 2*np.pi, 0, 1])
plt.title("Ошибка реконструкции")
plt.xlabel("φ (рад)")
plt.ylabel("r")
plt.colorbar(label="Ошибка (рад)")


# Полиномы
plt.subplot(2, 3, 4)
Z_2_0 = zernike(2, 0, r_grid, phi_grid)
plt.imshow(Z_2_0, cmap='RdBu', extent=[0, 2*np.pi, 0, 1])
plt.title("Z₂⁰ (дефокусировка)")
plt.xlabel("φ (рад)")
plt.ylabel("r")
plt.colorbar()


plt.subplot(2, 3, 5)
Z_3_m1 = zernike(3, -1, r_grid, phi_grid)
plt.imshow(Z_3_m1, cmap='RdBu', extent=[0, 2*np.pi, 0, 1])
plt.title("Z₃⁻¹ (кома)")
plt.xlabel("φ (рад)")
plt.ylabel("r")
plt.colorbar()



plt.subplot(2, 3, 6)
Z_4_2 = zernike(4, 2, r_grid, phi_grid)
plt.imshow(Z_4_2, cmap='RdBu', extent=[0, 2*np.pi, 0, 1])
plt.title("Z₄² ( астигматизм)")
plt.xlabel("φ (рад)")
plt.ylabel("r")
plt.colorbar()


plt.tight_layout()
plt.show()

print("Коэффициенты Цернике (значимые):")
for (n, m), C in sorted(coeffs.items()):
    if abs(C) > 1e-3:
        print(f"Z_{n}^{m}: {C:.4f}")
