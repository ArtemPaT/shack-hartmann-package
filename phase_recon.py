
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift

# 1.Генерация данных 


def create_shack_hartmann_pattern(shape=(1024, 1024), n_subapertures=8, spot_size=15, noise_level=0.1):
    M, N = shape
    img = np.zeros((M, N))

    step_y = M // (n_subapertures + 1)
    step_x = N // (n_subapertures + 1)
    
    #пятна
    for i in range(1, n_subapertures + 1):
        for j in range(1, n_subapertures + 1):
            y0 = i * step_y
            x0 = j * step_x
            
            # Гауссиан
            Y, X = np.ogrid[:M, :N]
            g = np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * spot_size**2))
            img += g
    
    #шум
    img += noise_level * np.random.randn(M, N)
    return img

# тест картинка
Int = create_shack_hartmann_pattern(
    shape=(1024, 1024),
    n_subapertures=6,
    spot_size=8,
    noise_level=0.05
)

print(f"Размер синтетической Int: {Int.shape}")


# 2/ Выделение пика (автоматический поиск максимума)

def find_peak_region(intensity, margin=64):
    """Находит область вокруг максимального пика."""
    row_max, col_max = np.unravel_index(np.argmax(intensity), intensity.shape)
    

    r_start = max(0, row_max - margin//2)
    r_end   = min(intensity.shape[0], row_max + margin//2)
    c_start = max(0, col_max - margin//2)
    c_end   = min(intensity.shape[1], col_max + margin//2)

    return intensity[r_start:r_end, c_start:c_end], (r_start, r_end, c_start, c_end)


Int2, coords = find_peak_region(Int, margin=64)
print(f"Вырезанный пик: {Int2.shape}, координаты: {coords}")



# Фурье-образ выделенного пика
Int2_fft = fftshift(fft2(Int2))

# Обратное ПФ - комплексная функция
Int3_complex = ifft2(Int2_fft)

# Фаза = восстановленный волновой фронт (WFE)
WFE_phase = np.angle(Int3_complex)


# Модуль (для визуализации)
WFE_magnitude = np.abs(Int3_complex)


# ──────────────────────────────────────────────
# 4. Визуализация
# ──────────────────────────────────────────────

plt.figure(figsize=(18, 6))


plt.subplot(1, 4, 1)
plt.imshow(Int, cmap='viridis', aspect='auto')
plt.title("Датчик Шака-Гартмана")
plt.colorbar()


plt.subplot(1, 4, 2)
plt.imshow(Int2, cmap='plasma', aspect='auto')
plt.title("Выделенный пик")
plt.colorbar()

plt.subplot(1, 4, 3)
plt.imshow(np.log1p(WFE_magnitude), cmap='gray', aspect='auto')  # log для контраста
plt.title("Модуль IFT (log)")
plt.colorbar()

plt.subplot(1, 4, 4)
plt.imshow(WFE_phase, cmap='RdBu', aspect='auto', vmin=-np.pi, vmax=np.pi)
plt.title("Фаза (WFE), рад")
plt.colorbar(label='Фаза (рад)')


plt.tight_layout()
plt.show()



""" иишные пояснения

--Генерация данных

сreate_shack_hartmann_pattern() создаёт сетку пятен (как в датчике Шака‑Гартмана)

Параметры (n_subapertures, spot_size) можно менять для тестов

--Выделение пика

Автоматически находит максимум интенсивности и вырезает окрестность (margin=64)

--Обработка

fft2 → fftshift → ifft2: стандартный конвейер SH‑IFT.

Фаза (np.angle) — это и есть восстановленный волновой фронт (WFE).

--Визуализация

4 панели: исходные данные, пик, модуль IFT, фаза (WFE).

Для модуля — логарифмическая шкала (log1p), чтобы увидеть структуру.

Что можно настроить
n_subapertures: число пятен по стороне (например, 4–8).

spot_size: размер пятна (в пикселях).

noise_level: уровень шума (0 = без шума).

margin: размер вырезаемой области вокруг пика (должно быть >= размера пятна).



"""