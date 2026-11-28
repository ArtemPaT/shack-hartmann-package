import numpy as np
import matplotlib.pyplot as plt
#Параметры
p = 1e-3          # пространственный период фильтров
N = 512            # число точек по каждой оси
L = 9e-3           # размер области
dx = L / N         # шаг сетки

#Сетка координат
x = np.linspace(-L/2, L/2 - dx, N)
y = x
X, Y = np.meshgrid(x, y)
pi = np.pi

#решетки

R1 = (1 + np.cos(2 * pi * X / p)) / 2 #1. Sinusoidal Ronchi grating
R2 = (R1 > 0.5).astype(float) #2.Binary Ronchi grating
R3 = ((1+np.cos(2*pi*X/p)) * (1+np.cos(2*pi*Y/p)))/4 #3.Square Ronchi grating
H = np.zeros_like(X) #4. Маска гартмана

# построение маски гартмана
hs = p / 2  # размер отверстия (holesize)
x_centers = np.arange(-L/2 + p/2, L/2, p)
y_centers = np.arange(-L/2 + p/2, L/2, p)
for i in x_centers:
    for j in y_centers:
        is_in_hole = (np.abs(X - i) <= hs/2) & (np.abs(Y - j) <= hs/2)
        H[is_in_hole] = 1.0

#спектры через прямое преобразование фурье
FTR1 = np.fft.fftshift(np.fft.fft2(R1))
FTR2 = np.fft.fftshift(np.fft.fft2(R2))
FTR3 = np.fft.fftshift(np.fft.fft2(R3))
FTH  = np.fft.fftshift(np.fft.fft2(H))


fig, axes = plt.subplots(4, 2, figsize=(15, 10))

#Sinusoidal Ronchi
axes[0, 0].imshow(R1, cmap='gray')
axes[0, 0].set_title('Sinusoidal Ronchi grating')
axes[0, 1].pcolormesh(x, y, np.abs(FTR1))
axes[0, 1].set_title('Спектры')

#Binary Ronchi
axes[1, 0].imshow(R2, cmap='gray')
axes[1, 0].set_title('Binary Ronchi grating')
axes[1, 1].pcolormesh(x, y, np.abs(FTR2))

#Square Ronchi 
axes[2, 0].imshow(R3, cmap='gray')
axes[2, 0].set_title('Square Ronchi grating')
axes[2, 1].pcolormesh(x, y, np.abs(FTR3))

#Маска гартмана
axes[3, 0].imshow(H, cmap='gray')
axes[3, 0].set_title('Hartmann mask')
axes[3, 1].pcolormesh(x, y, np.abs(FTH))

plt.tight_layout()
plt.show()
