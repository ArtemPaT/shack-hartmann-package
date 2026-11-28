import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft2, ifft2, fftshift


N = 512           # размер сетки
L = 1.0           # размер области
dx = L / N        # шаг сетки
wvl = 1.0         # длина волны
D = 0.4 * L       # диаметр зрачка


# координаты
x = np.linspace(-L/2, L/2, N)
y = x
X, Y = np.meshgrid(x, y)
R = np.sqrt(X**2 + Y**2)  # длина
Theta = np.arctan2(Y, X)  # угол

def circular_pupil(R, D):
    return (R <= D/2).astype(float)

def zernike_defocus(R, D):
    r = 2 * R / D 
    return np.sqrt(3) * (2 * r**2 - 1)

def zernike_astigmatism_oblique(R, Theta, D):
    r = 2 * R / D
    return np.sqrt(6) * r**2 * np.sin(2 * Theta)

def zernike_coma(R, Theta, D):
    r = 2 * R / D
    return np.sqrt(8) * (3 * r**3 - 2 * r) * np.sin(Theta)

def zernike_spherical(R, D):
    r = 2 * R / D
    return np.sqrt(5) * (6 * r**4 - 6 * r**2 + 1)



def random_abberations(amount):
    t = amount
    P = circular_pupil(R, D)
    
    rng = np.random.default_rng()
    
    for i in range(t):
        W = np.zeros_like(R)

        # rng ot -1 do 1 
        W += (10*(rng.random()-0.5)) * zernike_defocus(R, D)        
        W += (10*(rng.random()-0.5)) * zernike_astigmatism_oblique(R, Theta, D) 
        W += (-10*(rng.random()-0.5)) * zernike_coma(R, Theta, D) 
        W += (10*(rng.random()-0.5)) * zernike_spherical(R, D)    
        phase = 2 * np.pi * W
        pupil = P * np.exp(1j * phase)
        
        PSF = fftshift(fft2(pupil))
        PSF_intensity = np.abs(PSF)**2
        PSF_intensity /= np.max(PSF_intensity)  # нормализация

        fig, axs = plt.subplots(1, 3, figsize=(12, 10))

        axs[0].imshow(P, cmap='gray', extent=[x[0], x[-1], y[0], y[-1]])
        axs[0].set_title("Круговой зрачок")
        axs[0].set_xlabel("X")
        axs[0].set_ylabel("Y")

        im1 = axs[1].imshow(W * P, cmap='RdBu', vmin=-1, vmax=1, extent=[x[0], x[-1], y[0], y[-1]])
        axs[1].set_title("Волновой фронт (волны)")
        axs[1].set_xlabel("X")
        axs[1].set_ylabel("Y")

        im3 = axs[2].imshow(PSF_intensity, cmap='plasma', extent=[x[0], x[-1], y[0], y[-1]])
        axs[2].set_title("PSF (нормализованная интенсивность)")
        axs[2].set_xlabel("X (в единицах λ/D)")
        axs[2].set_ylabel("Y (в единицах λ/D)")
        plt.tight_layout()
        plt.show()

random_abberations(10) # количество аберраций

