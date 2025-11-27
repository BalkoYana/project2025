import numpy as np
import cv2
def gaussian_smooth(img, size=5, sigma=1.0):
    """Гауссове згладжування. Використовую для кращого результату, так як гаусуве згладжування
    не просто замінює на зважене середнє сусідів, а розтавляє ваги для кожного пікселя згідно Гауссового розподілу,
    тобто надається перевага тим пікселям, які ближче до центру. У моєму випадку це корисна функція для виявлення контуру, для HOG
    також забезпечуємо непарність розміру маски. На мою думку, цей фільтр найефективніший, так
    як на фото часто зустрічається шум по типу Гауссівського."""
    size = int(size) if size % 2 == 1 else int(size) + 1
    if size < 1:
        size = 1
    res = cv2.GaussianBlur(img, (size, size), sigmaX=float(sigma), sigmaY=float(sigma))
    return res.astype(np.uint8)
"""
def get_pixel(img, x, y):
    h, w = img.shape[:2]
    x = np.clip(x, 0, h - 1)
    y = np.clip(y, 0, w - 1)
    return img[x, y]
def gaussian_kernel(size=5, sigma=1.0):
    size = size if size % 2 == 1 else size+1
    r = size//2
    kernel = np.zeros((size, size), dtype=np.float32) 
    s = 2*sigma*sigma
    sum_val = 0
    for i in range(-r, r+1):
        for j in range(-r, r+1):
            val = math.exp(-(i*i+j*j)/s)
            kernel[i+r, j+r] = val
            sum_val += val

    kernel /= sum_val
    return kernel


def gaussian_smooth(img,size=5, sigma=1.0):

    img_f = img.astype(np.float32)
    h, w = img.shape[:2]
    res = np.zeros_like(img_f) 
    kernel = gaussian_kernel(size, sigma)
    r = size//2
    
    for i in range(h):
        for j in range(w):
            s = 0
            for ki in range(size):
                for kj in range(size):
                    
                    s += kernel[ki, kj] * get_pixel(img_f, i+ki-r, j+kj-r) 
            res[i, j] = s 
    return res 
"""


def teager_kaiser(img):
    """Teager–Kaiser Energy Operator,використовуємо для визначення гострих кутів, або дрібних деталей на краях,
    він обчислює енергію пікселя, шукаємо його за формулою беремо значення центрального пікселя та від нього віднімаємо
    добуток значень двох сусідніх пікселів, якщо значення дуже швидко росте( гострий кут наприклад олівця)
    або швидко падає,енергія буде високою, отже контур неоднорідний а ніби з шипами в тому місці
    якщо значення змінюються плавно, або залишаються приблизно однаковими, енергія буде низькою,
    отже контур або ділянка однорідна. Використовує падінг, тобто дублювання крайніх пікселів
    використовуємо для виявлення деталей навіть на краю зображення"""
    I = img.astype(np.float32)

    Ip = np.pad(I, ((1, 1), (1, 1)), mode='edge')
    # center
    C = Ip[1:-1, 1:-1]
    # neighbors
    L = Ip[1:-1, :-2]
    R = Ip[1:-1, 2:]
    U = Ip[:-2, 1:-1]
    D = Ip[2:, 1:-1]
    TKEO = C**2 - L * R - U * D
    TKEO = np.clip(TKEO, 0, 255)
    return TKEO.astype(np.uint8)
"""
def teager_kaiser(img):
    img_f = img.astype(np.float32)
    h, w = img.shape[:2]
    res = np.zeros_like(img_f)

    for i in range(h):
        for j in range(w):
            C = get_pixel(img_f, i, j)
            L = get_pixel(img_f, i, j-1)
            R = get_pixel(img_f, i, j+1)
            U = get_pixel(img_f, i-1, j)
            D = get_pixel(img_f, i+1, j)
            val = C*C - L*R - U*D
            res[i, j] = val
    return res
"""

def normalize(img):
    """Нормалізація пікселів у діапазон [0,255], переводимо у стандартний діапазон
    для виконання більшлсті операцій cv"""
    img = img.astype(np.float32)
    mn = img.min()
    img -= mn# Зсуваємо, щоб мінімум став 0
    mx = img.max()
    if mx <= 0:
        return np.zeros_like(img, dtype=np.uint8)
    img = img / (mx + 1e-8)# Масштабуємо, щоб максимум став 1
    img = (img * 255.0)
    return img.astype(np.uint8)