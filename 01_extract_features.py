import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.utils import shuffle
import joblib
from filters import teager_kaiser, gaussian_smooth, normalize
BASE_INPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cropped')
OUTPUT_FEATS = "dataset_features_v2.pkl"
classes = ["Eraser", "Pencil", "Ruler", "Scissor"]

def extract_final_features(img_gray):
    #обробляємо фото, для кращого витягнення ознак
    filtered_img = normalize(gaussian_smooth(img_gray, sigma=1.0))
    filtered_img_uint8 = filtered_img.astype(np.uint8)
    """HOG, гістограма напрямлених градієнтів, цей метод допомагає зрозуміти
    контури  об'єкта на зображенні, орієнтуючись на зміну яскравості між сусідніми пікселями
    в залежності в якому напрямку змінюється яскравість, в такому напрямку і визначається
    кут градієнта, допомагає нам зрозуміти напрямки ліній та країв, потім з них будується
     гістограма напрямків, у моєму випадку є 9 типів тобто групується по 20 градусів від 0
     до 180, і ділю нашу картинку по 16 блоків"""
    resized_for_hog = cv2.resize(filtered_img_uint8, (128, 128))
    hog_f = hog(resized_for_hog, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
    # використовую оператор Тігера-Кейзера, для визначення дрібних гострих нерівностей на контурі
    tkeo_output = teager_kaiser(img_gray)
    tkeo_mean = tkeo_output.mean() / 255.0
    # будую та нормалізую гістограму яскравості
    hist_bins = 16
    hist = cv2.calcHist([img_gray], [0], None, [hist_bins], [0, 256]).flatten().astype(np.float32)
    hsum = hist.sum() + 1e-8
    hist_normalized = hist / hsum
    # шукаю відношення сторін
    h, w = img_gray.shape[:2]
    aspect = float(w) / float(h) if h > 0 else 1.0 
    try:
        _, th = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)#виділення об'єкта,об'єкт стає білим а фон чорним
        area_frac = float((th > 0).sum()) / (w * h)# кількість білих пікселів ділимо на загальну кількість,щоб зрозуміти скільки площі займає об'єкт
    except Exception:
        area_frac = 0.5
        
    #Об'єднання
    extra_feats = np.concatenate([
        np.array([aspect, area_frac, tkeo_mean], dtype=np.float32), 
        hist_normalized
    ])
    final_feat = np.concatenate([hog_f.astype(np.float32), extra_feats])
    return final_feat
def main():
    
    X, y = [], []
    base_input = BASE_INPUT 
    out_file = OUTPUT_FEATS  
    
    print("ВИДІЛЕННЯ ОЗНАК")
    for cls in classes:
        class_path = os.path.join(base_input, cls)
        if not os.path.exists(class_path):
            print(f"Папка класу {cls} не знайдена. Пропущено.")
            continue
        for fname in os.listdir(class_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                path = os.path.join(class_path, fname)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None: continue

                try:
                    resized_img = cv2.resize(img, (256, 256)) 
                    feat = extract_final_features(resized_img)
                    X.append(feat)
                    y.append(cls)
                except Exception as e:
                    print(f" Помилка ознак для {path}: {e}")
                    continue
    if not X:
        print("Немає ознак для збереження.")
        return
    # Перемішування даних та перетворення на масиви NumPy
    X_shuffled, y_shuffled = shuffle(np.array(X), np.array(y), random_state=42)
    # Збереження фінального датасету ознак
    joblib.dump((X_shuffled, y_shuffled), out_file)
    
    print(f"\nОзнаки збережено у {out_file}. Всього зразків: {len(y)}")

if __name__ == '__main__':
    main()