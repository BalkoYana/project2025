import os
import cv2
import joblib
import numpy as np
from skimage.feature import hog
from filters import teager_kaiser, gaussian_smooth, normalize

MODEL_FILE = "svm_final_model.pkl"

def try_autocrop(gray_img):
    """використовую собель для визначення контурів об'єкта, де є різкі переходи яскравості
    найбільший контур-наш об'єкт"""
    h, w = gray_img.shape[:2]

    if max(h, w) <= 200:
        return gray_img
    gx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=3)
    #обчислюю повну величину градієнта, визначаю контури( корінь суми квадратів зміни по осях х та у)
    mag = np.hypot(gx, gy)
    #встановлюю поріг(середнє + пів стандартного відхилення),і беру тільки чітку контури
    #тобто те, що вище порогу
    th = mag.mean() + 0.5 * mag.std()
    bw = (mag > th).astype('uint8') * 255
   # закриваємо прогалини у контурі, з'єднуємо розірвані краї
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)
#знаходжу тільки зовнішній контур,cv2.CHAIN_APPROX_SIMPLE- зайві точки не зберігаю
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray_img
    #беру найбільший контур, якщо площа цього конура займає менше 1 відсотка-це шум
    # далі форму. відступи по 10 відсотків щоб не обрізати зайве 
    c = max(contours, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(c)
    if cw * ch < 0.01 * (w * h):
        return gray_img
    pad_x = int(0.1 * cw)
    pad_y = int(0.1 * ch)
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w, x + cw + pad_x)
    y1 = min(h, y + ch + pad_y)
    crop = gray_img[y0:y1, x0:x1]
    return crop

def extract_final_features(img_gray):
  
    filtered_img = normalize(gaussian_smooth(img_gray, sigma=1.0))
    filtered_img_uint8 = (filtered_img).astype(np.uint8)
    resized_for_hog = cv2.resize(filtered_img_uint8, (128, 128))
    hog_f = hog(resized_for_hog, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm='L2-Hys')
    tkeo_output = teager_kaiser(img_gray)
    tkeo_mean = tkeo_output.mean() / 255.0
    hist_bins = 16
    hist = cv2.calcHist([img_gray], [0], None, [hist_bins], [0, 256]).flatten().astype(np.float32)
    hsum = hist.sum() + 1e-8
    hist_normalized = hist / hsum
    h, w = img_gray.shape[:2]
    aspect = float(w) / float(h) if h > 0 else 1.0
    try:
        _, th = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        area_frac = float((th > 0).sum()) / (w * h)
    except Exception:
        area_frac = 0.5

    extra_feats = np.concatenate([
        np.array([aspect, area_frac, tkeo_mean], dtype=np.float32),
        hist_normalized 
    ])

    final_feat = np.concatenate([hog_f.astype(np.float32), extra_feats])
    return final_feat

def predict_new_image(path):
    if not os.path.exists(MODEL_FILE):
        print("Модель не знайдено. Запустіть 02_train_svm.py.")
        return

    model = joblib.load(MODEL_FILE)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None: return "READ_FAIL"
    cropped_img = try_autocrop(img)
    resized_img = cv2.resize(cropped_img, (256, 256)) 
    feat = extract_final_features(resized_img)

    expected = getattr(model, 'n_features_in_', None)
    if expected is not None and feat.size != expected:
        raise ValueError(f"Feature length mismatch: got {feat.size} features but model expects {expected}.")

    prediction = model.predict(feat.reshape(1, -1))[0]
    return prediction

if __name__ == '__main__':
    print("ТЕСТУВАННЯ ФІНАЛЬНОЇ МОДЕЛІ")

    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'photovalid')
    
    if not os.path.exists(folder):
        print(f"Папка для предикта не знайдена: {folder}")
        print("Покладіть фото в папку 'photovalid' поруч зі скриптом.")
    else:
  
        files = [os.path.join(folder, f) for f in os.listdir(folder)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not files:
            print(f"У папці {folder} немає файлів зображень для передбачення.")
        else:
          
            for path in sorted(files):
                try:
                   
                    result = predict_new_image(path)
                except Exception as e:
                    result = f'ERROR: {e}'
                print(f"Файл: {os.path.basename(path)} -> Передбачення: {result}")