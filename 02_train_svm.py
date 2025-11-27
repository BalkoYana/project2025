import os
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
FEATS_FILE = "dataset_features_v2.pkl"
MODEL_FILE = "svm_final_model.pkl"

def main():
    print("ТРЕНУВАННЯ МОДЕЛІ")
    if not os.path.exists(FEATS_FILE):
        print(f"Файл ознак {FEATS_FILE} не знайдено. Запустіть 01_extract_features.py.")
        return
    X, y = joblib.load(FEATS_FILE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    # Навчання SVM ядро-лінійне, 'balanced' використала для компенсації дисбалансу класів, так як деяких зображень менше)
    model = SVC(kernel="linear", class_weight='balanced') 
    model.fit(X_train, y_train)
    # Оцінка моделі
    y_pred = model.predict(X_test)
    """ виводить звіт для кожного класу  precision(точність) - скільки правильно вгадала,
      recall(повнота)- чи знайшла всі елементи класу, та f1-score(середнє)"""
    print("\nРезультати класифікації:")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_FILE)
    print(f"Модель збережена у файл {MODEL_FILE}")

if __name__ == '__main__':
    main()