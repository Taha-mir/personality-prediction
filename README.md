# Predicting Personality Types

پروژه‌ای برای پیش‌بینی نوع شخصیت (Introvert/Extrovert) از مجموعهٔ سوالات/ویژگی‌های اجتماعی.

## ساختار
- `data/` : فایل CSV داده
- `src/` : کدهای پردازش، آموزش و ارزیابی
- `models/` : مدل‌های ذخیره‌شده
- `notebooks/` : نوت‌بوک تحلیل

## اجرای سریع (local)
1. ساخت محیط مجازی و نصب وابستگی‌ها:
   - Linux/macOS:
     ```
     python -m venv venv
     source venv/bin/activate
     pip install -r requirements.txt
     ```
   - Windows (PowerShell):
     ```
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```

2. قرار دادن فایل `personality_dataset.csv` داخل پوشه `data/`.

3. اجرا:

## خروجی‌ها
- مدل‌های ذخیره‌شده در `models/` (.pkl و ann.h5)
- نمودارها و متریک‌ها در خروجی کنسول/پنجره‌های matplotlib

## نکات
- اگر ANN خطا داد یا TF سنگین بود، می‌تونی در `main.py` بخش ANN رو غیرفعال کنی.
- برای بهبود: cross-validation، hyperparameter tuning (GridSearchCV)، feature engineering، و اعتبارسنجی با k-fold.
