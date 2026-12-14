# Cinema Review Sentiment Analysis

تحليل مشاعر تعليقات الأفلام باستخدام NLP وMachine Learning.

## المتطلبات

- Python 3.8+

## التثبيت

```bash
pip install -r requirements.txt
```

## التشغيل

```bash
python sentiment_analysis.py
```

## محتوى المشروع

| الملف | الوصف |
|-------|-------|
| `sentiment_analysis.py` | الكود الكامل للمشروع |
| `requirements.txt` | المكتبات المطلوبة |

## الخطوات

1. **تحميل البيانات** — IMDB Movie Reviews (25,000 تعليق) من Hugging Face
2. **تنظيف النصوص** — إزالة HTML، lowercase، stopwords، lemmatization
3. **تدريب الموديل A** — TF-IDF + Logistic Regression
4. **تدريب الموديل B** — TF-IDF + LinearSVC
5. **التقييم** — Accuracy، F1، Precision، Recall، Confusion Matrix
6. **Inference** — تصنيف تعليقات جديدة مع نسبة الثقة

## النتائج المتوقعة

| الموديل | Accuracy |
|---------|----------|
| Logistic Regression | ~92% |
| LinearSVC | ~93% |

## مثال على المخرجات

```
[POSITIVE] 97.3% confidence
  → An absolute masterpiece. The cinematography and acting were outstanding.

[NEGATIVE] 94.1% confidence
  → Terrible plot, wooden acting, and a predictable ending. Total waste of time.
```
