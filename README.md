# Cinema Review Sentiment Analysis

تحليل مشاعر تعليقات الأفلام باستخدام NLP وMachine Learning وDeep Learning، ومقارنة خمسة نماذج مختلفة على نفس البيانات.

## نظرة عامة

يقارن المشروع بين خمسة نماذج لتصنيف تعليقات الأفلام إلى **إيجابي (positive)** أو **سلبي (negative)**:

- نموذجان كلاسيكيان يعتمدان على TF-IDF: **SVM** و **Naive Bayes**
- ثلاثة نماذج شبكات عصبية متكررة: **Simple RNN** و **LSTM** و **GRU**

## البيانات

- مجموعة **IMDB Movie Reviews** (25,000 تعليق) من Hugging Face: `stanfordnlp/imdb`
- التوزيع متوازن: 12,500 تعليق إيجابي و 12,500 تعليق سلبي
- تقسيم **70% تدريب / 30% اختبار** (17,500 / 7,500) مع `stratify` و `random_state=42`

## المعالجة المسبقة

يتم تنظيف النصوص عبر الخطوات التالية:

1. إزالة وسوم HTML مثل `<br />`
2. تحويل النص إلى lowercase
3. إزالة الأرقام والرموز، والإبقاء على الحروف الإنجليزية فقط
4. إزالة stopwords مع الاحتفاظ بكلمات النفي `not` و `no` و `never` لأنها تغيّر معنى الجملة
5. حذف الكلمات القصيرة (حرفان أو أقل)
6. Lemmatization باستخدام WordNet

## النماذج

| النموذج | التمثيل | ملاحظات |
|---------|---------|---------|
| SVM | TF-IDF (50,000 ميزة، unigrams + bigrams) | `LinearSVC`، `C=1.0` |
| Naive Bayes | TF-IDF (نفس الإعدادات) | `MultinomialNB` |
| Simple RNN | Embedding (20,000 كلمة، بُعد 64) | `SimpleRNN(64)`، 5 epochs |
| LSTM | Embedding (20,000 كلمة، بُعد 64) | `LSTM(64)`، 5 epochs |
| GRU | Embedding (20,000 كلمة، بُعد 64) | `GRU(64)`، 5 epochs |

تُقصّ تعليقات الشبكات العصبية أو تُكمّل بالأصفار إلى طول يساوي المئين 95 من أطوال التعليقات في بيانات التدريب.

## النتائج

| النموذج | Accuracy | Macro F1 | Weighted F1 | زمن التدريب (ثانية) |
|---------|----------|----------|-------------|---------------------|
| SVM | **0.8972** | **0.8972** | **0.8972** | 0.25 |
| Naive Bayes | 0.8797 | 0.8797 | 0.8797 | 0.05 |
| LSTM | 0.8544 | 0.8543 | 0.8543 | 198.67 |
| GRU | 0.8507 | 0.8504 | 0.8504 | 200.63 |
| Simple RNN | 0.7803 | 0.7803 | 0.7803 | 84.00 |

أفضل نموذج على بيانات الاختبار هو **SVM** بدقة 89.72%، وهو أيضاً من أسرع النماذج في التدريب.

## أمثلة على تصنيف تعليقات جديدة

| التعليق | SVM | Naive Bayes | Simple RNN | LSTM | GRU |
|---------|-----|-------------|------------|------|-----|
| An absolute masterpiece. The cinematography and acting were outstanding. | positive | positive | positive | positive | negative |
| Terrible plot, wooden acting, and a predictable ending. Total waste of time. | negative | negative | negative | negative | negative |
| The film had some good moments but felt too long and poorly edited. | negative | negative | negative | negative | negative |
| I would not recommend this movie to anyone, it was never engaging. | negative | negative | negative | negative | negative |
| Deeply moving and visually stunning. I would watch it again. | positive | positive | positive | positive | positive |

## ملاحظات

- النماذج الخطية (SVM و Naive Bayes) تتفوق على الشبكات العصبية في هذه التجربة، وتتدرب في ثوانٍ مقابل دقائق للشبكات المتكررة.
- الـ Simple RNN هو الأضعف لأنه يعاني من مشكلة تلاشي التدرج (vanishing gradient) مع التعليقات الطويلة. الـ LSTM والـ GRU يعالجان هذه المشكلة ويحققان نتائج أفضل.
- الشبكات العصبية دُرّبت لمدة 5 epochs فقط دون ضبط للمعاملات (hyperparameter tuning)، لذلك قد تتحسن نتائجها بتجارب إضافية.
- تقييم النماذج تم على 30% من مجموعة التدريب الأصلية، ولم يُستخدم قسم الاختبار المرفق مع IMDB.
- تُظهر الجملة الثالثة ("good moments but ... too long") صعوبة النماذج مع التعليقات المختلطة، إذ صنّفتها جميع النماذج كسلبية.

## المتطلبات

المكتبات المستخدمة في الـ notebook:

- numpy, pandas, matplotlib
- scikit-learn
- nltk
- tensorflow (مع `tensorflow.keras`)
- datasets (من Hugging Face)

يقوم الـ notebook بتحميل قوائم `stopwords` و `wordnet` من NLTK تلقائياً عند التشغيل.

## التثبيت والتشغيل

```bash
pip install numpy pandas matplotlib scikit-learn nltk tensorflow datasets jupyter
jupyter notebook movie_review_analysis.ipynb
```

ثم شغّل الخلايا بالترتيب من الأعلى إلى الأسفل.

## محتوى المشروع

| الملف | الوصف |
|-------|-------|
| `movie_review_analysis.ipynb` | الكود الكامل للمشروع: التحميل، المعالجة، التدريب، التقييم، والتجربة على تعليقات جديدة |
| `README.md` | وصف المشروع وملخص النتائج |
