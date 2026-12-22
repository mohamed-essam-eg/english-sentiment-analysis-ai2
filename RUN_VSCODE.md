# تشغيل المشروع على VS Code (Windows)

دليل مختصر من أول فتح الفولدر لحد تشغيل أول نوتبوك، وبعده الـ API والـ GUI.
كل الأوامر تتكتب من **جذر المشروع** (الفولدر اللي فيه `requirements.txt` و `notebooks` و `api` و `gui`).

**المسارات نسبية ومش مربوطة بأي مكان:** مفيش أي مسار مطلق في الكود. جذر المشروع بيتحسب من مكان الملف نفسه
(`Path(__file__)`)، مش من الفولدر اللي انت واقف فيه. يعني المشروع يشتغل من الديسكتوب أو من أي فولدر،
والملفات بتتقرأ وتتكتب جوه المشروع نفسه (`data/`, `models/`, `docs/`) مهما كان الـ working directory.

- **ملفات المشروع بتشغّل نفسها من أي مكان.** تقدر تناديها بالمسار الكامل، أو من جوه فولدرها، أو بـ `-m`.
- **لو المسار فيه مسافات أو أقواس** (زي `New folder (2)`) حط المسار بين علامتي تنصيص:
  `cd "C:\Users\mohamed\Desktop\New folder (2)\..."`

---

## 0. قبل ما تبدأ

| المطلوب | التفاصيل |
|---|---|
| Python | 3.11 أو 3.12 (64-bit). 3.10 مش مضمون مع نسخ torch/transformers الحديثة |
| VS Code | مع إضافة **Python** وإضافة **Jupyter** |
| إنترنت | مطلوب أول مرة فقط: تحميل مكتبات + داتا IMDB + أوزان الموديلات |
| المساحة | حوالي 6 جيجا (torch لوحده كبير، وأوزان الموديلات كمان) |
| الوقت | خطوات 1 إلى 7 حوالي 20 دقيقة، أغلبها تنزيل المكتبات |

**مهم عن `.venv`:** النسخة القديمة من المشروع كان فيها فولدر `.venv` متضمّن. الفولدر ده اتعمل على جهاز تاني،
وجواه مسارات ونُسخ بايثون مش موجودة عندك، فمش هينفع. اتشال من الزيب النهائي، ولو لقيته عندك امسحه واعمل واحد جديد
بالخطوة 3.

---

## 1. فك الزيب وافتح الفولدر في VS Code

1. فك الزيب في مسار قصير بدون مسافات، مثلاً `C:\projects\English_Sentiment_Analysis_backup_2026-12-06`.
   (المسارات الطويلة أو اللي فيها مسافات بتعمل مشاكل مع `transformers` و `lime` على ويندوز.)
2. VS Code → **File → Open Folder** → اختار فولدر المشروع نفسه (اللي فيه `requirements.txt`).
3. لازم تشوف في الشريط الجانبي: `api/`, `gui/`, `notebooks/`, `scripts/`, `tests/`, `models/`, `data/`, `docs/`.

---

## 2. إضافات VS Code

من تبويب Extensions ثبّت:

- **Python** (Microsoft)
- **Jupyter** (Microsoft)

بعد التثبيت اعمل **Reload Window**.

---

## 3. اعمل بيئة افتراضية جديدة

افتح Terminal في VS Code (**Terminal → New Terminal**) وتأكد إنك في جذر المشروع.

**PowerShell** (الافتراضي في VS Code):

```powershell
py -3.12 -m venv .venv
```

لو `py` مش موجود، استخدم `python -m venv .venv`.

لو ظهر خطأ `running scripts is disabled on this system`، سمح للسكربتات للجلسة الحالية بس:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

**تفعيل البيئة:**

```powershell
# PowerShell
.\.venv\Scripts\Activate.ps1
```

```bat
:: Command Prompt
.venv\Scripts\activate.bat
```

بعد التفعيل هتلاقي `(.venv)` في أول سطر الترمنال. لو ظهر `python` بيشاور على مسار تاني، اعمل deactivate وكرر.

---

## 4. نزّل المكتبات

```powershell
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

- على ويندوز، أمر `pip install torch` بينزّل نسخة **CPU**. ده كافي للـ API والـ GUI والنوتبوك 00.
- لو عايز نسخة CUDA للـ GPU، استخدم:
  `python -m pip install torch --index-url https://download.pytorch.org/whl/cu121`
  (كارت 4 جيجا مش هيديك أداء كويس للتدريب الكامل، فالتدريب الحقيقي يفضل على Colab.)
- التنزيل بياخد وقت. لو اتقطع، كرر نفس الأمر، pip بيكمّل من الكاش.

---

## 5. اتأكد إن البيئة سليمة

```powershell
python scripts/check_setup.py
```

السكربت بيوريك: نسخة بايثون، المكتبات الناقصة، ملفات الداتا، وأوزان الموديلات الموجودة.
لو كل المكتبات `[ OK ]` يبقى جاهز تكمل.

---

## 6. اختار الـ Interpreter والـ Kernel

**Interpreter للترمنال والتشغيل:**

`Ctrl+Shift+P` → `Python: Select Interpreter` → اختار `.venv\Scripts\python.exe`.

**Kernel للنوتبوك:**

افتح أي نوتبوك من `notebooks/` → فوق على اليمين **Select Kernel** → **Python Environments** →
اختار الـ `.venv` اللي عملته. لو مش ظاهر: `Ctrl+Shift+P` → `Developer: Reload Window`.

---

## 7. ترتيب تشغيل النوتبوكس

### النوتبوك 00 أولاً (إلزامي)

`notebooks/00_Data_Preprocessing_Baseline.ipynb` → **Run All**.

بيعمل إيه:

1. ينزّل داتا `stanfordnlp/imdb` من Hugging Face (أول مرة بس، حوالي 80 ميجا).
2. ينضّف ويكرر الحذف ويقسم الداتا: `data/splits/train.csv` و `val.csv` و `test.csv`.
3. يدرّب الـ baseline (TF-IDF + Logistic Regression) ويحفظ:
   `models/tfidf_logreg/tfidf_vectorizer.joblib` و `models/tfidf_logreg/logreg_model.joblib`.
4. يطلع الرسومات في `docs/figures/` والنتائج في `docs/results/tfidf_logreg.json`.
5. يبني الـ Gradio dashboard جوه النوتبوك (من غير ما يفتحه إلا لو طلبت).

الوقت: حوالي 5 إلى 10 دقايق على CPU. **من غير الخطوة دي الـ API بيقوم بـ صفر موديلات والـ GUI مالوش حاجة يتوقعها.**

### النوتبوكس 01 إلى 06 (اختياري، محتاج GPU)

| النوتبوك | الموديل |
|---|---|
| `01_DistilBERT.ipynb` | distilbert-base-uncased |
| `02_BERT.ipynb` | bert-base-uncased |
| `03_RoBERTa.ipynb` | roberta-base |
| `04_ALBERT.ipynb` | albert-base-v2 |
| `05_ELECTRA.ipynb` | google/electra-small-discriminator |
| `06_DeBERTa.ipynb` | microsoft/deberta-v3-small |

- كل واحد فيهم مستقل، بس لازم يكون 00 اشتغل الأول (عشان ملفات `data/splits`).
- محتاجين GPU + إنترنت (بينزّلوا الأوزان من Hugging Face أول مرة).
- كل نوتبوك بيعمل `Run All` من فوق لتحت. أول خلية بتحاول تعمل mount لـ Google Drive،
  وبره Colab بتتخطى نفسها من غير أي خطأ.
- التدريب الكامل على CPU بطيء جداً (أيام)، فسيبهم لـ Colab. على اللابتوب تقدر تفتحهم وتقرأ الكود وتشغل الخلايا
  الأولى بس.
- لو عندك GPU 4 جيجا وظهر `CUDA out of memory`: قلّل `BATCH_SIZE` لـ `4` و `MAX_LENGTH` لـ `128`
  في خلية الإعدادات. ولو النسخة CPU بس، النوتبوك هيقولك `WARNING: No CUDA GPU detected` ويكمل عادي.

---

## 8. تشغيل الـ API

من جذر المشروع، والـ `.venv` مفعّل:

```powershell
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000
```

أو من غير uvicorn صريح:

```powershell
python -m api.app
```

جرّب:

- `http://127.0.0.1:8000/health` → حالة السيرفر والموديلات المحمّلة
- `http://127.0.0.1:8000/models` → الموديلات المتاحة
- `http://127.0.0.1:8000/docs` → Swagger تجرب منه `/predict` من المتصفح

مثال طلب من PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post `
  -ContentType "application/json" `
  -Body '{"text": "A brilliant, deeply moving film.", "model": "tfidf_logreg"}'
```

لو `/health` رجّع `"models_loaded": 0`، يبقى مفيش artifacts: شغّل النوتبوك 00 الأول.

**فحص سريع بدون متصفح** (بيشتغل من أي فولدر، حتى لو الـ API شغال على بورت تاني):

```powershell
python gui\api_client.py
python gui\api_client.py http://127.0.0.1:8001
```

بيطبع جذر المشروع، الـ URL، وحالة الـ API والموديلات المحمّلة.

---

## 9. تشغيل الـ GUI

الـ GUI بيقرأ الموديلات من الـ API، فسيب الـ API شغال في ترمنال أول، وافتح **ترمنال تاني**:

```powershell
python -m gui.app
```

بعدها افتح `http://127.0.0.1:7860`.

خيارات إضافية:

```powershell
python -m gui.app --host 127.0.0.1 --port 7860 --api-url http://127.0.0.1:8000
```

أو بمتغير بيئة:

```powershell
$env:SENTIMENT_API_URL = "http://127.0.0.1:8000"
python -m gui.app
```

---

## 10. تشغيل الاختبارات

```powershell
python -m unittest discover -s tests -t . -v
```

الاختبارات محتاجة artifacts حقيقية (`tfidf_vectorizer.joblib` + أوزان `models/bert`).
لو مش موجودة، الاختبارات بتتعلّم `skipped` برسالة واضحة بدل ما تفشل، وده متوقع على جهاز لسه
مشغّلش النوتبوكس.

---

## 11. اللي ناقص في الزيب (اقرأه قبل ما تتوقع نتائج)

الزيب فيه الكود والنتايج اللي اتعملت، بس مش فيه كل حاجة اتعملت على جهاز تاني:

| الحاجة | الحالة | إيه المطلوب |
|---|---|---|
| `data/splits/*.csv` | مش موجودة (مستثناة في `.gitignore`) | تتولد لما تشغّل النوتبوك 00 (محتاج إنترنت) |
| `models/tfidf_logreg/tfidf_vectorizer.joblib` | مش موجود | يتولد من النوتبوك 00 |
| `models/tfidf_logreg/logreg_model.joblib` | موجود | جاهز |
| أوزان الموديلات الستة | مش موجودة (باين من `models/README.md` و `.gitignore`) | تحتاج تدريب على GPU في Colab |
| `models/bert/` | فيه `config.json` و tokenizer بس، من غير أوزان | الموديل مش هيشتغل لحد ما تحط أوزان حقيقية |
| `docs/results/` | فيه `tfidf_logreg.json` بس | باقي الموديلات لسه ما اتدرّبتش |
| مخرجات النوتبوكس 02 إلى 06 | فاضية (مفيش outputs) | متوقّع، لأنها ما اشتغلتش لآخرها |
| مخرجات النوتبوكس 00 و 01 | موجودة | للقراءة والمقارنة |

يعني: **النوتبوك 00 هو اللي بيخلي المشروع يشتغل فعلياً على جهازك.** الأرقام الخاصة بالترانسفورمرز
في `docs/model_comparison.csv` مكتوب عليها `Pending Colab GPU Run`، ودي أرقام لسه ما اتحسبتش، مش أرقام ناقصة.

---

## 12. مشاكل شائعة

| المشكلة | الحل |
|---|---|
| `ModuleNotFoundError: No module named 'api'` أو `'gui'` | مش المفروض يحصل في النسخة دي: كل ملفات `api/` و `gui/` و `scripts/` بتضيف جذر المشروع لـ `sys.path` بنفسها. لو ظهر، تأكد إنك بتشغّل نسخة الزيب الجديدة، وإن الـ venv مفعّل |
| الـ kernel مش لاقي `.venv` | `python -m pip install ipykernel` جوه البيئة المفعلة، وبعدها Reload Window |
| `running scripts is disabled` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| `CUDA out of memory` | `BATCH_SIZE = 4` و `MAX_LENGTH = 128` في خلية إعدادات النوتبوك |
| `Torch not compiled with CUDA enabled` | نسخة torch عندك CPU. طبيعي على ويندوز، وكافي للـ API والـ GUI |
| `Address already in use` (8000 أو 7860) | غيّر البورت: `--port 8001` للـ API، و`--api-url http://127.0.0.1:8001` للـ GUI |
| `models_loaded: 0` في `/health` | شغّل النوتبوك 00 لتوليد artifacts الـ baseline |
| `Connection error` في الـ GUI | الـ API مش شغال، شغّله الأول في ترمنال تاني |
| خطأ في SSL أو `SSLKEYLOGFILE` | مضاد الفيروسات (Avast/AVG) بيحط مسار غلط في المتغير. الكود بينضّفه لوحده، ولو لسه فيه مشكلة امسح المتغير `SSLKEYLOGFILE` من إعدادات النظام |
| `AssertionError: Expected 19921 train rows` | النسخة اللي عندك من `datasets` بترتّب الداتا بشكل مختلف. ثبّت نسخة أثبت: `python -m pip install "datasets<4"`، وبعدين امسح `data/splits` وأعد تشغيل 00 |
| النوتبوك بيسأل عن Google Drive | مش محتاجها بره Colab، الخلية بتتخطى نفسها. متعملش mount يدوي |

---

## 13. هيكل المشروع

```text
English_Sentiment_Analysis_backup_2026-12-06/
├── RUN_VSCODE.md                 ← الملف ده
├── README.md                     ← شرح المشروع والنتايج
├── requirements.txt
├── api/                          ← FastAPI backend (app.py, model_manager.py, schemas.py)
├── gui/                          ← Gradio dashboard (app.py, api_client.py)
├── notebooks/
│   ├── 00_Data_Preprocessing_Baseline.ipynb   ← ابدأ من هنا
│   ├── 01_DistilBERT.ipynb ... 06_DeBERTa.ipynb
│   └── archive/                  ← نسخ قديمة، مش محتاجة للتشغيل
├── scripts/
│   ├── check_setup.py            ← فحص البيئة
│   └── evaluate_comparison.py    ← يجمع النتايج ويطلع الرسومات
├── tests/                        ← اختبارات الـ API والـ GUI
├── data/                         ← splits تتولد من النوتبوك 00
├── models/                       ← artifacts الموديلات
└── docs/                         ← figures, results, model_comparison.csv
```

---

## ملاحظة أخيرة

الملفات اللي بتتولد (`.venv`, `data/splits/*.csv`, `models/**` الثقيلة, `.cache/`) مش المفروض تتضاف
لـ git، وده متسجل أصلاً في `.gitignore`. لو هترفع المشروع، ارفع الكود والنتايج الصغيرة بس.
