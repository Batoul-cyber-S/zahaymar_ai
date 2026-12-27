# 🧠 تطبيق التنبؤ بمرض الزهايمر (`zahaymar_ai`)

تطبيق ويب تفاعلي يعتمد على **التعلم الآلي (Machine Learning)**، مبني باستخدام لغة **Python** وإطار العمل **Streamlit**، للتنبؤ باحتمالية الإصابة بمرض الزهايمر باستخدام نموذج تصنيف مدرّب بخوارزمية **Gradient Boosting** (عبر مكتبة `scikit-learn`).

---

## ✨ المميزات
- **واجهة سريعة وتفاعلية:** واجهة ويب نظيفة وسهلة الاستخدام مدعومة بـ Streamlit.
- **تنبؤات مدعومة بالذكاء الاصطناعي:** يعتمد على نموذج مدرّب ومحفوظ مسبقاً (`alzheimer_gb_model.joblib`) تم بناؤه باستخدام `scikit-learn`.
- **نشر خفيف وسريع:** حجم نموذج محسّن (`~264 كيلوبايت`) للنشر السحابي السريع على منصة Streamlit Community Cloud.

---

## 🛠️ التقنيات المستخدمة
- **لغة البرمجة:** Python
- **إطار عمل الويب:** Streamlit
- **التعلم الآلي:** Scikit-learn, Joblib
- **معالجة البيانات:** Pandas, NumPy

---

## 📂 هيكلية المشروع
```text
zahaymar_ai/
├── app2.py                      # ملف تشغيل تطبيق Streamlit الرئيسي
├── alzheimer_gb_model.joblib    # نموذج Gradient Boosting المدرّب
├── requirements.txt             # مكتبات Python المطلوبة
└── README.md                    # توثيق المشروع
```

---

## 🚀 طريقة التشغيل محلياً:

**استنساخ المستودع (Clone):**
```bash
git clone https://github.com/Batoul-cyber-S/zahaymar_ai.git
cd zahaymar_ai
```

**تثبيت المكتبات المطلوبة:**
```bash
pip install -r requirements.txt
```

**تشغيل تطبيق Streamlit:**
```bash
streamlit run app2.py
```

---

## ⚠️ إخلاء مسؤولية:
تم تطوير هذا التطبيق **لأغراض تعليمية وبحثية فقط**، ولا يُقصد به أن يكون بديلاً عن الاستشارة الطبية المتخصصة أو التشخيص أو العلاج.

---

## 👩‍💻 المطوّرة:
**بتول الطيار (Batoul Al-Taiar)**  
مهندسة شبكات | مهتمة بالذكاء الاصطناعي وإنترنت الأشياء  
**حساب GitHub:** [@Batoul-cyber-S](https://github.com/Batoul-cyber-S)
