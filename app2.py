import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="نظام دعم تصنيف مؤشرات مرض الزهايمر",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main .block-container {
            direction: rtl;
            text-align: right;
            max-width: 1200px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            direction: rtl;
            text-align: right;
        }
        [data-testid="stSidebar"] .stMarkdown,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {
            text-align: right !important;
        }
        h1, h2, h3, h4, p, div, span, label, li {
            text-align: right;
        }
        [data-testid="stMetric"] {
            direction: rtl;
            text-align: right;
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 12px;
            padding: 12px 16px;
        }
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricValue"] > div,
        [data-testid="stMetricDelta"] > div {
            justify-content: flex-start !important;
            text-align: right !important;
        }
        .stButton > button {
            width: 100%;
            border-radius: 10px;
            padding: 0.6rem 1rem;
            font-weight: 700;
        }
        .stAlert {
            direction: rtl;
            text-align: right;
            border-radius: 10px;
        }
        [data-testid="stDataFrame"] {
            direction: rtl;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_NAMES_AR = {
    "Age": "العمر",
    "Gender": "الجنس",
    "Ethnicity": "الفئة السكانية / الثقافية",
    "EducationLevel": "المستوى التعليمي",
    "BMI": "مؤشر كتلة الجسم (BMI)",
    "Smoking": "التدخين",
    "AlcoholConsumption": "معدل استهلاك الكحول الأسبوعي",
    "PhysicalActivity": "مستوى النشاط البدني",
    "DietQuality": "جودة النظام الغذائي",
    "SleepQuality": "جودة النوم",
    "FamilyHistoryAlzheimers": "تاريخ عائلي للإصابة بالزهايمر",
    "CardiovascularDisease": "أمراض قلبية وعائية",
    "Diabetes": "مرض السكري",
    "Depression": "الاكتئاب",
    "HeadInjury": "إصابة رأس سابقة",
    "Hypertension": "ارتفاع ضغط الدم",
    "SystolicBP": "ضغط الدم الانقباضي (Systolic BP)",
    "DiastolicBP": "ضغط الدم الانبساطي (Diastolic BP)",
    "CholesterolTotal": "الكوليسترول الكلي",
    "CholesterolLDL": "الكوليسترول الضار (LDL)",
    "CholesterolHDL": "الكوليسترول الجيد (HDL)",
    "CholesterolTriglycerides": "الدهون الثلاثية (Triglycerides)",
    "MMSE": "اختبار الحالة العقلية المصغر (MMSE)",
    "FunctionalAssessment": "التقييم الوظيفي (Functional Assessment)",
    "MemoryComplaints": "شكاوى الذاكرة",
    "BehavioralProblems": "مشكلات سلوكية",
    "ADL": "الأنشطة اليومية الأساسية (ADL)",
    "Confusion": "الارتباك والتشوش",
    "Disorientation": "فقدان التوجه المكاني/الزماني",
    "PersonalityChanges": "تغيرات في الشخصية",
    "DifficultyCompletingTasks": "صعوبة إتمام المهام",
    "Forgetfulness": "النسيان المتكرر",
    "CognitiveFunctionalRisk": "مؤشر الخطر المعرفي والوظيفي المركب",
    "SymptomCount": "عدد الأعراض والمشكلات المسجلة",
    "ComorbidityCount": "عدد الأمراض والحالات المصاحبة",
}

BINARY_LABELS = {0: "لا (0)", 1: "نعم (1)"}

GENDER_LABELS = {
    0: "ذكر (0)",
    1: "أنثى (1)",
}

EDUCATION_LABELS = {
    0: "تعليم أساسي / بدون شهادة (0)",
    1: "ثانوي (1)",
    2: "جامعي / بكالوريوس (2)",
    3: "دراسات عليا / ماجستير أو أعلى (3)",
}

ETHNICITY_LABELS = {
    0: "فئة سكانية / ثقافية 0 (مرجع إحصائي)",
    1: "فئة سكانية / ثقافية 1 (مرجع إحصائي)",
    2: "فئة سكانية / ثقافية 2 (مرجع إحصائي)",
    3: "فئة سكانية / ثقافية 3 (مرجع إحصائي)",
}


@st.cache_resource
def load_model_artifact(path: str):
    return joblib.load(path)


def build_feature_dataframe(raw_inputs: dict, feature_order: list) -> pd.DataFrame:
    row = dict(raw_inputs)
    row["CognitiveFunctionalRisk"] = float(
        (30.0 - row["MMSE"]) + (10.0 - row["FunctionalAssessment"]) + (10.0 - row["ADL"])
    )
    symptom_cols = [
        "MemoryComplaints",
        "BehavioralProblems",
        "Confusion",
        "Disorientation",
        "PersonalityChanges",
        "DifficultyCompletingTasks",
        "Forgetfulness",
    ]
    comorbidity_cols = [
        "FamilyHistoryAlzheimers",
        "CardiovascularDisease",
        "Diabetes",
        "Depression",
        "HeadInjury",
        "Hypertension",
    ]
    row["SymptomCount"] = int(sum(int(row[c]) for c in symptom_cols))
    row["ComorbidityCount"] = int(sum(int(row[c]) for c in comorbidity_cols))

    df = pd.DataFrame([row])
    for col in feature_order:
        if col not in df.columns:
            df[col] = 0
    return df[feature_order]


def compute_local_contributions(pipeline, X_df: pd.DataFrame, pos_idx: int) -> pd.DataFrame:
    preprocessor = pipeline.named_steps.get("prep")
    clf = pipeline.named_steps.get("clf")
    base_prob = float(pipeline.predict_proba(X_df)[0, pos_idx])

    if preprocessor is None or clf is None or not hasattr(clf, "predict_proba"):
        return pd.DataFrame(columns=["الميزة", "القيمة المدخلة", "الأثر على الاحتمال"])

    X_trans = preprocessor.transform(X_df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    X_trans = np.asarray(X_trans, dtype=float)

    try:
        trans_names = list(preprocessor.get_feature_names_out())
    except Exception:
        trans_names = [f"f_{i}" for i in range(X_trans.shape[1])]

    def map_to_raw_feature(name: str) -> str:
        clean = name.split("__", 1)[-1]
        for raw_col in X_df.columns:
            if clean == raw_col or clean.startswith(raw_col + "_"):
                return raw_col
        return clean

    grouped_indices = {}
    for idx, t_name in enumerate(trans_names):
        raw_col = map_to_raw_feature(t_name)
        grouped_indices.setdefault(raw_col, []).append(idx)

    med_row = X_df.copy()
    for col in med_row.columns:
        if pd.api.types.is_numeric_dtype(med_row[col]):
            val = med_row[col].iloc[0]
            if col in [
                "MMSE",
                "FunctionalAssessment",
                "ADL",
                "DietQuality",
                "SleepQuality",
                "PhysicalActivity",
            ]:
                med_row[col] = 15.0 if col == "MMSE" else 5.0
            elif col in ["Age"]:
                med_row[col] = 75
            elif col in ["BMI"]:
                med_row[col] = 25.0
            elif col in ["SystolicBP"]:
                med_row[col] = 120
            elif col in ["DiastolicBP"]:
                med_row[col] = 80
            elif col in ["CholesterolTotal"]:
                med_row[col] = 200.0
            elif col in ["CholesterolLDL"]:
                med_row[col] = 100.0
            elif col in ["CholesterolHDL"]:
                med_row[col] = 55.0
            elif col in ["CholesterolTriglycerides"]:
                med_row[col] = 150.0
            elif col in ["AlcoholConsumption"]:
                med_row[col] = 5.0
            else:
                med_row[col] = 0 if abs(val) <= 1 else 0

    med_row = build_feature_dataframe(med_row.iloc[0].to_dict(), list(X_df.columns))
    X_base_trans = preprocessor.transform(med_row)
    if hasattr(X_base_trans, "toarray"):
        X_base_trans = X_base_trans.toarray()
    X_base_trans = np.asarray(X_base_trans, dtype=float)

    records = []
    for raw_col, idxs in grouped_indices.items():
        if raw_col not in X_df.columns:
            continue
        x_mod = X_base_trans.copy()
        x_mod[0, idxs] = X_trans[0, idxs]
        mod_prob = float(clf.predict_proba(x_mod)[0, pos_idx])
        ref_prob = float(clf.predict_proba(X_base_trans)[0, pos_idx])
        delta = mod_prob - ref_prob

        raw_val = X_df[raw_col].iloc[0]
        if raw_col == "Gender":
            val_str = GENDER_LABELS.get(int(raw_val), str(raw_val))
        elif raw_col == "EducationLevel":
            val_str = EDUCATION_LABELS.get(int(raw_val), str(raw_val))
        elif raw_col == "Ethnicity":
            val_str = ETHNICITY_LABELS.get(int(raw_val), str(raw_val))
        elif raw_col in [
            "Smoking",
            "FamilyHistoryAlzheimers",
            "CardiovascularDisease",
            "Diabetes",
            "Depression",
            "HeadInjury",
            "Hypertension",
            "MemoryComplaints",
            "BehavioralProblems",
            "Confusion",
            "Disorientation",
            "PersonalityChanges",
            "DifficultyCompletingTasks",
            "Forgetfulness",
        ]:
            val_str = BINARY_LABELS.get(int(raw_val), str(raw_val))
        elif isinstance(raw_val, float):
            val_str = f"{raw_val:.2f}"
        else:
            val_str = str(raw_val)

        records.append(
            {
                "الميزة": FEATURE_NAMES_AR.get(raw_col, raw_col),
                "القيمة المدخلة": val_str,
                "الأثر على الاحتمال": delta,
                "القيمة المطلقة للأثر": abs(delta),
                "الاحتمال المرجعي": base_prob,
            }
        )

    res_df = pd.DataFrame(records)
    if not res_df.empty:
        res_df = res_df.sort_values("القيمة المطلقة للأثر", ascending=False).reset_index(drop=True)
    return res_df


artifact = load_model_artifact("alzheimer_gb_model.joblib")
artifact = load_model_artifact("alzheimer_gb_model.joblib")

if isinstance(artifact, dict):
    pipeline = (
        artifact.get("pipeline")
        or artifact.get("model")
        or artifact.get("estimator")
        or artifact.get("clf")
    )
    feature_order = (
        artifact.get("feature_names")
        or artifact.get("features")
        or artifact.get("feature_cols")
        or list(FEATURE_NAMES_AR.keys())
    )
    best_threshold = float(artifact.get("best_threshold", artifact.get("threshold", 0.52)))
    metrics = artifact.get("metrics", {})
else:
    # إذا كان الملف يحتوي على الـ pipeline أو النموذج مباشرة
    pipeline = artifact
    feature_order = list(FEATURE_NAMES_AR.keys())
    best_threshold = 0.52
    metrics = {}

if pipeline is None:
    st.error("تعذّر العثور على النموذج داخل ملف alzheimer_gb_model.joblib")
    st.write("المفاتيح الموجودة داخل الملف:", list(artifact.keys()) if isinstance(artifact, dict) else type(artifact))
    st.stop()

clf_step = pipeline.named_steps.get("clf", pipeline) if hasattr(pipeline, "named_steps") else pipeline
classes = list(getattr(clf_step, "classes_", [0, 1]))
pos_idx = classes.index(1) if 1 in classes else len(classes) - 1

with st.sidebar:
    st.header("⚙️ إعدادات التقييم")
    threshold = st.slider(
        "عتبة القرار الاحتمالي (Threshold)",
        min_value=0.10,
        max_value=0.90,
        value=round(best_threshold, 2),
        step=0.01,
        help="إذا تجاوز احتمال الإصابة هذه القيمة يتم تصنيف الحالة كـ (1)؛ وإلا يتم تصنيفها كـ (0).",
    )
    top_k = st.slider(
        "عدد العوامل المؤثرة المعروضة",
        min_value=5,
        max_value=15,
        value=12,
        step=1,
    )

    st.divider()
    st.subheader("📊 أداء النموذج المرجعي على بيانات الاختبار")
    if metrics:
        st.metric("دقة التمييز (ROC-AUC)", f"{metrics.get('roc_auc', 0):.4f}")
        st.metric("مقياس التوازن (F1-Score)", f"{metrics.get('f1', 0):.4f}")
        st.metric("الحساسية (Recall)", f"{metrics.get('recall', 0):.4f}")

st.title("🧠 نظام دعم تصنيف مؤشرات مرض الزهايمر")
st.caption(
    "نموذج تعلّم آلي مبني بخوارزمية Gradient Boosting — أداة تحليلية مساعدة للعرض والدراسة وليست بديلاً عن التشخيص الطبي."
)

tab1, tab2, tab3 = st.tabs(
    [
        "1️⃣ التقييم المعرفي والوظيفي والأعراض",
        "2️⃣ الحالة الصحية ونمط الحياة",
        "3️⃣ البيانات الديموغرافية",
    ]
)

with tab1:
    st.subheader("الاختبارات المعرفية والوظيفية")
    c1, c2, c3 = st.columns(3)
    with c1:
        mmse = st.number_input(
            "اختبار الحالة العقلية المصغر (MMSE)",
            min_value=0.0,
            max_value=30.0,
            value=24.0,
            step=0.5,
            help="الدرجة من 0 إلى 30؛ القيم المنخفضة تشير عادةً إلى تراجع معرفي أكبر.",
        )
    with c2:
        functional_assessment = st.number_input(
            "التقييم الوظيفي (Functional Assessment)",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.5,
            help="الدرجة من 0 إلى 10؛ القيم الأعلى تعكس قدرة وظيفية أفضل.",
        )
    with c3:
        adl = st.number_input(
            "الأنشطة اليومية الأساسية (ADL)",
            min_value=0.0,
            max_value=10.0,
            value=7.0,
            step=0.5,
            help="الدرجة من 0 إلى 10 لقياس الاعتماد على النفس في الأنشطة اليومية.",
        )

    st.subheader("الأعراض والمؤشرات السلوكية والمعرفية")
    s_cols = st.columns(4)
    symptom_inputs = {}
    symptom_defs = [
        ("MemoryComplaints", "شكاوى الذاكرة", 0),
        ("BehavioralProblems", "مشكلات سلوكية", 0),
        ("Confusion", "الارتباك والتشوش", 0),
        ("Disorientation", "فقدان التوجه", 0),
        ("PersonalityChanges", "تغيرات الشخصية", 0),
        ("DifficultyCompletingTasks", "صعوبة إتمام المهام", 0),
        ("Forgetfulness", "النسيان المتكرر", 0),
    ]
    for idx, (col_key, label_ar, default_val) in enumerate(symptom_defs):
        with s_cols[idx % 4]:
            symptom_inputs[col_key] = st.selectbox(
                label_ar,
                options=[0, 1],
                index=default_val,
                format_func=lambda x: BINARY_LABELS[x],
                key=f"sym_{col_key}",
            )

with tab2:
    st.subheader("التاريخ المرضي والمؤشرات الحيوية ونمط الحياة")
    h1, h2, h3 = st.columns(3)
    with h1:
        family_history = st.selectbox(
            "تاريخ عائلي للإصابة بالزهايمر",
            options=[0, 1],
            format_func=lambda x: BINARY_LABELS[x],
        )
        cardiovascular = st.selectbox(
            "أمراض قلبية وعائية",
            options=[0, 1],
            format_func=lambda x: BINARY_LABELS[x],
        )
        diabetes = st.selectbox(
            "مرض السكري",
            options=[0, 1],
            format_func=lambda x: BINARY_LABELS[x],
        )
        depression = st.selectbox(
            "الاكتئاب",
            options=[0, 1],
            format_func=lambda x: BINARY_LABELS[x],
        )
        head_injury = st.selectbox(
            "إصابة رأس سابقة",
            options=[0, 1],
            format_func=lambda x: BINARY_LABELS[x],
        )
        hypertension = st.selectbox(
            "ارتفاع ضغط الدم",
            options=[0, 1],
            format_func=lambda x: BINARY_LABELS[x],
        )

    with h2:
        bmi = st.number_input("مؤشر كتلة الجسم (BMI)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
        systolic_bp = st.number_input("ضغط الدم الانقباضي (Systolic BP)", min_value=70, max_value=240, value=120, step=1)
        diastolic_bp = st.number_input("ضغط الدم الانبساطي (Diastolic BP)", min_value=40, max_value=150, value=80, step=1)
        smoking = st.selectbox("التدخين", options=[0, 1], format_func=lambda x: BINARY_LABELS[x])
        alcohol = st.number_input("معدل استهلاك الكحول الأسبوعي", min_value=0.0, max_value=30.0, value=2.0, step=0.5)

    with h3:
        physical_activity = st.number_input("مستوى النشاط البدني", min_value=0.0, max_value=10.0, value=5.0, step=0.5)
        diet_quality = st.number_input("جودة النظام الغذائي", min_value=0.0, max_value=10.0, value=6.0, step=0.5)
        sleep_quality = st.number_input("جودة النوم", min_value=4.0, max_value=10.0, value=7.0, step=0.5)
        chol_total = st.number_input("الكوليسترول الكلي", min_value=100.0, max_value=400.0, value=200.0, step=1.0)
        chol_ldl = st.number_input("الكوليسترول الضار (LDL)", min_value=40.0, max_value=300.0, value=110.0, step=1.0)
        chol_hdl = st.number_input("الكوليسترول الجيد (HDL)", min_value=15.0, max_value=120.0, value=55.0, step=1.0)
        chol_trig = st.number_input("الدهون الثلاثية (Triglycerides)", min_value=30.0, max_value=600.0, value=150.0, step=5.0)

with tab3:
    st.subheader("المعلومات الديموغرافية الأساسية")
    d1, d2, d3 = st.columns(3)
    with d1:
        age = st.number_input("العمر (بالسنوات)", min_value=20, max_value=100, value=75, step=1)
    with d2:
        gender = st.selectbox(
            "الجنس",
            options=[0, 1],
            format_func=lambda x: GENDER_LABELS.get(x, str(x)),
        )
        ethnicity = st.selectbox(
            "الفئة السكانية / الثقافية (حسب بيانات الدراسة)",
            options=[0, 1, 2, 3],
            format_func=lambda x: ETHNICITY_LABELS.get(x, str(x)),
        )
    with d3:
        education_level = st.selectbox(
            "المستوى التعليمي",
            options=[0, 1, 2, 3],
            format_func=lambda x: EDUCATION_LABELS.get(x, str(x)),
        )

st.divider()
run_btn = st.button("🔍 تحليل الحالة وتشغيل التنبؤ", type="primary")

if run_btn:
    raw_inputs = {
        "Age": age,
        "Gender": gender,
        "Ethnicity": ethnicity,
        "EducationLevel": education_level,
        "BMI": bmi,
        "Smoking": smoking,
        "AlcoholConsumption": alcohol,
        "PhysicalActivity": physical_activity,
        "DietQuality": diet_quality,
        "SleepQuality": sleep_quality,
        "FamilyHistoryAlzheimers": family_history,
        "CardiovascularDisease": cardiovascular,
        "Diabetes": diabetes,
        "Depression": depression,
        "HeadInjury": head_injury,
        "Hypertension": hypertension,
        "SystolicBP": systolic_bp,
        "DiastolicBP": diastolic_bp,
        "CholesterolTotal": chol_total,
        "CholesterolLDL": chol_ldl,
        "CholesterolHDL": chol_hdl,
        "CholesterolTriglycerides": chol_trig,
        "MMSE": mmse,
        "FunctionalAssessment": functional_assessment,
        "ADL": adl,
        **symptom_inputs,
    }

    X_input = build_feature_dataframe(raw_inputs, feature_order)
    prob_pos = float(pipeline.predict_proba(X_input)[0, pos_idx])
    pred_class = int(prob_pos >= threshold)

    st.subheader("📌 نتيجة التحليل والتصنيف")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("احتمال المؤشر الإيجابي (Class 1)", f"{prob_pos * 100:.2f}%")
    m2.metric("عتبة القرار المعتمدة", f"{threshold * 100:.0f}%")
    m3.metric("التصنيف الناتج", f"الفئة ({pred_class})")
    m4.metric("مؤشر الخطر المعرفي والوظيفي", f"{X_input['CognitiveFunctionalRisk'].iloc[0]:.1f}")

    if pred_class == 1:
        st.warning(
            f"النتيجة المصنّفة هي **الفئة (1)** لأن الاحتمال المحسوب (**{prob_pos * 100:.2f}%**) يساوي أو يتجاوز عتبة القرار (**{threshold * 100:.0f}%**)."
        )
    else:
        st.success(
            f"النتيجة المصنّفة هي **الفئة (0)** لأن الاحتمال المحسوب (**{prob_pos * 100:.2f}%**) أقل من عتبة القرار (**{threshold * 100:.0f}%**)."
        )

    st.subheader("🧩 العوامل الأكثر تأثيراً في التقدير الحالي")
    contrib_df = compute_local_contributions(pipeline, X_input, pos_idx)

    if not contrib_df.empty:
        shown_df = contrib_df.head(top_k).copy()
        shown_df["تأثير النسبة المئوية"] = shown_df["الأثر على الاحتمال"].apply(lambda v: f"{v * 100:+.2f}%")
        shown_df["الاتجاه"] = shown_df["الأثر على الاحتمال"].apply(
            lambda v: "يرفع الاحتمال ↑" if v > 0 else ("يخفض الاحتمال ↓" if v < 0 else "محايد")
        )

        col_table, col_chart = st.columns([1.15, 1.0])
        with col_table:
            st.dataframe(
                shown_df[["الميزة", "القيمة المدخلة", "تأثير النسبة المئوية", "الاتجاه"]],
                use_container_width=True,
                hide_index=True,
            )

        with col_chart:
            plot_df = shown_df.iloc[::-1]
            colors = ["#d9534f" if x > 0 else "#2e8b57" for x in plot_df["الأثر على الاحتمال"]]
            fig, ax = plt.subplots(figsize=(6.2, 4.4))
            ax.barh(range(len(plot_df)), plot_df["الأثر على الاحتمال"] * 100, color=colors)
            ax.set_yticks(range(len(plot_df)))
            ax.set_yticklabels(plot_df["الميزة"], fontsize=9)
            ax.axvline(0, color="gray", linestyle="--", linewidth=1)
            ax.set_xlabel("الأثر التقريبي على الاحتمال (%)")
            ax.set_title("أبرز العوامل المؤثرة للحالة المدخلة", fontsize=10)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with st.expander("عرض الميزات الهندسية المحسوبة تلقائياً"):
        eng_cols = ["CognitiveFunctionalRisk", "SymptomCount", "ComorbidityCount"]
        eng_view = pd.DataFrame(
            [
                {
                    "الميزة الهندسية": FEATURE_NAMES_AR[c],
                    "القيمة المحسوبة": X_input[c].iloc[0],
                }
                for c in eng_cols
                if c in X_input.columns
            ]
        )
        st.dataframe(eng_view, use_container_width=True, hide_index=True)