import streamlit as st
import numpy as np
import joblib

# ===== إعدادات عامة =====
st.set_page_config(page_title="توقع القبول الجامعي", page_icon="🎓", layout="centered")
API_THRESHOLD = 70.0  # عتبة القبول %

st.title("🎓 نظام توقع القبول في الدراسات العليا")
st.caption(f"القرار: مقبول إذا كانت نسبة التنبؤ ≥ {API_THRESHOLD}% وإلا مرفوض")

MODEL_PATH = "admission_model.joblib"
SCALER_PATH = "admission_scaler.joblib"

# ===== تحميل النموذج والـ scaler =====
@st.cache_resource
def load_artifacts(model_path: str, scaler_path: str):
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

try:
    model, scaler = load_artifacts(MODEL_PATH, SCALER_PATH)
except Exception as e:
    st.error("❌ تعذر تحميل النموذج أو الـ scaler.")
    st.code(str(e))
    st.stop()

# ===== إدخالات المستخدم =====
col1, col2 = st.columns(2)

with col1:
    gre = st.number_input("درجة اختبار GRE (0-340)", min_value=0.0, max_value=340.0, value=320.0, step=1.0)
    rating = st.number_input("تصنيف الجامعة (1–5)", min_value=1, max_value=5, value=4, step=1)
    sop = st.number_input("قوة بيان الغرض SOP (0-5)", min_value=0.0, max_value=5.0, value=4.0, step=0.5)
    gpa = st.number_input("المعدل التراكمي GPA (0-10)", min_value=0.0, max_value=10.0, value=9.0, step=0.01)

with col2:
    toefl = st.number_input("درجة اختبار TOEFL (0-120)", min_value=0.0, max_value=120.0, value=110.0, step=1.0)
    lor = st.number_input("قوة خطاب التوصية LOR (0–5)", min_value=0.0, max_value=5.0, value=4.0, step=0.5)
    research = st.selectbox("خبرة بحثية", options=[0, 1], format_func=lambda x: "نعم" if x == 1 else "لا")

# ===== شروط الجامعة =====
UNIVERSITY_LIMITS = {
    "gre": 190,
    "toefl": 70,
    "gpa": 5.0
}

reasons = []
tips = []

# ===== التحقق من كل معيار =====
if gre < UNIVERSITY_LIMITS["gre"]:
    reasons.append(f"درجة GRE ({gre}) أقل من الحد الأدنى المطلوب للجامعة ({UNIVERSITY_LIMITS['gre']})")
    tips.append("تركيز على مواد التخصص واخذ دورات مكثافة")

if toefl < UNIVERSITY_LIMITS["toefl"]:
    reasons.append(f"درجة TOEFL ({toefl}) أقل من الحد الأدنى المطلوب للجامعة ({UNIVERSITY_LIMITS['toefl']})")
    tips.append("التركيز على مهارات اللغة الإنجليزية وزيادة درجة TOEFL")

if gpa < UNIVERSITY_LIMITS["gpa"]:
    reasons.append(f"المعدل التراكمي GPA ({gpa}) أقل من الحد الأدنى المطلوب للجامعة ({UNIVERSITY_LIMITS['gpa']})")
    tips.append("تحسين المعدل التراكمي من خلال التركيز على المواد الدراسية")

# ===== عرض التحذيرات قبل التنبؤ =====
if reasons:
    st.warning("⚠️ بعض شروط الجامعة لم تتحقق، ولكن سيتم إجراء التنبؤ:")
    for r in reasons:
        st.write("•", r)
    st.info(f"⚠️ عتبة القبول للنموذج: {API_THRESHOLD}%")

# ===== زر التنبؤ =====
if st.button(" تنبؤ", use_container_width=True):
    x = np.array([[gre, toefl, rating, sop, lor, gpa, research]], dtype=float)

    try:
        x_s = scaler.transform(x)
        pred = float(model.predict(x_s)[0])
    except Exception as e:
        st.error("❌ خطأ أثناء التنبؤ")
        st.code(str(e))
        st.stop()

    pred = float(np.clip(pred, 0.0, 1.0))
    pct = pred * 100.0

    st.subheader("📊 النتيجة")
    st.metric("نسبة القبول", f"{pct:.2f}%")
    st.progress(int(round(pct)))

    # ===== القرار النهائي =====
    if pct >= API_THRESHOLD and not reasons:
        decision = "مقبول"
        st.success(f"✅ القرار النهائي: {decision}")
    elif pct >= API_THRESHOLD and reasons:
        decision = "مرفوض (شروط الجامعة غير مكتملة)"
        st.warning(f"⚠️ القرار النهائي: {decision}")
    else:
        decision = "مرفوض"
        st.error(f"❌ القرار النهائي: {decision}")

    # ===== التفاصيل =====
    with st.expander("📋 عرض التفاصيل"):
        st.json({
            "احتمالية_القبول": pred,
            "نسبة_القبول_%": pct,
            "عتبة_القبول_%": API_THRESHOLD,
            "تحقيق_شروط_الجامعة": "نعم" if not reasons else "لا",
            "شروط_الجامعة": UNIVERSITY_LIMITS,
            "أسباب_الرفض": reasons if reasons else "—",
            "نصائح_لتحسين_الملف": tips if tips else "—"
        })
