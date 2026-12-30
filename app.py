import datetime
import html
import os
import tempfile
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from qa.coach import coach_offline, coach_with_gemini
from qa.config import Config, ConfigError, load_config, load_example_config
from qa.demo import load_demo_reports
from qa.gemini import GeminiAuditor
from qa.offline import analyze_offline
from qa.report import CLAIM_TYPE, STATUS, VERDICT, format_report, impact

# Must be the first Streamlit command
st.set_page_config(
    page_title="منصة تقييم جودة مكالمات المبيعات",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_dotenv()

custom_css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@300;400;500;700;800;900&display=swap');

/* Apply Arabic font and RTL universally */
html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"], .stApp {
    font-family: 'Tajawal', sans-serif !important;
    direction: RTL !important;
    text-align: right !important;
}

/* Sidebar Styling Overrides */
[data-testid="stSidebar"], [data-testid="stSidebar"] * {
    direction: RTL !important;
    text-align: right !important;
    font-family: 'Tajawal', sans-serif !important;
}

[data-testid="stSidebar"] {
    background-color: #0f172a !important; /* Dark charcoal/navy sidebar */
    color: #f8fafc !important;
    border-left: 1px solid #1e293b;
}

[data-testid="stSidebarNav"] {
    display: none !important; /* Custom sidebar navigation structure */
}

/* Metrics and Cards Styling */
.metric-box {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border-radius: 12px;
    padding: 18px;
    color: white;
    box-shadow: 0px 4px 20px rgba(0, 0, 0, 0.08);
    border: 1px solid #334155;
    margin-bottom: 15px;
    text-align: center;
}

.score-badge {
    font-size: 2.2rem;
    font-weight: 800;
    margin: 5px 0;
}

.score-badge.green {
    color: #10b981;
    text-shadow: 0 0 10px rgba(16, 185, 129, 0.2);
}

.score-badge.red {
    color: #ef4444;
    text-shadow: 0 0 10px rgba(239, 68, 68, 0.2);
}

/* Chat Input alignment */
.stChatInputContainer {
    direction: rtl !important;
}

.stChatInput textarea {
    text-align: right !important;
    direction: rtl !important;
    font-family: 'Tajawal', sans-serif !important;
}

/* Table Style Override for RTL */
div[data-testid="stTable"] table {
    direction: rtl !important;
    text-align: right !important;
}

th, td {
    text-align: right !important;
}

/* Button RTL text support */
button div p {
    text-align: right !important;
    direction: rtl !important;
}

/* Alerts */
div[data-testid="stNotification"] {
    direction: rtl !important;
    text-align: right !important;
}
/* Keep Streamlit's icon font, which the font rules above would replace */
[data-testid="stIconMaterial"], [data-testid="stSidebar"] [data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
    direction: ltr !important;
}

[data-testid="stSidebar"] .stButton button {
    background-color: #1e293b !important;
    border-color: #334155 !important;
    color: #f8fafc !important;
}

[data-testid="stMarkdownContainer"] ul {
    padding-right: 1.5rem !important;
}
</style>
"""

st.markdown(custom_css, unsafe_allow_html=True)

SOURCE = {
    "gemini": "تحليل Gemini",
    "offline": "مطابقة كلمات مفتاحية (بدون API)",
    "demo": "مثال تجريبي خيالي",
}
PASTE, AUDIO = "لصق نص المكالمة", "تحميل ملف صوتي"


@st.cache_resource(show_spinner=False, max_entries=4)
def get_auditor(api_key: str, config_json: str) -> GeminiAuditor:
    """Cached so the course file is embedded once, and again only when a config file changes."""
    return GeminiAuditor(Config.model_validate_json(config_json), api_key)


def bullets(rows: list[str]) -> None:
    st.markdown("\n".join(f"- {row}" for row in rows) or "- لا يوجد")


def render_chat_message(role, content):
    """Renders customized RTL message bubbles for user and coaching bot."""
    if role == "user":
        bg_color = "#f1f5f9" # Light gray
        text_color = "#334155"
        speaker_name = "👤 المدقق / مدير المبيعات"
        align_margin = "margin-left: 20%; margin-right: 0px;"
        border_radius = "12px 12px 0px 12px"
    else:
        bg_color = "#eff6ff" # Soft premium blue
        text_color = "#1e40af"
        speaker_name = "🤖 مساعد الكواليتي التدريبي"
        align_margin = "margin-right: 20%; margin-left: 0px;"
        border_radius = "12px 12px 12px 0px"
        
    content = html.escape(content, quote=False)
    st.markdown(
        f"""
        <div style="direction: rtl; text-align: right; margin-bottom: 12px; padding: 12px 16px; 
                    background-color: {bg_color}; color: {text_color}; border-radius: {border_radius}; 
                    box-shadow: 0px 2px 4px rgba(0, 0, 0, 0.02); {align_margin} border: 1px solid rgba(0, 0, 0, 0.03);">
            <div style="font-weight: 700; font-size: 0.82em; opacity: 0.85; margin-bottom: 4px;">{speaker_name}</div>
            <div style="font-size: 0.95em; line-height: 1.6; white-space: pre-line;">{content}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def new_session(name: str, report, timestamp: str, company) -> dict:
    return {"name": name, "timestamp": timestamp, "report": report, "company": company, "chat_history": []}


# ==========================================
# Configuration and session state
# ==========================================

try:
    config = load_config()
except ConfigError as error:
    st.error(f"خطأ في ملفات الإعداد: {error}")
    st.stop()

if "sessions" not in st.session_state:
    example_company = load_example_config().company
    st.session_state.sessions = {
        f"demo_{n}": new_session(name, report, "-", example_company)
        for n, (name, report) in enumerate(load_demo_reports(), 1)
    }
    st.session_state.current_session_id = "demo_1"

# ==========================================
# Sidebar
# ==========================================

st.sidebar.markdown(
    """
    <div style='text-align: center; margin-bottom: 20px;'>
        <h2 style='color: #3b82f6; margin-bottom: 5px; font-weight: 800;'>Martin QA 📋</h2>
        <p style='color: #94a3b8; font-size: 0.9em;'>منصة تقييم جودة المكالمات</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.sidebar.button("➕ مكالمة جديدة", width="stretch"):
    st.session_state.current_session_id = None
    st.rerun()

with st.sidebar.expander("⚙️ مفتاح Gemini API"):
    st.caption("بدون مفتاح تُحلَّل النصوص بمطابقة الكلمات المفتاحية فقط، ولا يمكن تحليل الملفات الصوتية.")
    typed_key = st.text_input("المفتاح", type="password")

api_key = typed_key or os.getenv("GEMINI_API_KEY", "")

st.sidebar.markdown("#### 📜 سجل المكالمات")
for sid, entry in st.session_state.sessions.items():
    outcome = entry["report"].result
    label = f"{'🟢' if outcome.passed else '🔴'} {entry['name']} ({outcome.score:g}%)"
    if st.sidebar.button(label, key=f"btn_{sid}", width="stretch"):
        st.session_state.current_session_id = sid
        st.rerun()

st.sidebar.caption("Powered by Martin.")

# ==========================================
# Main page
# ==========================================

st.title("🛡️ لوحة تدقيق جودة مكالمات المبيعات")
if config.is_example:
    st.warning(
        "الإعدادات الحالية أمثلة خيالية. لتقييم مكالمات حقيقية أضف ملفات scorecard.yaml و courses.yaml و company.yaml.",
        icon="⚠️",
    )
if not api_key:
    st.info("لا يوجد مفتاح Gemini: التحليل بمطابقة الكلمات المفتاحية، وهو تقريبي ولا يقيّم كل البنود.", icon="ℹ️")


def render_new_call() -> None:
    st.markdown("### ➕ تحليل مكالمة جديدة")
    inputs, info = st.columns([2, 1])
    with inputs:
        title = st.text_input("📝 عنوان المكالمة")
        mode = st.radio("📥 طريقة الإدخال", [PASTE, AUDIO], horizontal=True)
        audio, transcript = None, ""
        if mode == AUDIO:
            audio = st.file_uploader("التسجيل الصوتي", type=["mp3", "wav", "m4a", "ogg"])
            if audio:
                st.audio(audio)
        else:
            transcript = st.text_area("نص المكالمة", height=200, placeholder="الموظف: ...\nالعميل: ...")
        clicked = st.button("بدء التحليل", type="primary", width="stretch")
    with info:
        st.markdown(f"##### 📋 معايير التقييم ({config.company.name})")
        sections: dict[str, list[str]] = {}
        for item in config.scorecard.items:
            sections.setdefault(item.section, []).append(f"{item.name} (-{item.points:g})")
        bullets([f"**{section}:** {'، '.join(names)}" for section, names in sections.items()])
        if config.scorecard.auto_fail:
            st.markdown("**رسوب تلقائي:** " + "، ".join(c.name for c in config.scorecard.auto_fail))

    if not clicked:
        return
    if not title.strip():
        st.error("اكتب عنوان المكالمة.")
        return
    if mode == AUDIO and not audio:
        st.error("حمّل ملفاً صوتياً.")
        return
    if mode == AUDIO and not api_key:
        st.error("تحليل الملفات الصوتية يحتاج إلى مفتاح Gemini API.")
        return
    if mode == PASTE and not transcript.strip():
        st.error("الصق نص المكالمة.")
        return

    with st.spinner("جاري التحليل..."):
        try:
            if not api_key:
                report = analyze_offline(config, transcript)
            else:
                auditor = get_auditor(api_key, config.model_dump_json())
                if audio:
                    with tempfile.TemporaryDirectory() as folder:
                        path = Path(folder) / f"call{Path(audio.name).suffix.lower()}"
                        path.write_bytes(audio.getbuffer())
                        report = auditor.analyze(audio_path=str(path))
                else:
                    report = auditor.analyze(transcript=transcript)
        except Exception as error:
            st.error(f"فشل تحليل المكالمة: {error}")
            return
    new_id = str(uuid.uuid4())
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    st.session_state.sessions[new_id] = new_session(title.strip(), report, timestamp, config.company)
    st.session_state.current_session_id = new_id
    st.rerun()


def render_report(session: dict) -> None:
    report = session["report"]
    evaluation, result = report.evaluation, report.result

    title, score = st.columns([3, 1])
    with title:
        st.subheader(f"📞 {session['name']}")
        st.markdown(f"🕒 {session['timestamp']} | {SOURCE[report.source]}")
        skipped = sum(line.status == "not_evaluated" for line in result.lines)
        if skipped:
            st.warning(f"لم يُقيَّم {skipped} من {len(evaluation.items) + skipped} بنداً، ولم تُخصم نقاطها. السكور جزئي.")
    with score:
        st.markdown(
            f"""
            <div class="metric-box">
                <div style="font-size: 0.85em; font-weight: 700; color: #94a3b8;">السكور النهائي</div>
                <div class="score-badge {'green' if result.passed else 'red'}">{result.score:g}%</div>
                <div style="color: #ef4444; font-size: 0.85em; font-weight: 700;">{'⚠️ Auto-Fail' if result.auto_fail else ''}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    columns = st.columns(4)
    columns[0].metric("📌 نوع المكالمة", evaluation.call_type)
    columns[1].metric("🧠 تصنيف العميل", evaluation.client_type)
    columns[2].metric("🔮 نسبة الإغلاق (تقدير)", evaluation.closing_probability)
    columns[3].metric("🚨 Auto Fail", "رسوب تلقائي" if result.auto_fail else "لا")

    dashboard, raw = st.tabs(["🎨 لوحة التدقيق", "📄 التقرير النصي"])
    with dashboard:
        left, right = st.columns(2)
        with left:
            st.markdown("#### 🎧 نص المكالمة")
            transcript = html.escape(evaluation.transcription)
            transcript = transcript.replace("الموظف:", "<b>👤 الموظف:</b>").replace("العميل:", "<b>🗣️ العميل:</b>")
            transcript = transcript.replace("\n", "<br/>")
            st.markdown(
                f"""<div style="background-color: #000000; color: #f8fafc; border-radius: 10px; padding: 15px;
                border: 1px solid #e2e8f0; max-height: 400px; overflow-y: auto; font-size: 0.95rem;
                line-height: 1.7; direction: rtl; text-align: right;">{transcript}</div>""",
                unsafe_allow_html=True,
            )
            st.markdown("#### 🎯 إشارات الشراء")
            bullets(evaluation.buying_signals)
            st.markdown("#### 💔 الفرص الضائعة")
            bullets(evaluation.missed_opportunities)
        with right:
            st.markdown("#### 📋 جدول التقييم")
            st.dataframe(
                pd.DataFrame([
                    {"القسم": x.section, "العنصر": x.name, "الحالة": STATUS[x.status],
                     "التأثير": impact(x), "الدليل": x.evidence}
                    for x in result.lines
                ]),
                hide_index=True,
            )
            good, bad = st.columns(2)
            with good:
                st.markdown("**🟢 نقاط القوة**")
                bullets(evaluation.strengths)
            with bad:
                st.markdown("**🔴 أهم الأخطاء**")
                bullets(evaluation.main_errors)
            st.markdown("**📋 خطة التحسين**")
            bullets(evaluation.improvement_plan)

        st.markdown("#### 🔎 التحقق من معلومات الدورة")
        if report.source == "offline":
            st.caption("بدون API يُتحقق من السعر واسم المدرب فقط.")
        if report.claims:
            st.dataframe(
                pd.DataFrame([
                    {"النوع": CLAIM_TYPE[c.claim.type], "تصريح الموظف": c.claim.statement,
                     "النتيجة": VERDICT[c.verdict], "التوضيح": c.explanation, "المرجع": " | ".join(c.facts)}
                    for c in report.claims
                ]),
                hide_index=True,
            )
        else:
            st.markdown("لم تُرصد تصريحات قابلة للتحقق.")
    with raw:
        text = format_report(report)
        st.text_area("نص التقرير", text, height=500)
        st.markdown(text)


def render_chat(session: dict) -> None:
    st.divider()
    st.markdown("### 🤖 مساعد التدريب")
    for message in session["chat_history"]:
        render_chat_message(message["role"], message["content"])
    question = st.chat_input("اكتب سؤالك عن هذه المكالمة")
    if not question:
        return
    render_chat_message("user", question)
    try:
        with st.spinner("جاري كتابة الرد..."):
            if api_key:
                reply = coach_with_gemini(question, session["report"], session["company"], api_key)
            else:
                reply = coach_offline(question, session["report"], session["company"])
    except Exception as error:
        st.error(f"تعذر الحصول على رد: {error}")
        return
    session["chat_history"] += [{"role": "user", "content": question}, {"role": "assistant", "content": reply}]
    st.rerun()


if st.session_state.current_session_id is None:
    render_new_call()
else:
    current = st.session_state.sessions[st.session_state.current_session_id]
    render_report(current)
    render_chat(current)
