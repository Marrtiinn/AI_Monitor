"""Arabic text rendering of a report."""
from qa.models import Report, ScoreLine

STATUS = {
    "pass": "✅ مطبق",
    "fail": "❌ غير مطبق",
    "not_applicable": "➖ لا ينطبق",
    "not_evaluated": "❔ لم يُقيَّم",
    "auto_fail": "⛔ رسوب تلقائي",
    "bonus": "⭐ مكافأة",
}
VERDICT = {"supported": "✅ صحيح", "contradicted": "❌ مخالف للملف", "not_found": "❔ غير موجود في الملف"}
CLAIM_TYPE = {
    "price": "السعر", "instructor": "المدرب", "content": "المحتوى",
    "schedule": "المدة والحضور", "payment": "الدفع", "other": "أخرى",
}


def impact(line: ScoreLine) -> str:
    if line.status == "auto_fail":
        return "السكور = 0%"
    return f"{line.points:+g}%" if line.points else "0%"


def errors(report: Report) -> list[str]:
    return [
        f"{line.name} [{impact(line)}]: {line.evidence}"
        for line in report.result.lines if line.status in ("auto_fail", "fail")
    ]


def _bullets(rows: list[str]) -> str:
    return "\n".join(f"* {row}" for row in rows) or "* لا يوجد"


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def format_report(report: Report) -> str:
    evaluation, result = report.evaluation, report.result
    table = "\n".join(
        f"| {_cell(x.section)} | {_cell(x.name)} | {STATUS[x.status]} | {impact(x)} |" for x in result.lines
    )
    claims = [
        f"{VERDICT[c.verdict]} ({CLAIM_TYPE[c.claim.type]}): {c.claim.statement} - {c.explanation}"
        for c in report.claims
    ]
    return f"""🎧 نص المكالمة:
{evaluation.transcription}

📌 نوع المكالمة:
{evaluation.call_type}

📊 ملخص السكور:
* السكور النهائي: {result.score:g}%
* هل يوجد Auto Fail: {"نعم" if result.auto_fail else "لا"}

❌ الأخطاء:
{_bullets(errors(report))}

🔎 التحقق من معلومات الدورة:
{_bullets(claims)}

📋 جدول التقييم:

| القسم | العنصر | الحالة | التأثير |
| :--- | :--- | :---: | :---: |
{table}

🧠 ملاحظات الكواليتي (Coaching):

نقاط القوة:
{_bullets(evaluation.strengths)}

أهم الأخطاء:
{_bullets(evaluation.main_errors)}

خطة التحسين:
{_bullets(evaluation.improvement_plan)}

🤖 تحليل ذكي (تقدير النموذج):
* نوع العميل: {evaluation.client_type}
* نسبة الإغلاق: {evaluation.closing_probability}

إشارات الشراء:
{_bullets(evaluation.buying_signals)}

فرص ضائعة:
{_bullets(evaluation.missed_opportunities)}"""
