"""Arabic text normalisation shared by keyword matching and lexical search."""
import re

_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_CHARS = str.maketrans("أإآٱىة٠١٢٣٤٥٦٧٨٩٬٫", "اااايه0123456789,.")
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def normalize(text: str) -> str:
    text = _DIACRITICS.sub("", text).translate(_CHARS).lower()
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 5,000 -> 5000
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    result = []
    for word in re.findall(r"\w+", normalize(text)):
        for prefix in _PREFIXES:
            if word.startswith(prefix) and len(word) - len(prefix) >= 3:
                word = word[len(prefix):]
                break
        result.append(word)
    return result


def contains(text: str, phrase: str) -> bool:
    """Substring match after normalisation; numbers must match whole ("13" is not in "130")."""
    pattern = re.escape(normalize(phrase))
    if pattern[:1].isdigit():
        pattern = r"(?<!\d)" + pattern
    if pattern[-1:].isdigit():
        pattern += r"(?!\d)"
    return bool(pattern) and re.search(pattern, normalize(text)) is not None


def agent_lines(transcript: str) -> str:
    """Only what the agent said. An untagged transcript is returned whole."""
    lines, speaker, found = [], None, False
    for line in transcript.splitlines():
        match = re.match(r"\s*(الموظف|العميل|employee|agent|client|customer)\s*:\s*(.*)", line, re.I)
        if match:
            found = True
            speaker = "agent" if match[1].lower() in ("الموظف", "employee", "agent") else "client"
            line = match[2]
        if speaker == "agent":
            lines.append(line)
    return "\n".join(lines) if found else transcript
