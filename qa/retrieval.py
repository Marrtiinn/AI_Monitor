"""Turns the course and company files into facts and finds those relevant to a claim."""
import math
from collections import Counter
from collections.abc import Callable, Sequence

from pydantic import BaseModel

from qa.config import Company, Config, Course
from qa.text import tokens

# (texts, is_query) -> one vector per text
Embedder = Callable[[Sequence[str], bool], list[list[float]]]


class Fact(BaseModel):
    id: str
    title: str
    text: str


def _course_facts(number: int, course: Course) -> list[Fact]:
    price = f"السعر الأصلي {course.price.original:g} {course.price.currency}"
    if course.price.discounted is not None:
        price += f"، السعر بعد الخصم {course.price.discounted:g} {course.price.currency}"
    if course.price.notes:
        price += f". {course.price.notes}"
    schedule = [("المدة", course.duration), ("طريقة الحضور", course.format), ("الشهادة", course.certificate)]
    parts = {
        "price": price,
        "instructor": f"المدرب {course.instructor.name}. {course.instructor.bio}".strip(),
        "content": "محتوى الدورة: " + "، ".join(course.content)
        + (". البرامج والأدوات: " + "، ".join(course.tools) if course.tools else ""),
        "schedule": ". ".join(f"{label}: {value}" for label, value in schedule if value),
        "notes": ". ".join(course.notes),
    }
    title = "دورة " + " / ".join([course.name, *course.aliases])
    return [Fact(id=f"course{number}.{k}", title=title, text=v) for k, v in parts.items() if v]


def _company_facts(company: Company) -> list[Fact]:
    parts = {
        "intro": "، ".join(f.label for f in company.intro_facts),
        "payment": "طرق الدفع المتاحة (تقسيط، تحويل، كاش): " + "، ".join(company.payment_methods)
        if company.payment_methods else "",
        **{f"fact{n}": fact for n, fact in enumerate(company.facts, 1)},
    }
    return [Fact(id=f"company.{k}", title=f"شركة {company.name}", text=v) for k, v in parts.items() if v]


def build_facts(config: Config) -> list[Fact]:
    facts = [f for n, course in enumerate(config.courses, 1) for f in _course_facts(n, course)]
    return facts + _company_facts(config.company)


def _unit(vector: Sequence[float]) -> list[float]:
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


class Retriever:
    """Cosine similarity over embeddings, or over TF-IDF vectors when no embedder is given."""

    def __init__(self, facts: Sequence[Fact], embedder: Embedder | None = None):
        self.facts = list(facts)
        self.embedder = embedder
        documents = [f"{f.title}\n{f.text}" for f in self.facts]
        if embedder:
            self._vectors = [_unit(v) for v in embedder(documents, False)]
        else:
            counts = [Counter(tokens(d)) for d in documents]
            frequency = Counter(t for c in counts for t in c)
            self._idf = {t: math.log(1 + len(documents) / n) for t, n in frequency.items()}
            self._sparse = [self._tfidf(c) for c in counts]

    def _tfidf(self, counts: Counter) -> dict[str, float]:
        weights = {t: (1 + math.log(n)) * self._idf[t] for t, n in counts.items() if t in self._idf}
        length = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        return {t: w / length for t, w in weights.items()}

    def search(self, queries: Sequence[str], top_k: int = 5) -> list[list[Fact]]:
        if not queries:
            return []
        if self.embedder:
            scores = [
                [sum(a * b for a, b in zip(_unit(q), v)) for v in self._vectors]
                for q in self.embedder(queries, True)
            ]
        else:
            vectors = [self._tfidf(Counter(tokens(q))) for q in queries]
            scores = [[sum(w * d.get(t, 0) for t, w in q.items()) for d in self._sparse] for q in vectors]
        results = []
        for row in scores:
            ranked = sorted(range(len(row)), key=lambda i: -row[i])[:top_k]
            # TF-IDF gives exactly 0 when no word is shared.
            results.append([self.facts[i] for i in ranked if self.embedder or row[i] > 0])
        return results
