import pytest

from qa.config import AutoFail, Bonus, Item, Scorecard


@pytest.fixture
def scorecard() -> Scorecard:
    return Scorecard(
        pass_mark=80,
        items=[
            Item(id="greeting", section="s", name="Greeting", points=5, criteria="c"),
            Item(id="intro", section="s", name="Intro", points=10, criteria="c", call_types=["Fresh Lead"]),
            Item(id="deadline", section="s", name="Deadline", points=20, criteria="c", call_types=["Follow-up"]),
            Item(id="objection", section="s", name="Objection", points=2.5, criteria="c", optional=True),
        ],
        auto_fail=[
            AutoFail(id="rude", name="Rude", criteria="c"),
            AutoFail(id="false_info", name="False info", criteria="c", source="claims"),
        ],
        bonus=[Bonus(id="referral", name="Referral", points=15, criteria="c")],
    )
