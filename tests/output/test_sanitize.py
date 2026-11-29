"""HTML of the hints (qgen.output.sanitize, nh3): allowed tags only, no attributes."""

import pytest

from qgen.output import clean_hint_html
from qgen.output.sanitize import HINT_TAGS, clean_strings, has_visible_text, strip_control_chars
from tests.output.data import build, question, section


@pytest.mark.parametrize(
    ("dirty", "clean"),
    [
        ("<p>a<script>alert('x')</script>b</p>", "<p>ab</p>"),
        ('<p onclick="steal()">a</p>', "<p>a</p>"),
        ('<p style="color:red">a</p>', "<p>a</p>"),
        ("<style>p{display:none}</style><p>a</p>", "<p>a</p>"),
        ('<p>a<img src="x" onerror="steal()"></p>', "<p>a</p>"),
        ('<a href="javascript:steal()">odkaz</a>', "odkaz"),
        ('<div class="x"><p>a</p></div>', "<p>a</p>"),
    ],
)
def test_dangerous_html_is_removed(dirty, clean):
    assert clean_hint_html(dirty) == clean


def test_allowed_tags_stay():
    allowed = ("<p>a<br><strong>b</strong><em>c</em><code>d</code><sub>1</sub><sup>2</sup></p>"
               "<ul><li>e</li></ul><ol><li>f</li></ol><pre>g</pre>")
    assert clean_hint_html(allowed) == allowed
    assert HINT_TAGS == {"p", "br", "strong", "em", "ul", "ol", "li", "code", "pre", "sub", "sup"}


def test_visible_text():
    assert has_visible_text("<p>a</p>")
    assert not has_visible_text("<p> <br> </p>")
    assert not has_visible_text("")
    assert not has_visible_text("<p>&nbsp;</p>")


def test_hint_empty_after_cleaning_is_dropped_with_invalid_hint():
    questions = [
        question(1, hints=("<script>alert(1)</script>",)),
        question(1, hints=('<p onclick="x">eko.pdf, strana 1</p><img src=x>',)),
        question(1, hints=("<style>p{}</style><p> </p>",)),
    ]
    out = build([section(1, "A")], questions)
    first, second, third = out.result.units[0].questions  # the questions stay
    assert first.hints == [] and third.hints == []
    assert [h.model_dump() for h in second.hints] == [{"name": "Zdroj", "url": "<p>eko.pdf, strana 1</p>"}]
    assert [(w.code, w.message) for w in out.report.warnings] == [
        ("invalid_hint", "Question 1: hint 1 was removed: no text after HTML cleaning."),
        ("invalid_hint", "Question 3: hint 1 was removed: no text after HTML cleaning."),
    ]
    assert out.dropped == 0


def test_control_chars_are_removed_from_text():
    assert strip_control_chars("a\x00b\x07c\x1fd\ud800e") == "abcde"
    assert strip_control_chars("riadok\n\ttab\r\n") == "riadok\n\ttab\r\n"
    assert clean_strings({"k\x00": ["a\x00", ("b\x01",), 1, None]}) == {"k": ["a", ["b"], 1, None]}


def test_nul_in_question_and_section_does_not_reach_units_or_report():
    """PostgreSQL jsonb in ECEH rejects \u0000 (SQLSTATE 22P05): the result could not be saved."""
    questions = [
        question(1, name="Znak \x00", description="Čím končí reťazec v C? '\x00'",
                 question_type="choice", keywords=("nul\x00",),
                 choices=[{"text": "'\x00'", "is_correct": True}, {"text": "'\n'", "is_correct": False}]),
    ]
    out = build([section(1, "Reťazce\x00 v C")], questions)
    units_json = out.result.model_dump_json()
    report_json = out.report.model_dump_json()
    assert "\u0000" not in units_json and "\x00" not in units_json
    assert "\u0000" not in report_json and "\x00" not in report_json
    [q] = out.result.units[0].questions
    assert q.name == "Znak"
    assert q.description == "Čím končí reťazec v C? ''"
    assert [c.text for c in q.choices] == ["''", "'\n'"]
    assert out.dropped == 0
