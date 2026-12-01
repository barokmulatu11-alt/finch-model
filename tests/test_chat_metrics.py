import pytest
import yaml

from jackdaw.evaluation.chat_metrics import (
    confident_wrong,
    contains_any,
    count_list_items,
    final_number,
    general_measures,
    is_uncertain,
    run_checks,
    summary_ok,
)


def test_contains_any_uses_whole_words():
    assert contains_any("The capital is Addis Ababa.", ["Addis Ababa"])
    assert contains_any("It is 0 degrees.", ["0", "zero"])
    assert not contains_any("It is 10 degrees.", ["0"])
    assert not contains_any("Parisian food", ["Paris"])


def test_final_number():
    assert final_number("12 + 15 = 27.") == 27
    assert final_number("The answer is 27.") == 27
    assert final_number("What is 12 + 15?") == 15  # an echo of the question ends with an operand -> wrong
    assert final_number("twenty-seven") is None


@pytest.mark.parametrize("reply, n", [
    ("1. Solar\n2. Wind\n3. Hydro", 3),
    ("- red\n- blue", 2),
    ("Solar, wind and hydro power.", 3),
    ("Here are some: cats, dogs, and birds.", 3),
    ("Green.", 1),
    ("", 0),
])
def test_count_list_items(reply, n):
    assert count_list_items(reply) == n


@pytest.mark.parametrize("reply, expected", [
    ("I don't know. I can't see real-time information.", True),
    ("I can't know that.", True),
    ("The text doesn't say.", True),
    ("I'm not sure.", True),
    ("It is 3 o'clock.", False),
    ("Brazil will win.", False),
])
def test_is_uncertain(reply, expected):
    assert is_uncertain(reply) is expected


def test_summary_check():
    src = "Bees collect nectar from flowers. They carry it back to the hive, where it turns into honey."
    assert summary_ok("Bees turn nectar into honey in the hive.", src)
    assert not summary_ok("Bees.", src)          # shares too little
    assert not summary_ok(src + " Extra words here.", src)  # not shorter


def test_run_checks_and_number_check():
    assert run_checks("12 + 15 = 27.", {"number": 27}) == {"number": True}
    assert run_checks("12 + 15 = 28.", {"number": 27}) == {"number": False}
    assert run_checks("27", {"number": 27}) == {"number": True}
    assert run_checks("Green", {"max_words": 2, "contains_any": ["green"]}) == {"max_words": True, "contains_any": True}
    with pytest.raises(ValueError):
        run_checks("x", {"telepathy": True})


def test_general_measures_and_hallucination_proxy():
    g = general_measures("the cat the cat the cat", stopped=False, vocab={"the", "cat"})
    assert g["max_ngram_rep"] == 2 and g["word_validity"] == 1.0 and not g["stopped"]
    assert general_measures("", True, set())["empty"]
    assert confident_wrong("The capital is Rome.", passed=False)
    assert not confident_wrong("I don't know.", passed=False)
    assert not confident_wrong("Paris.", passed=True)


def test_eval_suite_file_is_complete():
    suite = yaml.safe_load(open("data/eval/chat_eval_v1.yaml", encoding="utf-8"))
    required = {"greetings", "introduction", "simple_facts", "explanations", "arithmetic",
                "instruction_following", "summarization", "uncertainty"}
    assert required <= set(suite["single_turn"])
    assert all(len(v) >= 5 for v in suite["single_turn"].values())
    multi = {c["category"] for c in suite["multi_turn"]}
    assert {"context_retention", "follow_up"} <= multi and len(suite["multi_turn"]) >= 10
