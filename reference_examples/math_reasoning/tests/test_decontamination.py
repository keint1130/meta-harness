from add_semantic_decontamination import _parse_decision
from build_decontamination_manifest import exclusion_reason, pair_metrics


def test_decontamination_detects_variable_renamed_problem():
    left = (
        "There are m mathematicians and m languages. Every pair uses one language. "
        "For any three languages there is a triangle using exactly those languages."
    )
    right = (
        "There are n mathematicians and n languages. Every pair uses one language. "
        "For any three languages there is a triangle using exactly those languages."
    )
    assert exclusion_reason(pair_metrics(left, right)) is not None


def test_decontamination_keeps_unrelated_problem():
    left = "Find all integers n such that n squared plus one is prime."
    right = "Determine the area of a triangle with side lengths 3, 4, and 5."
    assert exclusion_reason(pair_metrics(left, right)) is None


def test_semantic_judge_decision_parser():
    assert _parse_decision('{"equivalent_candidate_numbers": [3, 1, 3]}', 3) == [1, 3]
