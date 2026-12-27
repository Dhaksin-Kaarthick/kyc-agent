import pytest

from kyc.evaluation.agreement import cohen_kappa, disagreements


def test_identical_answers_give_one() -> None:
    assert cohen_kappa({"p1": "same", "p2": "different"}, {"p1": "same", "p2": "different"}) == 1.0


def test_hand_worked_example() -> None:
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: agreement 0.7, by luck 0.5, so 0.2 / 0.5.
    answers = [("y", "y")] * 20 + [("y", "n")] * 5 + [("n", "y")] * 10 + [("n", "n")] * 15
    first = {f"p{i}": a for i, (a, _) in enumerate(answers)}
    second = {f"p{i}": b for i, (_, b) in enumerate(answers)}
    assert cohen_kappa(first, second) == pytest.approx(0.4)


def test_order_of_the_rows_does_not_matter() -> None:
    first = {"a": "same", "b": "different", "c": "not_sure"}
    second = {"c": "not_sure", "a": "same", "b": "same"}
    assert cohen_kappa(first, second) == cohen_kappa(first, dict(sorted(second.items())))


def test_one_answer_used_by_both_for_everything_has_no_kappa() -> None:
    with pytest.raises(ValueError, match="same single answer"):
        cohen_kappa({"a": "same", "b": "same"}, {"a": "same", "b": "same"})


def test_different_pairs_are_refused_by_name() -> None:
    with pytest.raises(ValueError, match="p2"):
        cohen_kappa({"p1": "same", "p2": "same"}, {"p1": "same"})


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_answer_is_refused_by_name(blank: str) -> None:
    with pytest.raises(ValueError, match="p2"):
        cohen_kappa({"p1": "same", "p2": blank}, {"p1": "same", "p2": "same"})


def test_disagreements_list_both_answers() -> None:
    first, second = {"b": "same", "a": "same"}, {"a": "same", "b": "not_sure"}
    assert disagreements(first, second) == [("b", "same", "not_sure")]
