"""Checks for the refusal detector and for rescoring saved predictions."""
import pytest

from common import REFUSAL, read_jsonl, write_json, write_jsonl


@pytest.mark.parametrize("text", [
    REFUSAL,
    "The provided passages do not contain any information about Table 3.",
    "The passages provided do not directly answer the question. However, [2] discusses a related method.",
    "None of the passages mention this method.",
    "There is no specific information about this in the given passages.",
    "The passages contain no information on this topic.",
    "The sampling rate is not explicitly stated in the provided passages.",
    "I cannot answer this question.",
    "The text does not provide information about the sampling rate.",
    "Passage [4] discusses the model of theta rhythms, but it does not mention any limits of that model.",
    "The software version used in the passages provided is not explicitly provided. However, it is often 1.0.",
    "The question cannot be answered from the passages.",
])
def test_refusals(text):
    from metrics import is_abstention

    assert is_abstention(text)


@pytest.mark.parametrize("text", [
    "The feature has not yet been implemented in other available tools [2].",
    "There were no significant differences in peak rates, directional information or tuning width [5].",
    "Neurons appear not to have context-invariant responses to specific objects [5].",
    "The method keeps relevant information while not affecting information from the other view [4].",
    "According to the passage, grid cells form a distributed representation [2].",
    "According to the passages, the network forms place fields [4]. However, the passages do not say why.",
    "[1] The optimiser is RMSProp. [3] also mentions shared gradient statistics.",
    "It uses a longer window [1]. The passages do not mention the exact length.",
])
def test_answers_are_not_refusals(text):
    from metrics import is_abstention

    assert not is_abstention(text)


def test_rescore_uses_current_metrics(tmp_path):
    from rescore import rescore

    row = {"id": "q1", "answerable": True, "gold_passage_ids": [2], "reference": "Not in available tools. [2]",
           "output": "It has not been implemented in available tools [2].", "abstained": True}
    write_jsonl(tmp_path / "predictions.jsonl", [row])
    write_json(tmp_path / "metrics.json", {"config": {"run_name": "x"}, "all": {"false_abstention_rate": 1.0}})
    old, new = rescore(tmp_path, {"q1": None})
    assert old["all"]["false_abstention_rate"] == 1.0
    assert new["all"]["false_abstention_rate"] == 0.0 and new["all"]["format_validity"] == 1.0
    assert new["config"] == {"run_name": "x"} and new["verified"]["n"] == 1
    assert read_jsonl(tmp_path / "predictions.jsonl")[0]["output"] == row["output"]
