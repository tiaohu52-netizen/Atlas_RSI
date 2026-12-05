from copy import deepcopy
import random

import torch

from external.executors import creative_operator_controller as controller
from external.executors import creative_operator_specimen as study
from external.executors import specimen_creative as r7


def render(beats):
    rng = random.Random(207)
    book = r7.author_book()
    return [token for beat in beats for token in book.sentence(rng, "narr", beat, r7.NAMES_ALL[3:6])[0]] + [r7.T["EOS"]]


def present(row):
    return [event["present"] for event in row["events"]]


def test_legacy_metric_confuses_placement_and_marks_with_realized_content():
    cases = study.calibrate(r7.author_book(), 7651)["counterexamples"]
    assert all(record["legacy_insert_l1"] == 0.0 for record in cases.values())
    assert present(cases["at_anchors"]["position"]) == [1, 1]
    assert present(cases["moved_to_start"]["position"]) == [0, 0]
    assert cases["moved_to_start"]["position"]["unsupported_sentences_lower"] == 1
    assert present(cases["markers_only"]["position"]) == [0, 0]
    assert cases["markers_only"]["position"]["content"]["supported_marks"] == 0


def test_before_and_after_direction_require_the_correct_anchors():
    outline = ["talk", "reveal"]
    book = r7.author_book()
    correct = study.position_readout(render(["talk", "inner", "delay", "reveal"]), outline, book)
    wrong = study.position_readout(render(["talk", "delay", "inner", "reveal"]), outline, book)
    correct_alternative = study.position_readout(render(["talk", "delay", "reveal"]), outline, book)
    assert present(correct) == [1, 1]
    assert present(wrong) == [0, 0]
    assert present(correct_alternative) == [0, 1]
    assert [event["target"] for event in correct_alternative["events"]] == [0.5, 0.7]


def test_repeated_anchors_have_distinct_occurrences_and_omissions_are_visible():
    outline = ["talk", "talk", "reveal"]
    book = r7.author_book()
    found = study.position_readout(render(["talk", "inner", "talk", "delay", "reveal"]), outline, book)
    missing = study.position_readout(render(["talk", "inner", "reveal"]), outline, book)
    assert found["covered"] == 3
    assert present(found) == [1, 0, 1]
    assert missing["covered"] == 2
    assert present(missing) == [None, None, None]


def test_overlapping_types_and_a_missing_terminal_boundary_are_unidentified():
    book = r7.author_book()
    adjacent = study.position_readout(render(["meet", "sense", "sense"]), ["meet", "sense"], book)
    assert present(adjacent) == [None]
    book.insert_before["reveal"] = [("sense", 0.7)]
    overlap = study.position_readout(render(["meet", "sense", "reveal"]), ["meet", "reveal"], book)
    assert present(overlap) == [None, None]
    incomplete = study.position_readout(render(["meet", "sense"])[:-1], ["meet"], book)
    assert present(incomplete) == [None]
    assert not incomplete["format_ok"]


def test_same_insertion_type_can_be_identified_on_separate_anchor_slots():
    row = study.position_readout(render(["meet", "sense", "fight", "sense"]), ["meet", "fight"], r7.author_book())
    assert [event["index"] for event in row["events"]] == [0, 1]
    assert present(row) == [1, 1]
    assert row["unsupported_sentences_lower"] == 0


def test_incomplete_or_unbound_content_never_earns_event_credit():
    full = render(["talk", "inner"])
    token = next(tok for tok in full if tok in r7.BEAT_CONTENT["inner"])
    malformed = full[:full.index(token)] + [token, r7.T["EOS"]]
    result = study.position_readout(malformed, ["talk"], r7.author_book())
    assert result["content"]["malformed"] == 1
    assert present(result) == [0]
    assert not result["format_ok"]


def test_author_distribution_and_pair_score_accept_different_legal_choices():
    calibration = study.calibrate(r7.author_book(), 7651)["author_samples"]
    assert calibration["identified_rate"] == 1.0
    assert calibration["identified_mae"] < 0.04
    yes = study.position_readout(render(["talk", "inner"]), ["talk"], r7.author_book())
    no = study.position_readout(render(["talk"]), ["talk"], r7.author_book())
    assert study.location_rewards([yes, no]) == [1.0, 1.0]
    assert study.location_rewards([yes, yes]) == [-1.0, -1.0]
    assert study.location_rewards([no, no]) == [-1.0, -1.0]


def test_fast_distribution_loss_matches_original_loss_and_gradients():
    torch.set_num_threads(1)
    book = r7.author_book()
    data = r7.build_corpus(random.Random(13), book, r7.NAMES_ALL[:3], 2, mark=True)
    batch = r7.batchify_dist(data, book, floor=0.3)
    parent = r7.build_model(11).float()
    replica = deepcopy(parent)
    old = r7.dist_loss(parent, *batch)
    new = study.dist_loss(replica, *batch)
    torch.testing.assert_close(old, new, atol=1e-6, rtol=0)
    old.backward()
    new.backward()
    for a, b in zip(parent.parameters(), replica.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)


def test_traced_author_keeps_original_training_tokens_and_fits_observed_scores():
    book, generic = r7.author_book(), r7.author_generic()
    rng = random.Random(235)
    traced = controller.observed_corpus(rng, book, r7.NAMES_ALL[:3], 80, mark=True)
    original = r7.build_corpus(random.Random(235), book, r7.NAMES_ALL[:3], 80, mark=True)
    assert [{k: val for k, val in row.items() if k != "events"} for row in traced] == original
    control = controller.observed_corpus(rng, generic, r7.NAMES_ALL, 80, mark=True)
    scores, fit = controller.fit_scores(traced, control)
    assert len(fit) == 5
    assert scores["generic"]["reveal", "before", "delay"] < 0.03
    assert abs(scores["location"]["reveal", "before", "delay"] - 0.7) < 0.15
    assert scores["pooled"]["fight", "after", "sense"] == scores["pooled"]["meet", "after", "sense"]


def test_controller_decodes_real_model_content_and_opposite_placement():
    torch.set_num_threads(1)
    model = r7.build_model(21).float().eval()
    outline = ["talk", "reveal"]
    names = r7.NAMES_ALL[3:6]
    estimates = {("talk", "after", "inner"): 1.0, ("reveal", "before", "delay"): 1.0}
    plan, events = controller.choose_events(outline, estimates, random.Random(45))
    assert events == [(0, "after", "inner"), (1, "before", "delay")]
    [text], logprob, seen = controller.decode(model, [r7.prompt_of(names, outline)], [plan], 61)
    result = study.position_readout(text, outline, r7.author_book())
    assert present(result) == [1, 1]
    assert result["content"]["beats"] == ("talk", "inner", "delay", "reveal")
    assert result["format_ok"]
    assert result["covered"] == 2
    assert logprob < 0 and seen == len(text)
