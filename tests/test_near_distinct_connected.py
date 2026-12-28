import itertools
import random

import polars as pl
import pytest

import pointblank as pb
from pointblank import _text
from pointblank._interrogation import CLUSTER_COLUMN


def _window(start: int) -> str:
    # Ten numbered words. With single words as n-grams, windows that start one word apart are alike
    # (9 / 11 = 0.82), and windows that start further apart aren't (at most 8 / 12 = 0.67)
    return " ".join(f"w{k}" for k in range(start, start + 10))


def _groups_in_buckets(monkeypatch, texts, bands, threshold=0.8):
    """
    Group `texts`, with the buckets of each band given as a list of labels (one per text), and check
    that the number of comparisons is the number of Jaccard similarities that were computed.
    """
    calls = []
    jaccard = _text.jaccard
    with monkeypatch.context() as m:
        m.setattr(_text, "lsh_params", lambda threshold, num_perm: (len(bands), 1))
        m.setattr(_text, "signatures", lambda shingles, num_perm: list(zip(*bands)))
        m.setattr(_text, "jaccard", lambda x, y: calls.append(1) or jaccard(x, y))
        groups, n_compared = _text.near_duplicate_groups(texts, "minhash", threshold, 1, 128)
    assert n_compared == len(calls)
    return groups, n_compared


def _reference_groups(texts, threshold, ngram, num_perm):
    """The connected components over every pair of texts that shares a bucket and is alike."""
    shingles = [_text.shingle_hashes(text, ngram) for text in texts]
    sigs = _text.signatures(shingles, num_perm)
    bands, rows = _text.lsh_params(threshold, num_perm)
    labels = list(range(len(texts)))
    for i, j in itertools.combinations(range(len(texts)), 2):
        candidates = any(
            sigs[i][band * rows : (band + 1) * rows] == sigs[j][band * rows : (band + 1) * rows]
            for band in range(bands)
        )
        if candidates and _text.jaccard(shingles[i], shingles[j]) >= threshold:
            labels = [labels[i] if label == labels[j] else label for label in labels]
    numbers = {}
    return [numbers.setdefault(label, len(numbers)) for label in labels]


@pytest.mark.parametrize("starts", list(itertools.permutations([0, 2, 1])))
def test_bridge_joins_two_texts_in_any_order(monkeypatch, starts):
    # Window 1 is like windows 0 and 2, which aren't like each other
    groups, _ = _groups_in_buckets(monkeypatch, [_window(k) for k in starts], [[0, 0, 0]])
    assert groups == [0, 0, 0]


def test_bridge_joins_established_groups(monkeypatch):
    # Windows 0 and 1 are a group, and so are 3, 4, and 5, until window 2 comes. Window 6 is then
    # only like the last member of the larger group
    texts = [_window(k) for k in (0, 1, 3, 4, 5, 2, 6)]
    groups, _ = _groups_in_buckets(monkeypatch, texts, [[0] * 7])
    assert groups == [0] * 7


def test_bridge_joins_more_than_two_groups(monkeypatch):
    # Each text lacks two other words of the bridge (18 / 20 = 0.9, and 16 / 20 = 0.8 without it)
    words = [f"w{k}" for k in range(20)]
    texts = [" ".join(words[:k] + words[k + 2 :]) for k in (0, 6, 12, 18)] + [" ".join(words)]
    assert _groups_in_buckets(monkeypatch, texts[:4], [[0] * 4], 0.85)[0] == [0, 1, 2, 3]
    assert _groups_in_buckets(monkeypatch, texts, [[0] * 5], 0.85)[0] == [0] * 5


def test_groups_that_are_not_connected_stay_apart(monkeypatch):
    texts = [_window(k) for k in (100, 0, 200, 2, 1)]
    groups, n_compared = _groups_in_buckets(monkeypatch, texts, [[0] * 5])

    # The groups are numbered in the order of their first text
    assert groups == [0, 1, 2, 1, 1]
    # Every pair is compared, as no group is found before the last text
    assert n_compared == 10


def test_bridge_with_normalized_duplicates(monkeypatch):
    texts = [_window(100), _window(0), _window(2), _window(0).upper() + "!", _window(1)]
    texts += [_window(2).title(), _window(100) + "."]
    # The buckets are those of the four texts that are distinct
    groups, _ = _groups_in_buckets(monkeypatch, texts, [[0] * 4])
    assert groups == [0, 1, 1, 1, 1, 1, 0]


def test_groups_are_joined_across_bands(monkeypatch):
    # The first band finds the groups of windows 0 and 1, and of 3 and 2. In the second one, window 2
    # is already in the group of window 3, and still has to be compared with the other group
    texts = [_window(k) for k in (0, 1, 3, 2)]
    first, second = [0, 0, 1, 1], [0, 0, 0, 0]
    assert _groups_in_buckets(monkeypatch, texts, [first]) == ([0, 0, 1, 1], 2)
    assert _groups_in_buckets(monkeypatch, texts, [first, second]) == ([0, 0, 0, 0], 6)
    # Nothing is compared again once the texts are in one group
    assert _groups_in_buckets(monkeypatch, texts, [first, second, second])[1] == 6

    # Two texts are joined by a third one that never shares a bucket with both
    texts = [_window(k) for k in (0, 2, 1)]
    assert _groups_in_buckets(monkeypatch, texts, [[0, 1, 0], [0, 1, 1]])[0] == [0, 0, 0]


@pytest.mark.parametrize("seed", range(5))
def test_groups_are_the_connected_components_of_the_candidates(seed):
    rng = random.Random(seed)
    texts = [_window(start) for start in rng.sample(range(60), 40)]
    texts += [" ".join(rng.sample(text.split(), 9)) for text in texts[:10]]
    for _ in range(4):
        rng.shuffle(texts)
        groups, _ = _text.near_duplicate_groups(texts, "minhash", 0.7, 1, 64)
        assert groups == _reference_groups(texts, 0.7, 1, 64)


def test_rows_near_distinct_does_not_depend_on_the_order_of_rows():
    # The first two texts are like the third one, and not like each other (their similarities, with
    # the default n-grams, are 0.92, 0.89, and 0.82)
    text = (
        "The library opens at nine in the morning and closes at six in the evening on every day of "
        "the week except Sunday, when it opens at noon and closes at four so that the staff can "
        "sort the books, repair the shelves, and get the reading rooms ready for the week ahead."
    )
    texts = [
        text.replace("The library", "The museum"),
        text.replace("the week ahead", "next month ahead"),
        text,
    ]
    for order in itertools.permutations(texts):
        tbl = pl.DataFrame({"text": [*order, "Tickets are free for children under twelve."]})
        validation = pb.Validate(tbl).rows_near_distinct(columns="text").interrogate()

        assert validation.n_failed(i=1, scalar=True) == 3
        assert validation.n_passed(i=1, scalar=True) == 1
        extract = validation.get_data_extracts(i=1, frame=True)
        assert extract[CLUSTER_COLUMN].to_list() == [1, 1, 1]
