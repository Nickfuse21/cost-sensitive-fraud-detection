from datetime import datetime, timedelta

from fraudguard.features import FEATURES, FeatureStore, Txn

T0 = datetime(2020, 5, 1, 12, 0)


def f(values, name):
    return values[FEATURES.index(name)]


def txn(minutes, amount=20.0, category="grocery_pos", merchant="m1", card="c1"):
    return Txn(card, T0 + timedelta(minutes=minutes), amount, category, merchant)


def test_features_use_only_earlier_transactions():
    s = FeatureStore()
    first = s.features(txn(0))
    assert f(first, "card_history") == 0 and f(first, "n_24h") == 0
    assert f(first, "new_merchant") == -1  # no history: unknown, not "new"
    s.update(txn(0))
    again = s.features(txn(0))
    assert f(again, "card_history") == 1


def test_features_do_not_change_the_store():
    s = FeatureStore()
    s.update(txn(0))
    a = s.features(txn(10))
    b = s.features(txn(10))
    assert a == b and s.cards["c1"].amounts.n == 1


def test_velocity_windows_expire():
    s = FeatureStore()
    for m in (0, 10, 20):
        s.update(txn(m, amount=100))
    now = s.features(txn(30))
    assert f(now, "n_1h") == 3 and f(now, "amt_1h") == 300
    later = s.features(txn(60 * 5))
    assert f(later, "n_1h") == 0 and f(later, "n_24h") == 3
    week = s.features(txn(60 * 24 * 8))
    assert f(week, "n_7d") == 0


def test_card_profile_features():
    s = FeatureStore()
    for m in range(10):
        s.update(txn(m * 600, amount=20 + m % 3))
    big = s.features(txn(7000, amount=900, category="shopping_net", merchant="new-shop"))
    assert f(big, "amount_z_card") > 10
    assert f(big, "new_merchant") == 1
    assert f(big, "category_share") == 0
    assert f(big, "amount_ratio_card_max") > 30


def test_cards_are_independent():
    s = FeatureStore()
    s.update(txn(0, card="a"))
    assert f(s.features(txn(1, card="b")), "card_history") == 0
