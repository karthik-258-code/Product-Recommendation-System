import csv

import numpy as np
import pandas as pd
import pytest

import build_data
import recommender


def make_rows(*rows):
    columns = ["InvoiceNo", "StockCode", "Description", "Quantity", "UnitPrice"]
    return pd.DataFrame(rows, columns=columns).assign(InvoiceDate=pd.Timestamp("2011-01-01"))


def make_sales(orders):
    """orders is a list of strings such as "ab", an order with products a and b."""
    codes = {"a": "10001", "b": "10002", "c": "10003", "d": "10004"}
    names = {"a": "RED MUG", "b": "TEA POT", "c": "BLUE MUG", "d": "GARDEN SPADE"}
    rows = [(f"5{i:05}", codes[p], names[p], 1, 2.0) for i, order in enumerate(orders) for p in order]
    return recommender.clean_sales(make_rows(*rows))


def test_only_real_sales_are_kept():
    sales = recommender.clean_sales(make_rows(
        ("536365", " 85123a ", "  WHITE  HEART ", 6, 2.55),
        ("C536365", "85123A", "WHITE HEART", -6, 2.55),
        ("536366", "POST", "POSTAGE", 1, 18.0),
        ("536367", "85123A", "damaged", -5, 0.0),
        ("536368", "85123A", "WHITE HEART", 1, 0.0),
        ("536369", "85123A", None, 1, 2.55),
    ))
    assert sales[["order", "code", "name"]].values.tolist() == [["536365", "85123A", "WHITE HEART"]]


def test_catalog_uses_the_usual_name_and_price():
    sales = recommender.clean_sales(make_rows(
        ("1", "10001", "RED MUG", 1, 0.29),
        ("2", "10001", "RED MUG", 1, 0.29),
        ("3", "10001", "RED MUGS", 1, 50.0),
        ("4", "10002", "TEA POT", 1, 5.0),
    ))
    catalog = recommender.make_catalog(sales)
    assert catalog.values.tolist() == [["10001", "RED MUG", 0.29, 3], ["10002", "TEA POT", 5.0, 1]]


def test_bought_together_counts_orders_not_rows():
    sales = make_sales(["ab", "ab", "aab", "c"])
    scores, together = recommender.bought_together(sales, ["10001", "10002", "10003"])
    assert together[0, 1] == together[1, 0] == 3
    assert scores[0, 1] == pytest.approx(3 / (3 + recommender.CAUTION))
    assert not scores[2].any() and not scores.diagonal().any()


def test_pairs_seen_rarely_are_ignored():
    scores, _ = recommender.bought_together(make_sales(["ab", "ab", "a", "b"]), ["10001", "10002"])
    assert not scores.any()


def test_bought_together_comes_before_similar_names():
    together = np.array([[0, 0.01, 0, 0], [0.01, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    names = recommender.similar_names(["RED MUG", "TEA POT", "BLUE MUG", "GARDEN SPADE"])
    assert recommender.recommend(together, names, 2) == [[1, 2], [0], [0], []]


def test_build_writes_files_the_app_can_read(tmp_path):
    from app import load_products

    build_data.build(make_sales(["ab"] * 4 + ["c", "d"]), tmp_path)
    products = load_products(tmp_path)
    assert list(products) == ["10001", "10002", "10003", "10004"]
    assert products["10001"]["name"] == "Red mug"
    found = [(r["product"]["code"], r["orders_together"]) for r in products["10001"]["recommendations"]]
    assert found == [("10002", 4), ("10003", 0)]
    assert products["10004"]["recommendations"] == []


def test_published_data_is_complete():
    with open(build_data.DATA / "products.csv", encoding="utf-8", newline="") as file:
        products = {row["code"]: row for row in csv.DictReader(file)}
    with open(build_data.DATA / "recommendations.csv", encoding="utf-8", newline="") as file:
        pairs = [(row["code"], row["recommended"]) for row in csv.DictReader(file)]
    assert len(products) > 3000
    assert all(float(p["price"]) > 0 and p["name"] for p in products.values())
    assert len(pairs) == len(set(pairs))
    assert all(a != b and a in products and b in products for a, b in pairs)
    assert len({a for a, _ in pairs}) / len(products) > 0.99
