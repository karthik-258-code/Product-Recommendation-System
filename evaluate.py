"""Measures the recommendations on orders that were not used to make them.

Usage: python evaluate.py path/to/online+retail.zip

Everything is learned from orders before November 2011. Then, for each product in each later
order, it checks how many of the 4 recommendations are also in that order.
"""

import argparse

import numpy as np

import recommender

SPLIT = "2011-11-01"
COUNT = 4


def score(recommendations, orders):
    """Average share of recommendations that were bought, and share of products with at least one.

    Each order counts equally, so a few very large orders do not decide the result.
    """
    shares, any_right = [], []
    for order in orders:
        right = [len(set(recommendations[product]) & order) for product in order]
        shares.append(np.mean(right) / COUNT)
        any_right.append(np.mean([n > 0 for n in right]))
    return np.mean(shares), np.mean(any_right)


def evaluate(sales):
    before, after = sales[sales["date"] < SPLIT], sales[sales["date"] >= SPLIT]
    catalog = recommender.make_catalog(before)
    index = {code: i for i, code in enumerate(catalog["code"])}
    orders = [{index[code] for code in codes if code in index} for _, codes in after.groupby("order")["code"]]
    orders = [order for order in orders if len(order) > 1]

    together, _ = recommender.bought_together(before, list(index))
    names = recommender.similar_names(catalog["name"])
    best_sellers = [[j for j in range(COUNT + 1) if j != i][:COUNT] for i in range(len(index))]
    methods = {
        "Best sellers": best_sellers,
        "Similar names": recommender.recommend(np.zeros_like(names), names, COUNT),
        "Bought together": recommender.recommend(together, names, COUNT),
    }
    print(f"{len(orders):,} orders from {SPLIT}, {len(index):,} products\n")
    print(f"{'':16} {'bought':>8} {'at least one':>14}")
    for method, recommendations in methods.items():
        share, any_right = score(recommendations, orders)
        print(f"{method:16} {share:8.1%} {any_right:14.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the recommendations on later orders.")
    parser.add_argument("dataset", help="online+retail.zip or 'Online Retail.xlsx' from UCI")
    evaluate(recommender.read_sales(parser.parse_args().dataset))
