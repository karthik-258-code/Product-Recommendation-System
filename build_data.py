"""Makes the two small files in data/ that the app reads.

Usage: python build_data.py path/to/online+retail.zip
"""

import argparse
import csv
from pathlib import Path

import recommender

DATA = Path(__file__).parent / "data"
COUNT = 6


def write(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{path.name}: {len(rows):,} rows")


def build(sales, folder):
    catalog = recommender.make_catalog(sales)
    codes = list(catalog["code"])
    scores, together = recommender.bought_together(sales, codes)
    best = recommender.recommend(scores, recommender.similar_names(catalog["name"]), COUNT)

    names = catalog["name"].str.capitalize()
    write(folder / "products.csv", ["code", "name", "price", "orders"],
          list(zip(codes, names, catalog["price"].map("{:.2f}".format), catalog["orders"])))
    # Zero orders together means the product was picked because of its name.
    write(folder / "recommendations.csv", ["code", "recommended", "orders_together"],
          [(codes[i], codes[j], int(together[i, j]) if scores[i, j] > 0 else 0)
           for i, row in enumerate(best) for j in row])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make the app's data files from the Online Retail dataset.")
    parser.add_argument("dataset", help="online+retail.zip or 'Online Retail.xlsx' from UCI")
    build(recommender.read_sales(parser.parse_args().dataset), DATA)
