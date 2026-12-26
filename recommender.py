"""Finds which products to recommend, from past orders and from product names."""

import zipfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

# Products bought together in fewer orders than this may be a coincidence.
MIN_ORDERS_TOGETHER = 3
# Pulls down the score of rarely sold products, whose numbers are less certain. Chosen on orders
# from October 2011. Higher values score slightly better there, but only by recommending the
# same best sellers for more and more products.
CAUTION = 30


def read_sales(path):
    """Reads the Online Retail data (.xlsx, or the .zip it is downloaded as) and keeps real sales."""
    columns = {"InvoiceNo": str, "StockCode": str, "Description": str}
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as archive, archive.open("Online Retail.xlsx") as file:
            rows = pd.read_excel(file, dtype=columns)
    else:
        rows = pd.read_excel(path, dtype=columns)
    return clean_sales(rows)


def clean_sales(rows):
    sales = pd.DataFrame({
        "order": rows["InvoiceNo"].str.strip(),
        "code": rows["StockCode"].str.strip().str.upper(),
        "name": rows["Description"].fillna("").str.split().str.join(" "),
        "quantity": rows["Quantity"],
        "price": rows["UnitPrice"],
        "date": rows["InvoiceDate"],
    })
    # Product codes are five digits and sometimes letters. Others are postage, fees and vouchers.
    # Cancelled orders start with C, and stock corrections have no price or a negative quantity.
    is_product = sales["code"].str.fullmatch(r"\d{5}[A-Z]{0,2}")
    is_sale = ~sales["order"].str.startswith("C") & (sales["quantity"] > 0) & (sales["price"] > 0)
    return sales[is_product & is_sale & (sales["name"] != "")].reset_index(drop=True)


def make_catalog(sales):
    """One row per product, best sellers first, with its most common name and typical price."""
    products = sales.groupby("code")
    catalog = pd.DataFrame({
        "name": products["name"].agg(lambda names: names.value_counts().index[0]),
        "price": products["price"].median().round(2),
        "orders": products["order"].nunique(),
    })
    return catalog.reset_index().sort_values(["orders", "code"], ascending=[False, True], ignore_index=True)


def bought_together(sales, codes):
    """How strongly each pair of products is bought in the same orders, from 0 to 1.

    This is the cosine similarity between products, with each product seen as the list of orders
    it is in. Also gives the number of orders each pair shares.
    """
    column = {code: i for i, code in enumerate(codes)}
    pairs = sales.loc[sales["code"].isin(column), ["order", "code"]].drop_duplicates()
    order_numbers, orders = pd.factorize(pairs["order"])
    table = csr_matrix(
        (np.ones(len(pairs), dtype=np.float32), (order_numbers, pairs["code"].map(column))),
        shape=(len(orders), len(codes)),
    )
    together = (table.T @ table).toarray()
    sold = together.diagonal().copy()
    scores = together / (np.sqrt(np.outer(sold, sold)) + CAUTION)
    scores[together < MIN_ORDERS_TOGETHER] = 0
    np.fill_diagonal(scores, 0)
    return scores, together


def similar_names(names):
    """How alike product names are, from 0 to 1."""
    words = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", stop_words="english").fit_transform(names)
    scores = (words @ words.T).toarray()
    np.fill_diagonal(scores, 0)
    return scores


def recommend(together_scores, name_scores, count):
    """Best products for each product: bought together first, then similar names to fill the list."""
    combined = np.where(together_scores > 0, 2 + together_scores, name_scores)
    best = np.argsort(-combined, axis=1, kind="stable")[:, :count]
    return [[int(j) for j in row if combined[i, j] > 0] for i, row in enumerate(best)]
