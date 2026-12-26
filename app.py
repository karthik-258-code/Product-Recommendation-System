import csv
from pathlib import Path

from flask import Flask, abort, render_template, request

DATA = Path(__file__).parent / "data"
PAGE_SIZE = 24


def load_products(folder=DATA):
    """Reads the files made by build_data.py. Gives the products by code, best sellers first."""
    products = {}
    with open(folder / "products.csv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            products[row["code"]] = {
                "code": row["code"],
                "name": row["name"],
                "price": float(row["price"]),
                "orders": int(row["orders"]),
                "recommendations": [],
            }
    with open(folder / "recommendations.csv", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            products[row["code"]]["recommendations"].append(
                {"product": products[row["recommended"]], "orders_together": int(row["orders_together"])}
            )
    return products


def search(products, query):
    """Products whose name has every word of the query, or whose code is the query."""
    words = query.lower().split()
    return [
        p for p in products.values()
        if p["code"].lower() == query.lower() or all(word in p["name"].lower() for word in words)
    ]


app = Flask(__name__)
PRODUCTS = load_products()


@app.get("/")
def index():
    query = request.args.get("q", "").strip()[:100]
    page = max(request.args.get("page", 1, type=int), 1)
    found = search(PRODUCTS, query)
    start = (page - 1) * PAGE_SIZE
    return render_template(
        "index.html", query=query, page=page, total=len(found),
        products=found[start:start + PAGE_SIZE], has_next=start + PAGE_SIZE < len(found),
    )


@app.get("/product/<code>")
def product(code):
    if code not in PRODUCTS:
        abort(404)
    return render_template("product.html", product=PRODUCTS[code])


@app.errorhandler(404)
def not_found(error):
    return render_template("not_found.html"), 404


if __name__ == "__main__":
    app.run(port=5000)
