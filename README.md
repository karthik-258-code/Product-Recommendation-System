# Product Recommendation System

A small web shop catalog that shows what customers buy together. It learns from about 20,000 real orders of a British online gift shop.

![The page of a product with its recommendations](docs/screenshot.jpg)

## Run it

You need Python 3.10 or newer.

```
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000. The data files are included, so nothing else has to be downloaded.

## How it works

Two products are related when they often appear in the same order. The score is the number of orders with both, compared with how often each one sells, so best sellers are not recommended for everything. Pairs seen in fewer than 3 orders are ignored.

Some products sell too rarely for this. Their list is filled with products that have similar names (TF-IDF), and the page says so.

## How good it is

`evaluate.py` learns from orders before November 2011 and checks the recommendations on the 3,308 orders after that. For each product in an order, it looks at 4 recommendations:

| Method | Recommendations that were in the same order | Products with at least one right |
| --- | --- | --- |
| **Bought together** (used here) | **20.0%** | **50.2%** |
| Similar names only | 13.8% | 38.6% |
| Best sellers | 7.2% | 23.1% |

This shows how well it predicts what is bought together. It does not show whether seeing a recommendation makes somebody buy more, which needs a test with real visitors. Many customers of this shop are wholesalers with large orders, so other shops may give other results.

## Rebuild the data

Download the [Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail), then run:

```
pip install -r requirements-dev.txt
python build_data.py online+retail.zip
python evaluate.py online+retail.zip
```

`build_data.py` leaves out cancelled orders, stock corrections, postage and fees. The price of a product is its median price, in pounds.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

## Files

| Path | Contents |
| --- | --- |
| `app.py`, `templates/`, `static/` | The web app |
| `recommender.py` | Cleans the orders and finds the recommendations |
| `build_data.py` | Writes the two files in `data/` |
| `evaluate.py` | Measures the recommendations |

## Data

Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

The dataset has the license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `data/` are made from it.
