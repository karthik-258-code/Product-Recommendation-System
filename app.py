from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

import pandas as pd

app = Flask(__name__)

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, 'data')
CACHE_FILE = os.path.join(DATA_DIR, 'online_retail_cached.csv')

FALLBACK_PRODUCTS = [
    {
        "id": 1,
        "name": "Paper Craft Set",
        "category": "Retail",
        "price": 3.99,
        "description": "A retail-style sample item used only when the live public dataset is unavailable.",
        "tags": "paper craft retail sample"
    },
    {
        "id": 2,
        "name": "Gift Card Holder",
        "category": "Retail",
        "price": 4.49,
        "description": "Fallback item for the recommendation demo when the verified dataset is unreachable.",
        "tags": "gift card holder retail sample"
    },
]


def load_dataset_frame():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CACHE_FILE):
        return pd.read_csv(CACHE_FILE)

    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=352)
        frame = dataset.data.features.copy()
        if 'Description' not in frame.columns or 'UnitPrice' not in frame.columns:
            raise ValueError('Expected UCI Online Retail columns were not found.')

        frame = frame[['Description', 'UnitPrice', 'Quantity']].copy()
        frame.to_csv(CACHE_FILE, index=False)
        return frame
    except Exception:
        return None


def load_products(limit=40):
    try:
        frame = load_dataset_frame()
        if frame is None:
            raise ValueError('Dataset load failed.')

        if 'Description' not in frame.columns or 'UnitPrice' not in frame.columns:
            raise ValueError('Expected UCI Online Retail columns were not found.')

        frame = frame[['Description', 'UnitPrice', 'Quantity']].dropna(subset=['Description']).copy()
        frame['Description'] = frame['Description'].astype(str).str.strip().replace(r'\s+', ' ', regex=True)
        frame['UnitPrice'] = pd.to_numeric(frame['UnitPrice'], errors='coerce')
        frame['Quantity'] = pd.to_numeric(frame['Quantity'], errors='coerce').fillna(0)
        frame = frame[frame['Description'].str.len() > 2].copy()

        grouped = (
            frame.groupby('Description', sort=False)
            .agg(price=('UnitPrice', 'mean'), units_sold=('Quantity', 'sum'))
            .reset_index()
        )
        grouped = grouped.sort_values(['units_sold', 'price'], ascending=[False, False]).head(limit)

        products = []
        for index, row in grouped.iterrows():
            description = row['Description']
            products.append({
                'id': index + 1,
                'name': description,
                'category': 'Retail (UCI Online Retail)',
                'price': round(float(row['price']) if pd.notna(row['price']) else 0.0, 2),
                'description': 'Verified product description from the official UCI Machine Learning Repository Online Retail dataset.',
                'tags': f"{description.lower()} uci verified retail"
            })

        if products:
            return products
    except Exception:
        pass

    return FALLBACK_PRODUCTS


PRODUCTS = load_products()


def build_similarity_matrix():
    vectorizer = TfidfVectorizer(stop_words='english')
    texts = [
        f"{item['name']} {item['category']} {item['description']} {item['tags']}"
        for item in PRODUCTS
    ]
    matrix = vectorizer.fit_transform(texts)
    similarity = cosine_similarity(matrix)
    return similarity


SIMILARITY_MATRIX = build_similarity_matrix()


def get_recommendations(product_id, top_n=4):
    product_index = next(i for i, item in enumerate(PRODUCTS) if item['id'] == product_id)
    scores = list(enumerate(SIMILARITY_MATRIX[product_index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []
    for index, score in scores:
        if index != product_index and score > 0.0:
            product = dict(PRODUCTS[index])
            product['similarity_score'] = round(float(score * 100), 1)
            recommendations.append(product)
            if len(recommendations) == top_n:
                break

    return recommendations


@app.route('/')
def index():
    return render_template('index.html', products=PRODUCTS, recommendations=[], selected=None)


@app.route('/recommend', methods=['POST'])
def recommend():
    product_id = int(request.form.get('product_id', 1))
    recommendations = get_recommendations(product_id)
    return render_template(
        'index.html',
        products=PRODUCTS,
        recommendations=recommendations,
        selected=product_id,
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
