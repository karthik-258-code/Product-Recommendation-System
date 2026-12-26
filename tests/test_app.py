import pytest

from app import PRODUCTS, app, search


@pytest.fixture
def client():
    return app.test_client()


def test_every_product_page_works(client):
    for code in PRODUCTS:
        assert client.get(f"/product/{code}").status_code == 200


def test_product_page_shows_recommendations(client):
    product = next(iter(PRODUCTS.values()))
    page = client.get(f"/product/{product['code']}").text
    assert "Often bought together" in page
    for item in product["recommendations"]:
        assert f"/product/{item['product']['code']}" in page


def test_unknown_pages_give_404(client):
    for path in ("/product/999999", "/product/abc", "/product/-1", "/nothing"):
        response = client.get(path)
        assert response.status_code == 404
        assert "Page not found" in response.text


def test_search(client):
    found = search(PRODUCTS, "retrospot BAG")
    assert found and all("retrospot" in p["name"].lower() and "bag" in p["name"].lower() for p in found)
    code = next(iter(PRODUCTS))
    assert code in [p["code"] for p in search(PRODUCTS, code)]
    assert len(search(PRODUCTS, "")) == len(PRODUCTS)
    assert "0 results" in client.get("/?q=zzzz").text


def test_search_text_is_escaped(client):
    page = client.get("/", query_string={"q": '"><script>alert(1)</script>'}).text
    assert "<script>" not in page


def test_odd_page_numbers(client):
    for page in ("0", "-5", "abc", "99999", "9" * 30):
        assert client.get(f"/?page={page}").status_code == 200
    first, second = client.get("/").text, client.get("/?page=2").text
    assert "Previous" not in first and "Next" in first
    assert "Previous" in second
