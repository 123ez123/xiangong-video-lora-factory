from fastapi.testclient import TestClient

from app.main import app


def test_frontend_is_not_served_with_stale_javascript():
    with TestClient(app) as client:
        page = client.get('/')
        script = client.get('/static/app.js?v=release')

    assert page.headers['cache-control'] == 'no-store, max-age=0'
    assert script.headers['cache-control'] == 'no-store, max-age=0'
    assert '/static/app.js?v=20260916-bilingual-captions' in page.text
    assert 'cropDelete' in script.text
