import pytest


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5173"])
def test_local_vite_origins_allow_upload_requests(client, origin):
    response = client.post("/api/v1/videos", headers={"Origin": origin})
    assert response.status_code == 422


def test_unlisted_origin_cannot_upload(client):
    response = client.post("/api/v1/videos", headers={"Origin": "https://untrusted.example"})
    assert response.status_code == 403
