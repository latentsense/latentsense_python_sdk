import pytest
import requests
import responses

from latentsense_sdk import LatentSenseClient, RunsPageAndTotal

BASE_URL = "https://api.example.test"
PROJECT_ID = "proj-123"
API_KEY = "key-abc"


@pytest.fixture
def client(monkeypatch):
    for name in ("LST_API_BASE_URL", "LST_PROJECT_ID", "LST_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return LatentSenseClient(project_id=PROJECT_ID, api_key=API_KEY, base_url=BASE_URL)


def test_missing_api_key_is_rejected(monkeypatch):
    monkeypatch.delenv("LST_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key is missing"):
        LatentSenseClient(project_id=PROJECT_ID, base_url=BASE_URL)


def test_default_base_url_is_production(monkeypatch):
    monkeypatch.delenv("LST_API_BASE_URL", raising=False)
    client = LatentSenseClient(project_id=PROJECT_ID, api_key=API_KEY)
    assert client.session.base_url == "https://controller.latentsense.com"


@responses.activate
def test_get_runs_in_project_builds_request(client):
    responses.get(
        f"{BASE_URL}/api/runs/project/{PROJECT_ID}",
        json={"runs": [], "total": 0},
    )

    result = client.api.get_runs_in_project(filter_cog_name="knowledge_graph", page=2)

    assert isinstance(result, RunsPageAndTotal)
    assert result.total == 0
    request = responses.calls[0].request
    assert request.headers["x-api-key"] == API_KEY
    params = request.params
    assert params["filter_cog_name"] == "knowledge_graph"
    assert params["page"] == "2"
    assert params["rowsPerPage"] == "50"
    assert "filter_user_id" not in params


@responses.activate
def test_http_error_is_raised_as_requests_error(client):
    responses.get(f"{BASE_URL}/runs/run-1", status=404, json={"message": "nope"})

    # Characterization: errors surface as requests.HTTPError, not an SDK type.
    with pytest.raises(requests.HTTPError):
        client.api.get_run_status("run-1")
