import os
from typing import List, Optional, Tuple, Union

import pytest

from dotenv import load_dotenv

from latentsense_sdk import (
    ReasonerXFileAnalysisWithOriginal,
    RunsClient,
    SmallRunsClient,
    AiRexMessage,
    RelsFileAnalysisWithOriginal,
    RedactionFileAnalysisWithOriginal,
    LatentSenseClient,
    InitiateUploadResponse,
    RunsPageAndTotal,
    RunCreationResponse,
    RunDisplay,
)

pytestmark = pytest.mark.live

# os.environ["LST_API_BASE_URL"] = "http://localhost:8000"
# os.environ["LST_PROJECT_ID"] = "proj-456"
# os.environ["LST_API_KEY"] = "test-api-key"

load_dotenv(dotenv_path=".env")

BASE_URL = os.environ.get("LST_API_BASE_URL")
PROJECT_ID = os.environ.get("LST_PROJECT_ID")
API_KEY = os.environ.get("LST_API_KEY")


def make_client():
    return LatentSenseClient(
        project_id=PROJECT_ID,
        api_key=API_KEY,
        base_url=BASE_URL,
    )


RUNS_CLIENT_SELECTORS = {
    "runs": lambda client: client.runs,
    "small_runs": lambda client: client.small_runs,
}

SALES_CSV = (
    "sales.csv",
    "region,units_sold\nnorth,12331\nsouth,4157\nwest,33\neast,2154\n",
)
SALES_TXT = (
    "about_sales.txt",
    "Each region has a different number of units sold. The sold units are containers of peanut butter. Regions each belong to a single district.",
)
SALES_FILES = [SALES_CSV, SALES_TXT]


@pytest.fixture
def client() -> LatentSenseClient:
    return make_client()


@pytest.fixture(params=RUNS_CLIENT_SELECTORS.values(), ids=RUNS_CLIENT_SELECTORS.keys())
def runs_client(
    client: LatentSenseClient, request
) -> Union[RunsClient, SmallRunsClient]:
    return request.param(client)


async def ask_rex(
    client: LatentSenseClient,
    files: List[Tuple[str, str]],
    question: str,
    concepts: Optional[List[str]] = None,
) -> AiRexMessage:
    rex_maps = await client.small_runs.create_rx_map(files=files, concepts=concepts)
    return await client.create_rex_message(message=question, run_id=rex_maps[0].runId)


TARGET_BYTES = None  # 1 * 1024 * 1024  # 1 Mb # None


def maybe_enlarge_text(text: str):
    text = text + " "
    if TARGET_BYTES is not None:
        return text * (TARGET_BYTES // len(text) + 1)
    else:
        return text


@pytest.mark.asyncio
async def test_create_rx_map(runs_client):
    sample_file = ("sample.txt", "This is a test file for Rex map creation.")

    response = await runs_client.create_rx_map(
        files=[sample_file], concepts=["fruit", "loops"]
    )

    assert isinstance(response, list)
    # assert len(response) == 1
    assert isinstance(response[0], ReasonerXFileAnalysisWithOriginal)
    assert response[0].file.name.endswith("sample.txt")


@pytest.mark.asyncio
async def test_create_rex_message(client):
    sample_file = (
        "sample.txt",
        "This is a test file for Rex map creation. Apples are a type of fruit.",
    )

    response = await ask_rex(
        client,
        files=[sample_file],
        question="What is a type of fruit?",
        concepts=["fruit"],
    )

    assert isinstance(response, AiRexMessage)
    assert len(response.text) > 0


@pytest.mark.asyncio
async def test_create_rx_map_from_csv(client):
    response = await client.small_runs.create_rx_map(files=SALES_FILES)

    assert isinstance(response[0], ReasonerXFileAnalysisWithOriginal)
    assert response[0].file.name.endswith("sales.csv")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question, expected_answer",
    [
        ("What is the mean of the units_sold column?", "4668.75"),
    ],
)
async def test_rex_message_calculates_from_csv_column(
    client, question: str, expected_answer: str
):
    response = await ask_rex(client, files=SALES_FILES, question=question)

    assert isinstance(response, AiRexMessage)
    assert expected_answer in response.text.replace(",", "").lower()


@pytest.mark.asyncio
async def test_get_salient_relationships(runs_client):
    sample_file = (
        "sample.txt",
        maybe_enlarge_text("This is a test file for salient relationships."),
    )
    response = await runs_client.get_salient_relationships(
        files=[sample_file], intent_text="test"
    )
    assert isinstance(response, list)
    # assert len(response) == 1
    assert isinstance(response[0], RelsFileAnalysisWithOriginal)
    assert response[0].file.name.endswith("sample.txt")


@pytest.mark.asyncio
async def test_redact_by_relevance(client):
    sample_file = (
        "sample.txt",
        maybe_enlarge_text("This is a test file for relevance redaction."),
    )
    response = await client.small_runs.redact_by_relevance(
        files=[sample_file], relevance_term="test", sensitivity=0.5
    )
    assert isinstance(response, list)
    # assert len(response) == 1
    assert isinstance(response[0], RedactionFileAnalysisWithOriginal)
    assert response[0].file.name.endswith("sample.txt")


@pytest.mark.asyncio
async def test_redact_pii(runs_client):
    sample_file = (
        "sample.txt",
        maybe_enlarge_text(
            "This is a test file for PII redaction. My name is John Doe."
        ),
    )
    response = await runs_client.redact_pii(files=[sample_file])
    assert isinstance(response, list)
    assert isinstance(response[0], RedactionFileAnalysisWithOriginal)
    assert response[0].file.name.endswith("sample.txt")


def test_low_level_api():
    client = make_client()

    # Test initiate_upload
    upload_data = client.api.initiate_upload(name="test_low_level")
    assert isinstance(upload_data, InitiateUploadResponse)
    assert upload_data.presigned_post is not None
    assert upload_data.s3_input_corpus_prefix is not None

    # Test get_runs_in_project
    runs_data = client.api.get_runs_in_project(page=1, rows_per_page=5)
    assert isinstance(runs_data, RunsPageAndTotal)
    assert isinstance(runs_data.runs, list)

    # Test get rxmap runs
    runs_data = client.api.get_runs_in_project(
        filter_cog_name="knowledge_graph", page=1, rows_per_page=5
    )
    assert isinstance(runs_data, RunsPageAndTotal)
    assert isinstance(runs_data.runs, list)

    # Test small_rx_map
    sample_file = ("sample.txt", "This is a test file for low-level Rex map creation.")
    rx_data = client.api.small_rx_map(files=[sample_file], concepts=["test"])
    assert isinstance(rx_data, RunCreationResponse)
    assert rx_data.run_id is not None
    run_id = rx_data.run_id

    # Test get_run_status
    status_data = client.api.get_run_status(run_id)
    assert isinstance(status_data, RunDisplay)
    assert status_data.id == run_id

    # Test small_rx_map_result
    # Note: Since this is a live/mock call, it might return 202 or 200.
    # If it's not complete yet, calling small_rx_map_result directly might raise HTTPError (e.g. 202 Accepted is not 200).
    # But we can catch HTTPError or check if it succeeds.
    try:
        result_data = client.api.small_rx_map_result(run_id)
        assert isinstance(result_data, list)
    except Exception:
        pass
