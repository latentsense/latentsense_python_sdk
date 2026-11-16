import os
import asyncio
import warnings

import requests
from typing import List, Optional, Any, Union, Tuple, IO, Dict, Type, TypeVar
from pydantic import BaseModel

from latentsense_sdk.schemas import (
    InitiateUploadResponse,
    RunDisplay,
    RunsPageAndTotal,
    RunCreationResponse,
)
from latentsense_sdk.workers.redaction import RedactionFileAnalysisWithOriginal
from latentsense_sdk.workers.relationships import (
    ReasonerXFileAnalysisWithOriginal,
    RelsFileAnalysisWithOriginal,
    AiRexMessage,
    RexMessage,
)
from latentsense_sdk.results import extract_tar_zst_results

FileInput = Union[
    str,  # content
    Tuple[str, str],  # (filename, content)
]
Corpora = Union[
    Dict[str, List[FileInput]],  # named corpora
    List[FileInput],  # single corpus
]
ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


def _raise_for_status(response: requests.Response, context: str) -> None:
    if response.ok:
        return
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = ""
    if isinstance(body, dict):
        detail = body.get("detail") or body.get("message") or ""
    elif isinstance(body, str):
        detail = body
    if not detail:
        detail = response.text.strip()[:500]

    message = f"{context} failed with HTTP {response.status_code}"
    if detail:
        message += f": {detail}"
    if response.status_code in (401, 403):
        message += " Check that your project ID and API key are correct."
    raise requests.HTTPError(message, response=response)


class LatentSenseClient:
    """
    A Python client for the LatentSense Interactive API.

    This client handles authentication, project ID, and the complexities
    of file uploads, supporting both file paths and in-memory string content.
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.session = SessionCore(
            project_id=project_id, api_key=api_key, base_url=base_url
        )
        self.runs: RunsClient = RunsClient(session=self.session)
        self.small_runs: SmallRunsClient = SmallRunsClient(session=self.session)
        self.api: ApiClient = ApiClient(session=self.session)

    async def create_rex_message(
        self, message: str, run_id: str, graph_info: Optional[Dict[str, Any]] = None
    ) -> AiRexMessage:
        """
        Sends a message to a specific ReasonerX (Rex) graph session to get a response.

        message: The message/question to send to the graph.
        run_id: The ID of the Rex graph run to interact with. This is found
                as `runId` for each file in the response from `create_rex_map`.
        """
        endpoint = (
            f"{self.session.base_url}/api/chat/{self.session.project_id}/rex-message"
        )
        params = {
            "message": message,
            "run_id": run_id,
        }

        response = self.session.requests_session.post(
            endpoint, params=params, json=graph_info
        )
        _raise_for_status(response, "Sending Rex message")
        return AiRexMessage.model_validate(response.json())


class BaseRunsClient:
    def __init__(self, session: "SessionCore"):
        self.session = session


class RunsClient(BaseRunsClient):
    def __init__(self, session: "SessionCore"):
        super().__init__(session=session)

    async def create_rx_map(
        self,
        files: Corpora,
        concepts: Optional[List[str]] = None,
    ) -> List[ReasonerXFileAnalysisWithOriginal]:
        """
        Creates a RxMap knowledge map to analyze the files using the multi-stage process.
        This is useful for breaking down large texts into facts for later analysis, querying semantic spaces in the corpus, or question answering, backed with evidence.
        LLM analysis of the rxMap can be created with `create_rex_message`.

        Each file can be provided as:
        - A string representing the file path (e.g., "my_docs/report.txt").
        - A tuple of (filename, content) (e.g., ("report.txt", "This is my content...")).

        files: A list of primary files to be analyzed.
        concepts: Optional list of concepts expected to exist in the corpus or a related rxMap. Particularly useful if you are extending existing rxMap(s), so the new graph can join onto them.
        """
        payload = {}
        if concepts:
            payload["concepts"] = concepts

        return await self._run_multistage(
            endpoint_path="/runs/rx-map",
            files=files,
            payload=payload,
            response_model=ReasonerXFileAnalysisWithOriginal,
        )

    async def get_salient_relationships(
        self, files: Corpora, intent_text: str = None
    ) -> List[RelsFileAnalysisWithOriginal]:
        """
        Lists relationship propositions in the documents that are deemed salient
        and relevant to the intent text.

        Relationships are (subject, predicate, object) triplets. Each has a salience
        score (how much it stands out) and a relevance score (how relevant it is
        to the intent text). This is a paid endpoint.

        files: A list of files to be analyzed. Each file can be a path (str)
               or a (filename, content) tuple.
        intent_text (optional): Text to check for relevance against (e.g., a term, concept, or phrase).
        """
        payload = {"concepts": []}
        if intent_text:
            payload["concepts"].append(intent_text)

        return await self._run_multistage(
            endpoint_path="/runs/relationships-discovery",
            files=files,
            payload=payload,
            response_model=RelsFileAnalysisWithOriginal,
        )

    async def redact_by_relevance(
        self, files: Corpora, relevance_term: str, sensitivity: float = 0.5
    ) -> List[RedactionFileAnalysisWithOriginal]:
        """
        Removes information from documents that is relevant to a given term.

        You can tune how much text is redacted with the `sensitivity` parameter. A value
        closer to 0 will redact more, and a value closer to 1 will redact less.
        This is a paid endpoint.

        files: A list of files to be redacted. Each file can be a path (str)
               or a (filename, content) tuple.
        relevance_term: The concept, term, or phrase to redact.
        sensitivity: A number between 0 and 1 where a lower number results in more redaction.
        """
        payload = {
            "relevance_term": relevance_term,
            "sensitivity": sensitivity,
        }

        return await self._run_multistage(
            endpoint_path="/runs/redact-relevance",
            files=files,
            payload=payload,
            response_model=RedactionFileAnalysisWithOriginal,
        )

    async def redact_pii(
        self, files: Corpora
    ) -> List[RedactionFileAnalysisWithOriginal]:
        """
        Redacts PII (Personally Identifiable Information) from documents.

        Removes names, dates, addresses, contact info, etc., to make sensitive
        documents safer for sharing or analysis.
        This is a paid endpoint.

        files: A list of files to be redacted. Each file can be a path (str)
               or a (filename, content) tuple.
        """
        return await self._run_multistage(
            endpoint_path="/runs/redact-pii",
            files=files,
            payload={},
            response_model=RedactionFileAnalysisWithOriginal,
        )

    async def _run_multistage(
        self,
        endpoint_path: str,
        files: Corpora,
        payload: dict,
        response_model: Type[ResponseModelT],
    ) -> List[ResponseModelT]:
        upload_prefixes = self._upload_files(corpora=files)
        run_id = self._request_run(
            payload=payload,
            endpoint_path=endpoint_path,
            upload_prefixes=upload_prefixes,
        )
        output_file_urls = await self._get_run_result(run_id=run_id)
        results = self._download_results(
            output_file_urls=output_file_urls,
            run_id=run_id,
            response_model=response_model,
        )

        return results

    def _request_run(
        self, payload: dict, endpoint_path: str, upload_prefixes: List[str]
    ):
        run_payload = {
            "input_prefixes": upload_prefixes,
            "parameters": payload,
        }
        run_resp = self.session.requests_session.post(
            f"{self.session.base_url}{endpoint_path}", json=run_payload
        )
        _raise_for_status(run_resp, f"Requesting run from {endpoint_path}")
        run_id = run_resp.json()["run_id"]
        return run_id

    def _upload_files(self, corpora: Corpora) -> List[str]:
        # returns upload prefixes
        if not isinstance(corpora, dict):
            corpora = {"corpus": corpora}

        upload_prefixes = []
        for corpus_name, files in corpora.items():
            upload_data = self._initiate_upload(corpus_name=corpus_name)
            upload_prefixes.append(upload_data.s3_input_corpus_prefix)

            for file_input in files:
                if isinstance(file_input, str):
                    filename = os.path.basename(file_input)
                    with open(file_input, "rb") as f:
                        file_content = f.read()
                else:
                    filename, file_content = file_input

                upload_res = self._post_file_to_s3(upload_data, filename, file_content)
                if upload_res.status_code == 403:
                    # Presigned posts expire after 60 minutes; regenerate
                    # for the same corpus and retry once.
                    upload_data = self._initiate_upload(
                        corpus_name=corpus_name, corpus_id=upload_data.corpus_id
                    )
                    upload_res = self._post_file_to_s3(
                        upload_data, filename, file_content
                    )
                _raise_for_status(upload_res, f"Uploading file {filename!r}")
        return upload_prefixes

    def _post_file_to_s3(
        self, upload_data: InitiateUploadResponse, filename: str, file_content: bytes
    ) -> requests.Response:
        field_json = upload_data.presigned_post.fields.model_dump()
        field_json["key"] = field_json["key"].replace("${filename}", filename)
        return requests.post(
            upload_data.presigned_post.url,
            data=field_json,
            files={"file": (filename, file_content)},
        )

    def _initiate_upload(
        self, corpus_name: Optional[str] = None, corpus_id: Optional[str] = None
    ) -> InitiateUploadResponse:
        if not corpus_name:
            corpus_name = "corpus"
        upload_resp = self.session.requests_session.post(
            f"{self.session.base_url}/projects/{self.session.project_id}/uploads",
            params={"name": corpus_name, "corpus_id": corpus_id},
        )
        _raise_for_status(upload_resp, "Initiating upload")
        return InitiateUploadResponse.model_validate(upload_resp.json())

    async def _get_run_result(self, run_id: str) -> Dict[str, str]:
        while True:
            await asyncio.sleep(5)
            status_resp = self.session.requests_session.get(
                f"{self.session.base_url}/runs/{run_id}"
            )
            _raise_for_status(status_resp, f"Checking status of run {run_id}")
            status_data = status_resp.json()
            if status_data["status"] == "complete":
                break
            elif status_data["status"] == "failed":
                raise Exception(f"Run {run_id} failed")
        return status_data.get("output_file_urls", {})

    def _download_results(
        self,
        output_file_urls: Dict[str, str],
        run_id: str,
        response_model: Type[ResponseModelT],
    ) -> List[ResponseModelT]:
        results: List[ResponseModelT] = []
        for key, url in output_file_urls.items():
            file_resp = requests.get(url)
            _raise_for_status(file_resp, f"Downloading results for run {run_id}")
            results.extend(
                extract_tar_zst_results(file_resp.content, run_id, response_model)
            )
        return results


class SmallRunsClient(BaseRunsClient):
    def __init__(self, session: "SessionCore"):
        super().__init__(session=session)

    async def create_rx_map(
        self,
        files: Corpora,
        concepts: Optional[List[str]] = None,
    ) -> List[ReasonerXFileAnalysisWithOriginal]:
        """
        Creates a RxMap knowledge map to analyze the files using the small job endpoint.
        This is useful for breaking down large texts into facts for later analysis, querying semantic spaces in the corpus, or question answering, backed with evidence.
        LLM analysis of the rxMap can be created with `create_rex_message`.

        Each file can be provided as:
        - A string representing the file path (e.g., "my_docs/report.txt").
        - A tuple of (filename, content) (e.g., ("report.txt", "This is my content...")).

        files: A list of primary files to be analyzed.
        concepts: Optional list of concepts expected to exist in the corpus or a related rxMap. Particularly useful if you are extending existing rxMap(s), so the new graph can join onto them.
        """
        endpoint = (
            f"{self.session.base_url}/runs/small/{self.session.project_id}/rx-map"
        )
        opened_files = []

        try:
            file_parts = {"files": files}
            multipart_payload, opened_files = self._prepare_payload(**file_parts)

            data_payload = {}
            if concepts:
                data_payload["concepts"] = concepts

            json_response = self.session.requests_session.post(
                endpoint,
                files=multipart_payload,
                data=data_payload,
            )
            _raise_for_status(json_response, "Creating rx-map")
            run_id = json_response.json()["run_id"]

            return await self._wait_for_small_run_result(
                run_id=run_id,
                endpoint_suffix="rx-map",
                response_model=ReasonerXFileAnalysisWithOriginal,
            )
        finally:
            for f in opened_files:
                f.close()

    async def get_salient_relationships(
        self, files: Corpora, intent_text: str = None
    ) -> List[RelsFileAnalysisWithOriginal]:
        """
        Lists relationship propositions in the documents that are deemed salient
        and relevant to the intent text.

        Relationships are (subject, predicate, object) triplets. Each has a salience
        score (how much it stands out) and a relevance score (how relevant it is
        to the intent text). This is a paid endpoint.

        files: A list of files to be analyzed. Each file can be a path (str)
               or a (filename, content) tuple.
        intent_text (optional): Text to check for relevance against (e.g., a term, concept, or phrase).
        """
        endpoint = f"{self.session.base_url}/runs/small/{self.session.project_id}/relationships-discovery"
        opened_files = []
        try:
            file_parts = {"files": files}
            multipart_payload, opened_files = self._prepare_payload(**file_parts)

            data = {"concepts": []}
            if intent_text:
                data["concepts"].append(intent_text)

            response = self.session.requests_session.post(
                endpoint,
                files=multipart_payload,
                data=data,
            )
            _raise_for_status(response, "Getting salient relationships")
            run_id = response.json()["run_id"]

            return await self._wait_for_small_run_result(
                run_id=run_id,
                endpoint_suffix="relationships-discovery",
                response_model=RelsFileAnalysisWithOriginal,
            )
        finally:
            for f in opened_files:
                f.close()

    async def redact_by_relevance(
        self, files: Corpora, relevance_term: str, sensitivity: float
    ) -> List[RedactionFileAnalysisWithOriginal]:
        """
        Removes information from documents that is relevant to a given term.

        You can tune how much text is redacted with the `sensitivity` parameter. A value
        closer to 0 will redact more, and a value closer to 1 will redact less.
        This is a paid endpoint.

        files: A list of files to be redacted. Each file can be a path (str)
               or a (filename, content) tuple.
        relevance_term: The concept, term, or phrase to redact.
        sensitivity: A number between 0 and 1 where a lower number results in more redaction.
        """
        endpoint = f"{self.session.base_url}/runs/small/{self.session.project_id}/redact-relevance"
        opened_files = []
        try:
            file_parts = {"files": files}
            multipart_payload, opened_files = self._prepare_payload(**file_parts)

            data_payload = {
                "relevance_term": relevance_term,
                "sensitivity": sensitivity,
            }

            response = self.session.requests_session.post(
                endpoint,
                data=data_payload,
                files=multipart_payload,
            )
            _raise_for_status(response, "Redacting by relevance")
            run_id = response.json()["run_id"]

            return await self._wait_for_small_run_result(
                run_id=run_id,
                endpoint_suffix="redact-relevance",
                response_model=RedactionFileAnalysisWithOriginal,
            )
        finally:
            for f in opened_files:
                f.close()

    async def redact_pii(
        self, files: Corpora
    ) -> List[RedactionFileAnalysisWithOriginal]:
        """
        Redacts PII (Personally Identifiable Information) from documents.

        Removes names, dates, addresses, contact info, etc., to make sensitive
        documents safer for sharing or analysis.
        This is a paid endpoint.

        files: A list of files to be redacted. Each file can be a path (str)
               or a (filename, content) tuple.
        """
        endpoint = (
            f"{self.session.base_url}/runs/small/{self.session.project_id}/redact-pii"
        )
        opened_files = []
        try:
            multipart_payload, opened_files = self._prepare_payload(files=files)

            response = self.session.requests_session.post(
                url=endpoint,
                files=multipart_payload,
            )
            _raise_for_status(response, "Redacting PII")
            run_id = response.json()["run_id"]

            return await self._wait_for_small_run_result(
                run_id=run_id,
                endpoint_suffix="redact-pii",
                response_model=RedactionFileAnalysisWithOriginal,
            )
        finally:
            for f in opened_files:
                f.close()

    async def _wait_for_small_run_result(
        self, run_id: str, endpoint_suffix: str, response_model: Type[ResponseModelT]
    ) -> List[ResponseModelT]:
        url = f"{self.session.base_url}/runs/small/{run_id}/result/{endpoint_suffix}"
        await asyncio.sleep(5)
        while True:
            res = self.session.requests_session.get(url)
            if res.status_code == 202:
                await asyncio.sleep(5)
                continue
            _raise_for_status(res, f"Fetching result for run {run_id}")
            return [response_model.model_validate(obj) for obj in res.json()]

    def _prepare_payload(self, **file_parts) -> Tuple[List[Tuple[str, str]], List[IO]]:
        """Prepares the multipart/form-data payload and tracks opened files."""
        multipart_payload = []
        opened_files = []

        def add_to_payload(part_name: str, file_input: FileInput):
            if isinstance(file_input, str):  # Input is a file path
                # Open the file and add its object to the tracking list
                f = open(file_input, "rb")
                opened_files.append(f)
                multipart_payload.append(
                    (part_name, (os.path.basename(file_input), f, "text/plain"))
                )
            elif (
                isinstance(file_input, tuple) and len(file_input) == 2
            ):  # Input is (filename, content)
                filename, content = file_input
                # Content can be passed directly
                multipart_payload.append((part_name, (filename, content, "text/plain")))
            else:
                raise TypeError(
                    f"Invalid file input type for '{part_name}': {file_input}. Must be a path (str) or a (filename, content) tuple."
                )

        for part_name, file_inputs in file_parts.items():
            if not file_inputs:
                continue

            if isinstance(file_inputs, list):
                for file_input in file_inputs:
                    add_to_payload(part_name, file_input)
            else:
                add_to_payload(part_name, file_inputs)

        return multipart_payload, opened_files


class ApiClient:
    """
    Low-level API wrappers that map directly to the underlying API routes.
    """

    def __init__(self, session: "SessionCore"):
        self.session = session

    def _prepare_files(
        self, files: List[FileInput]
    ) -> Tuple[List[Tuple[str, Any]], List[IO]]:
        multipart_payload = []
        opened_files = []
        for file_input in files:
            if isinstance(file_input, str):
                f = open(file_input, "rb")
                opened_files.append(f)
                multipart_payload.append(
                    ("files", (os.path.basename(file_input), f, "text/plain"))
                )
            elif isinstance(file_input, tuple) and len(file_input) == 2:
                filename, content = file_input
                multipart_payload.append(("files", (filename, content, "text/plain")))
            else:
                raise TypeError(
                    f"Invalid file input type: {file_input}. Must be a path (str) or a (filename, content) tuple."
                )
        return multipart_payload, opened_files

    def get_runs_in_project(
        self,
        filter_cog_name: Optional[str] = None,
        filter_user_id: Optional[str] = None,
        filter_api_key_id: Optional[str] = None,
        filter_deployment_id: Optional[str] = None,
        page: int = 1,
        rows_per_page: int = 50,
        sort_by: str = "time",
        descending: bool = True,
    ) -> RunsPageAndTotal:
        endpoint = f"{self.session.base_url}/api/runs/project/{self.session.project_id}"
        params = {
            "filter_cog_name": filter_cog_name,
            "filter_user_id": filter_user_id,
            "filter_api_key_id": filter_api_key_id,
            "filter_deployment_id": filter_deployment_id,
            "page": page,
            "rowsPerPage": rows_per_page,
            "sortBy": sort_by,
            "descending": descending,
        }
        params = {k: v for k, v in params.items() if v is not None}
        response = self.session.requests_session.get(endpoint, params=params)
        _raise_for_status(response, "Listing runs")
        return RunsPageAndTotal.model_validate(response.json())

    def get_run_results(self, run_id: str) -> List[
        Union[
            RedactionFileAnalysisWithOriginal,
            RelsFileAnalysisWithOriginal,
            ReasonerXFileAnalysisWithOriginal,
            dict,
        ]
    ]:
        endpoint = f"{self.session.base_url}/api/runs/{run_id}/results"
        response = self.session.requests_session.get(endpoint)
        _raise_for_status(response, f"Fetching results for run {run_id}")
        results = []
        for item in response.json():
            if "redacted" in item:
                results.append(RedactionFileAnalysisWithOriginal.model_validate(item))
            elif "relationships" in item:
                results.append(RelsFileAnalysisWithOriginal.model_validate(item))
            elif "graph" in item:
                results.append(ReasonerXFileAnalysisWithOriginal.model_validate(item))
            else:
                results.append(item)
        return results

    def initiate_upload(
        self, name: Optional[str] = None, corpus_id: Optional[str] = None
    ) -> InitiateUploadResponse:
        endpoint = f"{self.session.base_url}/projects/{self.session.project_id}/uploads"
        params = {}
        if name is not None:
            params["name"] = name
        if corpus_id is not None:
            params["corpus_id"] = corpus_id
        response = self.session.requests_session.post(endpoint, params=params)
        _raise_for_status(response, "Initiating upload")
        return InitiateUploadResponse.model_validate(response.json())

    def get_run_status(self, run_id: str) -> RunDisplay:
        endpoint = f"{self.session.base_url}/runs/{run_id}"
        response = self.session.requests_session.get(endpoint)
        _raise_for_status(response, f"Fetching status for run {run_id}")
        return RunDisplay.model_validate(response.json())

    def redact_relevance(
        self,
        input_prefixes: List[str],
        relevance_term: str,
        sensitivity: float = 0.5,
    ) -> RunCreationResponse:
        endpoint = f"{self.session.base_url}/runs/redact-relevance"
        payload = {
            "input_prefixes": input_prefixes,
            "parameters": {
                "relevance_term": relevance_term,
                "sensitivity": sensitivity,
            },
        }
        response = self.session.requests_session.post(endpoint, json=payload)
        _raise_for_status(response, "Creating redact-relevance run")
        return RunCreationResponse.model_validate(response.json())

    def redact_pii(self, input_prefixes: List[str]) -> RunCreationResponse:
        endpoint = f"{self.session.base_url}/runs/redact-pii"
        payload = {"input_prefixes": input_prefixes}
        response = self.session.requests_session.post(endpoint, json=payload)
        _raise_for_status(response, "Creating redact-pii run")
        return RunCreationResponse.model_validate(response.json())

    def relationships_discovery(
        self, input_prefixes: List[str], concepts: Optional[List[str]] = None
    ) -> RunCreationResponse:
        endpoint = f"{self.session.base_url}/runs/relationships-discovery"
        payload = {
            "input_prefixes": input_prefixes,
            "parameters": {"concepts": concepts} if concepts is not None else {},
        }
        response = self.session.requests_session.post(endpoint, json=payload)
        _raise_for_status(response, "Creating relationships-discovery run")
        return RunCreationResponse.model_validate(response.json())

    def rx_map(
        self, input_prefixes: List[str], concepts: Optional[List[str]] = None
    ) -> RunCreationResponse:
        endpoint = f"{self.session.base_url}/runs/rx-map"
        payload = {
            "input_prefixes": input_prefixes,
            "parameters": {"concepts": concepts} if concepts is not None else {},
        }
        response = self.session.requests_session.post(endpoint, json=payload)
        _raise_for_status(response, "Creating rx-map run")
        return RunCreationResponse.model_validate(response.json())

    def small_redact_relevance(
        self, files: List[FileInput], relevance_term: str, sensitivity: float = 0.5
    ) -> RunCreationResponse:
        endpoint = f"{self.session.base_url}/runs/small/{self.session.project_id}/redact-relevance"
        multipart_payload, opened_files = self._prepare_files(files)
        try:
            data = {
                "relevance_term": relevance_term,
                "sensitivity": sensitivity,
            }
            response = self.session.requests_session.post(
                endpoint, files=multipart_payload, data=data
            )
            _raise_for_status(response, "Creating small redact-relevance run")
            return RunCreationResponse.model_validate(response.json())
        finally:
            for f in opened_files:
                f.close()

    def small_redact_relevance_result(
        self, run_id: str
    ) -> List[RedactionFileAnalysisWithOriginal]:
        endpoint = (
            f"{self.session.base_url}/runs/small/{run_id}/result/redact-relevance"
        )
        response = self.session.requests_session.get(endpoint)
        _raise_for_status(
            response, f"Fetching small redact-relevance result for run {run_id}"
        )
        return [
            RedactionFileAnalysisWithOriginal.model_validate(item)
            for item in response.json()
        ]

    def small_redact_pii(self, files: List[FileInput]) -> RunCreationResponse:
        endpoint = (
            f"{self.session.base_url}/runs/small/{self.session.project_id}/redact-pii"
        )
        multipart_payload, opened_files = self._prepare_files(files)
        try:
            response = self.session.requests_session.post(
                endpoint, files=multipart_payload
            )
            _raise_for_status(response, "Creating small redact-pii run")
            return RunCreationResponse.model_validate(response.json())
        finally:
            for f in opened_files:
                f.close()

    def small_redact_pii_result(
        self, run_id: str
    ) -> List[RedactionFileAnalysisWithOriginal]:
        endpoint = f"{self.session.base_url}/runs/small/{run_id}/result/redact-pii"
        response = self.session.requests_session.get(endpoint)
        _raise_for_status(
            response, f"Fetching small redact-pii result for run {run_id}"
        )
        return [
            RedactionFileAnalysisWithOriginal.model_validate(item)
            for item in response.json()
        ]

    def small_relationships_discovery(
        self, files: List[FileInput], concepts: Optional[List[str]] = None
    ) -> RunCreationResponse:
        endpoint = f"{self.session.base_url}/runs/small/{self.session.project_id}/relationships-discovery"
        multipart_payload, opened_files = self._prepare_files(files)
        try:
            data = {}
            if concepts is not None:
                data["concepts"] = concepts
            response = self.session.requests_session.post(
                endpoint, files=multipart_payload, data=data
            )
            _raise_for_status(response, "Creating small relationships-discovery run")
            return RunCreationResponse.model_validate(response.json())
        finally:
            for f in opened_files:
                f.close()

    def small_relationships_discovery_result(
        self, run_id: str
    ) -> List[RelsFileAnalysisWithOriginal]:
        endpoint = f"{self.session.base_url}/runs/small/{run_id}/result/relationships-discovery"
        response = self.session.requests_session.get(endpoint)
        _raise_for_status(
            response, f"Fetching small relationships-discovery result for run {run_id}"
        )
        return [
            RelsFileAnalysisWithOriginal.model_validate(item)
            for item in response.json()
        ]

    def small_rx_map(
        self, files: List[FileInput], concepts: Optional[List[str]] = None
    ) -> RunCreationResponse:
        endpoint = (
            f"{self.session.base_url}/runs/small/{self.session.project_id}/rx-map"
        )
        multipart_payload, opened_files = self._prepare_files(files)
        try:
            data = {}
            if concepts is not None:
                data["concepts"] = concepts
            response = self.session.requests_session.post(
                endpoint, files=multipart_payload, data=data
            )
            _raise_for_status(response, "Creating small rx-map run")
            return RunCreationResponse.model_validate(response.json())
        finally:
            for f in opened_files:
                f.close()

    def small_rx_map_result(
        self, run_id: str
    ) -> List[ReasonerXFileAnalysisWithOriginal]:
        endpoint = f"{self.session.base_url}/runs/small/{run_id}/result/rx-map"
        response = self.session.requests_session.get(endpoint)
        _raise_for_status(response, f"Fetching small rx-map result for run {run_id}")
        return [
            ReasonerXFileAnalysisWithOriginal.model_validate(item)
            for item in response.json()
        ]

    def create_rex_message(
        self, message: str, run_id: str, graph_info: Optional[dict] = None
    ) -> AiRexMessage:
        endpoint = (
            f"{self.session.base_url}/api/chat/{self.session.project_id}/rex-message"
        )
        params = {
            "message": message,
            "run_id": run_id,
        }
        response = self.session.requests_session.post(
            endpoint, params=params, json=graph_info
        )
        _raise_for_status(response, "Sending Rex message")
        return AiRexMessage.model_validate(response.json())

    def get_rex_message(self, run_id: str) -> List[Union[RexMessage, AiRexMessage]]:
        endpoint = (
            f"{self.session.base_url}/api/chat/{self.session.project_id}/rex-message"
        )
        params = {"run_id": run_id}
        response = self.session.requests_session.get(endpoint, params=params)
        _raise_for_status(response, f"Fetching Rex messages for run {run_id}")
        results = []
        for item in response.json():
            if item.get("type") == "ai":
                results.append(AiRexMessage.model_validate(item))
            else:
                results.append(RexMessage.model_validate(item))
        return results


def _resolve_config(
    value: Optional[str], env_var: str, label: str, placeholder: str
) -> str:
    if value is not None:
        source = "the constructor argument"
        resolved = value
    else:
        source = f"the {env_var} environment variable"
        resolved = os.environ.get(env_var) or ""
    resolved = resolved.strip()

    if not resolved:
        raise ValueError(
            f"{label} is missing. Pass it to LatentSenseClient(...) or set "
            f"the {env_var} environment variable."
        )
    if resolved == placeholder:
        warnings.warn(
            f"{label} is still set to the placeholder value {placeholder!r} "
            f"in {source}. Requests will fail with a 401 until you use your "
            f"real {label.lower()}."
        )
    return resolved


class SessionCore:
    def __init__(
        self,
        project_id: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.project_id = _resolve_config(
            project_id, "LST_PROJECT_ID", "Project ID", "your-project-id"
        )
        self.api_key = _resolve_config(
            api_key, "LST_API_KEY", "API key", "your-api-key"
        )

        self.base_url = base_url or os.environ.get(
            "LST_API_BASE_URL", "https://controller.latentsense.com"
        )
        self.requests_session = requests.Session()
        self.requests_session.headers.update(
            {"x-api-key": self.api_key, "Accept": "application/json"}
        )
