import io
import json
import zipfile
from typing import List, Type, TypeVar

from pydantic import BaseModel

ResponseModelT = TypeVar("ResponseModelT", bound=BaseModel)


def extract_zip_results(
        compressed_content: bytes,
        run_id: str,
        response_model: Type[ResponseModelT]
) -> List[ResponseModelT]:
    results = []
    with zipfile.ZipFile(io.BytesIO(compressed_content)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            content = archive.read(info).decode("utf-8")
            content_objs = json.loads(content)
            for content_obj in content_objs:
                content_obj["runId"] = run_id
                content_obj["originalBytes"] = ""
                results.append(response_model.model_validate(content_obj))
    return results
