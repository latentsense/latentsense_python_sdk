from typing import List, Literal, Optional, Annotated, Union

from pydantic import BaseModel, ValidationError, Field

from latentsense_sdk.schemas import SimpleTextFile, Location
from latentsense_sdk.segments import Segment


class RelationshipMeasures(BaseModel):
    salience: float
    relevance: float


class RelationshipPartSpan(BaseModel):
    location: Location
    text: Optional[str] = None


class GraphEdge(BaseModel):
    source: str
    canonical_relation: str
    to: str
    num_reasoning_signifiers: int
    original_triplet: str
    proposition: str
    segment: Optional[Segment] = None

    @property
    def corpus_name(self):
        if self.segment is None:
            return None
        return self.segment.file_detail.corpus_name


class GraphInfo(BaseModel):
    nodes: List[str]
    edges: List[GraphEdge]


class RelationshipAnalysis(BaseModel):
    id: int
    parent: RelationshipPartSpan
    child: RelationshipPartSpan
    relation: RelationshipPartSpan
    measures: RelationshipMeasures
    segment: Segment
    previous_segments: List[Segment]

    def __str__(self):
        return f"{self.parent} - {self.relation} - {self.child}"


class TableColumn(BaseModel):
    name: str
    dtype: str
    sample_values: List[str]


class TableInfo(BaseModel):
    name: str
    file_name: str
    parquet_s3_key: str
    row_count: int
    columns: List[TableColumn]


class ReasonerXFileAnalysis(BaseModel):
    file: SimpleTextFile
    graph: GraphInfo
    tables: List[TableInfo] = []


class RelsFileAnalysis(BaseModel):
    file: SimpleTextFile
    relationships: List[RelationshipAnalysis]
    concepts: List[str]


class RelsFileAnalysisWithOriginal(RelsFileAnalysis):
    runId: str
    originalBytes: str


class ReasonerXFileAnalysisWithOriginal(ReasonerXFileAnalysis):
    runId: str
    originalBytes: str


### Chat Types


class RxMapEdgeEvidence(BaseModel):
    type: Literal["rx_map_edge"] = "rx_map_edge"
    edge: GraphEdge


class TabularValuesEvidence(BaseModel):
    type: Literal["tabular_values"] = "tabular_values"
    table_name: str
    columns: List[str]
    row_ids: List[int]
    rows: List[List[Optional[str]]]
    is_truncated: bool = False


class TabularComputedValuesEvidence(BaseModel):
    type: Literal["tabular_computed_values"] = "tabular_computed_values"
    rationale: str = ""
    query: str
    columns: List[str]
    rows: List[List[Optional[str]]]
    is_truncated: bool = False


Evidence = Annotated[
    Union[RxMapEdgeEvidence, TabularValuesEvidence, TabularComputedValuesEvidence],
    Field(discriminator="type"),
]


class RexMessage(BaseModel):
    text: str
    type: str


class HumanRexMessage(RexMessage):
    type: Literal["human"] = "human"


class AiRexMessage(RexMessage):
    type: Literal["ai"] = "ai"
    evidence: List[Evidence]

    @classmethod
    def from_stored(cls, content: str) -> "AiRexMessage":
        try:
            return cls.model_validate_json(content)
        except ValidationError:
            # messages saved before evidence became structured are plain text
            return cls(text=content, evidence=[])
