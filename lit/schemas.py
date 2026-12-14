from typing import Literal

from pydantic import BaseModel, Field

FactType = Literal["number", "entity", "relation", "cause"]
Verdict = Literal["preserved", "distorted", "lost"]


class Fact(BaseModel):
    id: str
    text: str
    type: FactType
    anchor: str | None = None


class FactList(BaseModel):
    facts: list[Fact] = Field(min_length=5, max_length=8)


class HopVerdict(BaseModel):
    fact_id: str
    verdict: Verdict


class HopJudgement(BaseModel):
    hop: int
    verdicts: list[HopVerdict]
    invented: list[str] = []


class JudgeOutput(BaseModel):
    hops: list[HopJudgement]


class HopResult(BaseModel):
    hop: int
    text: str
    similarity: float | None = None
    survival: float | None = None
    anchor_survival: float | None = None
    verdicts: dict[str, Verdict] = {}
    invented: list[str] = []


class Chain(BaseModel):
    id: str
    original: str
    facts: list[Fact]
    hops: list[HopResult]
    floor_similarity: float | None = None
    meta: dict = {}
