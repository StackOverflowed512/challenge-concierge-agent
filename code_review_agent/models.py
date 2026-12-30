
from pydantic import BaseModel, Field
from typing import Literal


class Finding(BaseModel):
    file: str = Field(
        description="Repository-relative path of the affected file"
    )

    line: int = Field(
        description="Line number in the new version of the file"
    )

    severity: Literal["critical", "high", "medium", "low"]

    category: str = Field(
        description="Category such as security, bug, performance, or maintainability"
    )

    description: str = Field(
        description="Clear explanation of the problem and why it matters"
    )

    proposed_fix: str = Field(
        description="Suggested way to fix the problem"
    )


class ReviewResult(BaseModel):
    findings: list[Finding] = Field(default_factory=list)

    summary: str = Field(
        description="Overall summary of the pull request"
    )
