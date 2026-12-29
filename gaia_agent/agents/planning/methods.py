"""Environment probes and computation strategies selected during execution."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from pydantic.json_schema import SkipJsonSchema


class Capability(BaseModel):
    """Request a workspace check. A name alone never establishes availability."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["command", "module"]
    name: str
    package: str | None = Field(description="Bare Debian package for a command or PyPI distribution for a module.")


class Method(BaseModel):
    """Separate the evidence needed to describe a problem from the work to solve it."""

    requires_solver: bool = Field(default_factory=lambda: True)
    arithmetic_only: bool = Field(default_factory=bool, description=(
        "Once the operands are known, one plain arithmetic expression gives the answer."))
    ranked_search: bool = Field(default_factory=bool, description=(
        "Use bounded numerical search to recommend an action, including a search for a guaranteed outcome. "
        "False for exact or exhaustive methods."))
    proof_required: SkipJsonSchema[bool] = False  # Only present in historical responses.
    inputs: str = Field(min_length=1)
    algorithm: str = Field(min_length=1)
    validation: str = Field(min_length=1)
    capabilities: list[Capability] = Field(max_length=3)
    solver_command: str | None = Field(default=None, description=(
        "Exact executable name from capabilities when the method requires a native solver. "
        "Use null for library-only methods and optional utilities."))


class ProofMethod(Method):
    """Only free-form answers can include a separate derivation or certificate."""

    proof_request: str | None = Field(default=None, description=(
        "Exact words explicitly asking to submit a proof, derivation or certificate. "
        "Null when the question specifies a property of the desired result."))


class SolverTools(BaseModel):
    """Keep package identifiers separate from the names Python can use."""

    executable: str | None
    debian_package: str | None
    import_name: str | None = Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    distribution: str | None
