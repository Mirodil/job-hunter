"""Scaffold for wrapping the sequential crew in a CrewAI Flow."""

from pathlib import Path

from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel

from core.config import Settings
from core.models.candidate import CandidateProfile
from frameworks.crewai.runner import CrewAIJobRunResult
from tools.job_search import JobDocument


class JobMatchFlowState(BaseModel):
    """Serializable inputs and final artifact location for one flow run."""

    candidate_path: Path
    job_identifier: str
    result_path: Path | None = None


class JobMatchFlow(Flow[JobMatchFlowState]):
    """Load inputs, run the crew, validate outputs, and save artifacts."""

    settings: Settings

    @start()
    def load_inputs(self) -> tuple[CandidateProfile, JobDocument]:
        """Load the candidate profile and selected saved job."""
        raise NotImplementedError

    @listen(load_inputs)
    def run_crew(
        self,
        inputs: tuple[CandidateProfile, JobDocument],
    ) -> CrewAIJobRunResult:
        """Execute the three-agent sequential crew."""
        raise NotImplementedError

    @listen(run_crew)
    def validate_and_save(self, result: CrewAIJobRunResult) -> Path:
        """Validate final output and persist the flow artifacts."""
        raise NotImplementedError
