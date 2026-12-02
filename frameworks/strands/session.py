"""Strands session and state management."""

from pathlib import Path

from strands import Agent
from strands.models.llamacpp import LlamaCppModel
from strands.session import SnapshotSessionManager
from strands.storage import LocalFileStorage

from frameworks.strands.agent_tools import load_saved_job

JOB_SELECTION_AGENT_ID = "job-selection-agent"


def create_session_agent(
    model: LlamaCppModel,
    session_id: str,
    session_dir: Path,
) -> Agent:
    """Create a persistent job-selection agent for one named session."""
    session_dir.mkdir(parents=True, exist_ok=True)
    storage = LocalFileStorage(base_dir=str(session_dir))
    session_manager = SnapshotSessionManager(
        session_id=session_id,
        storage=storage,
    )

    return Agent(
        model=model,
        agent_id=JOB_SELECTION_AGENT_ID,
        session_manager=session_manager,
        tools=[load_saved_job],
        system_prompt=(
            "Help the user review locally saved jobs. "
            "Use load_saved_job before discussing a specific saved job. "
            "Remember the user's selected job within this session."
        ),
        callback_handler=None,
    )
