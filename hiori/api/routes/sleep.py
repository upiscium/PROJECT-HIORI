"""Sleep cycle routes."""

from typing import cast

from fastapi import APIRouter, Depends

from hiori.api.dependencies import (
    get_agent_runtime,
    get_sleep_cycle_manager,
)
from hiori.api.runtime_execution import execute
from hiori.api.schemas.sleep import SleepRunResponse
from hiori.learning import SleepCycleManager, SleepCycleResult
from hiori.runtime import AgentEventSource, AgentEventType, AgentRuntime


router = APIRouter(
    prefix="/api/sleep", tags=["sleep"]
)


@router.post("/run", response_model=SleepRunResponse)
def run_sleep(
    manager: SleepCycleManager = Depends(get_sleep_cycle_manager),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> SleepRunResponse:
    result = cast(
        SleepCycleResult,
        execute(runtime, AgentEventType.SLEEP, AgentEventSource.API_SLEEP_RUN, manager.run),
    )
    result = manager.complete_post_commit(result)
    return SleepRunResponse(
        selected_episode_ids=result.selected_episode_ids,
        semantic_memory_ids=result.semantic_memory_ids,
        dream_dataset_path=result.dream_dataset_path,
        adapter_id=None
        if result.adapter_entry is None
        else result.adapter_entry.adapter_id,
        adapter_status=None
        if result.adapter_entry is None
        else result.adapter_entry.status.value,
        dry_run=None
        if result.training_result is None
        else result.training_result.dry_run,
        learning_skipped_reason=result.learning_skipped_reason,
        skipped_episode_ids=result.skipped_episode_ids,
    )
