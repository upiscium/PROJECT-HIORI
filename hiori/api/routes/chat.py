"""Chat routes."""

import base64
import binascii
import hashlib
import logging
from typing import NamedTuple, cast

from fastapi import APIRouter, Depends, HTTPException, Request

from hiori.api.dependencies import (
    get_agent_runtime,
    get_chat_log,
    get_main_loop,
    open_chat_log,
)
from hiori.api.runtime_execution import execute_with_event
from hiori.api.schemas.chat import (
    ChatLogTurnSchema,
    ChatRequest,
    ChatResponse,
    ChatSessionCreateRequest,
    ChatSessionDetailResponse,
    ChatSessionListResponse,
    ChatSessionRenameRequest,
    ChatSessionSchema,
    CommandTicketSchema,
    CommandTicketStatusResponse,
    EmotionSchema,
    FileReadSchema,
    FileTypesResponse,
    ModelSchema,
)
from hiori.attached_file.quote import marked
from hiori.attached_file.read import FileText, Reason
from hiori.attached_file.take import take_file, taken
from hiori.chat_log import ChatLogStore, ChatLogUnavailable, ChatSession, ChatSessionNotFound
from hiori.r16.driver import R16Driver
from hiori.runtime import (
    AgentEventSource,
    AgentEventType,
    AgentRuntime,
    ChatResult,
    ChatContextSelectors,
    HioriMainLoop,
)


router = APIRouter(prefix="/api", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    http: Request,
    main_loop: HioriMainLoop = Depends(get_main_loop),
    runtime: AgentRuntime = Depends(get_agent_runtime),
) -> ChatResponse:
    given = given_file(request, http)
    message = request.message if given is None else marked(request.message)
    # The transcript is opened only for a request that names a session, and
    # an unusable store never blocks the turn (it is display-only).
    chat_log: ChatLogStore | None = None
    if request.chat_session_id is not None:
        try:
            chat_log = open_chat_log(http)
            # An unknown session fails before the turn is admitted.
            _require_session(chat_log, request.chat_session_id)
        except ChatLogUnavailable:
            logger.warning("chat transcript unavailable; the turn runs unsaved", exc_info=True)
            chat_log = None
    selectors = ChatContextSelectors(
        context_id=request.context_id,
        client_session_id=request.client_session_id,
        interlocutor_key=request.interlocutor_key,
    )
    outcome = execute_with_event(
        runtime,
        AgentEventType.CHAT,
        AgentEventSource.API_CHAT,
        lambda: main_loop.chat(message, selectors=selectors)
        if given is None
        else main_loop.chat(message, selectors=selectors, file=given.file),
    )
    result = cast(ChatResult, outcome.value)
    response = chat_response_from_result(result)
    if request.chat_session_id is not None:
        response = response.model_copy(
            update={
                "transcript_saved": chat_log is not None
                and _save_exchange(chat_log, request.chat_session_id, message, result)
            }
        )
    driver = _driver(http)
    if driver is None:
        return response
    # The one CHAT hook (#370 D0 §1): enqueue only, right before responding.
    ticket = driver.notify_chat_terminal(
        outcome,  # type: ignore[arg-type]
        message,
    )
    return response.model_copy(
        update={
            "incarnation": review_incarnation(http, driver),
            "command_ticket": None
            if ticket is None
            else CommandTicketSchema(
                ticket_id=ticket.ticket_id,
                kind=ticket.kind.value,
                status=ticket.status.value,
            ),
        }
    )


@router.get(
    "/chat/commands/{ticket_id}", response_model=CommandTicketStatusResponse
)
def command_status(ticket_id: str, http: Request) -> CommandTicketStatusResponse:
    """A command ticket's settled status (#370 D1 2-2); 404 when unknown.

    Same authentication as chat. It reads only the driver's in-memory
    results, never live owner state (D2 P1-4).
    """

    driver = _driver(http)
    view = None if driver is None else driver.ticket(ticket_id)
    if view is None:
        raise HTTPException(status_code=404, detail="Command ticket not found")
    return CommandTicketStatusResponse(
        status=view.status.value,
        reason=None if view.reason is None else view.reason.value,
    )


@router.get("/chat/file-types", response_model=FileTypesResponse)
def file_types(http: Request) -> FileTypesResponse:
    """What the screen may offer to send with a message."""

    return FileTypesResponse(types=taken() if _reads_files(http) else {})


@router.get("/chat/sessions", response_model=ChatSessionListResponse)
def list_chat_sessions(
    chat_log: ChatLogStore = Depends(get_chat_log),
) -> ChatSessionListResponse:
    return ChatSessionListResponse(
        sessions=[_session_schema(session) for session in chat_log.list_sessions()]
    )


@router.post("/chat/sessions", response_model=ChatSessionSchema, status_code=201)
def create_chat_session(
    request: ChatSessionCreateRequest,
    chat_log: ChatLogStore = Depends(get_chat_log),
) -> ChatSessionSchema:
    return _session_schema(chat_log.create_session(request.title))


@router.get("/chat/sessions/{session_id}", response_model=ChatSessionDetailResponse)
def get_chat_session(
    session_id: str, chat_log: ChatLogStore = Depends(get_chat_log)
) -> ChatSessionDetailResponse:
    session = _require_session(chat_log, session_id)
    return ChatSessionDetailResponse(
        session=_session_schema(session),
        turns=[
            ChatLogTurnSchema(
                role=turn.role,
                content=turn.content,
                episode_id=turn.episode_id,
                created_at=turn.created_at,
            )
            for turn in chat_log.turns(session_id)
        ],
    )


@router.patch("/chat/sessions/{session_id}", response_model=ChatSessionSchema)
def rename_chat_session(
    session_id: str,
    request: ChatSessionRenameRequest,
    chat_log: ChatLogStore = Depends(get_chat_log),
) -> ChatSessionSchema:
    try:
        return _session_schema(chat_log.rename_session(session_id, request.title))
    except ChatSessionNotFound:
        raise HTTPException(status_code=404, detail="Chat session not found") from None


@router.delete("/chat/sessions/{session_id}", status_code=204)
def delete_chat_session(
    session_id: str, chat_log: ChatLogStore = Depends(get_chat_log)
) -> None:
    """Delete a session's transcript only; what the subject remembers is untouched."""

    try:
        chat_log.delete_session(session_id)
    except ChatSessionNotFound:
        raise HTTPException(status_code=404, detail="Chat session not found") from None


def _require_session(chat_log: ChatLogStore, session_id: str) -> ChatSession:
    try:
        return chat_log.get_session(session_id)
    except ChatSessionNotFound:
        raise HTTPException(status_code=404, detail="Chat session not found") from None


def _save_exchange(
    chat_log: ChatLogStore, session_id: str, message: str, result: ChatResult
) -> bool:
    """Record a committed turn; a failure here never fails the turn itself."""

    try:
        chat_log.append_exchange(session_id, message, result.response, result.episode_id)
    except Exception:
        logger.warning("chat transcript write failed", exc_info=True)
        return False
    return True


def _session_schema(session: ChatSession) -> ChatSessionSchema:
    return ChatSessionSchema(
        session_id=session.session_id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


def _driver(http: Request) -> R16Driver | None:
    driver = getattr(http.app.state, "r16_driver", None)
    return driver if isinstance(driver, R16Driver) else None


def review_incarnation(http: Request, driver: R16Driver) -> str | None:
    """The incarnation a turn's review actions belong to, or None while a review could not get anywhere.

    A review needs the INTEREST a turn raised, and with surprise switched off no turn raises one: every review would end on
    hold.  The screen offers its review actions only where this is set, so they come back with surprise."""

    settings = getattr(http.app.state, "settings", None)
    if not driver.active or (settings is not None and not settings.emotion.surprise_enabled):
        return None
    return driver.incarnation


class GivenFile(NamedTuple):
    file: FileText
    digest: str  # of the bytes: tells a resend from another file under the same request id


def _reads_files(http: Request) -> bool:
    settings = getattr(http.app.state, "settings", None)
    return settings is not None and settings.read_file.enabled


def given_file(request: ChatRequest, http: Request) -> GivenFile | None:
    """The file of a message (``read_file``), or None without one.  Refused before the turn is admitted, so nothing is stored.

    The answer to a file that cannot be read is a code of ``Reason``; no part of the file is in it, or in a log."""

    if not request.attachments or not _reads_files(http):
        reject_unsupported_attachments(request)
        return None
    if request.interlocutor_key is not None:  # a guest; one named by context_id is never shown it (``_run_chat``)
        raise HTTPException(status_code=403, detail="FILE_OWNER_ONLY")
    [first, *more] = request.attachments
    if more or first.type != "file" or first.data is None:
        raise HTTPException(status_code=422, detail="FILE_ONE_ONLY")
    if len(first.data) > max(taken().values()) * 4 // 3 + 4:
        raise HTTPException(status_code=422, detail=Reason.TOO_LARGE.value)
    try:
        data = base64.b64decode(first.data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail="FILE_BAD_DATA") from None
    file = take_file(first.name or "", data, http.app.state.settings.read_file.max_chars)
    if isinstance(file, Reason):
        raise HTTPException(status_code=422, detail=file.value)
    return GivenFile(file, hashlib.sha256(data).hexdigest())


def file_read_schema(result: ChatResult) -> FileReadSchema | None:
    read = result.file_read
    if read is None:
        return None
    return FileReadSchema(
        shown=read.shown, total=read.total, cut=read.cut, unit="pages" if read.pages else "chars", no_text=read.no_text
    )


def reject_unsupported_attachments(request: ChatRequest) -> None:
    if request.attachments:
        raise HTTPException(
            status_code=422,
            detail="Attachments are schema-only in v1.0; runtime execution is text-only.",
        )


def chat_response_from_result(result: ChatResult) -> ChatResponse:
    return ChatResponse(
        episode_id=result.episode_id,
        response=result.response,
        emotion=EmotionSchema(
            valence=result.valence,
            arousal=result.arousal,
            optimal_loss=result.optimal_loss,
        ),
        model=ModelSchema(model_id=result.model_id, adapter_id=result.adapter_id),
        experience_id=result.experience_id,
        truncated=result.truncated,
        file_read=file_read_schema(result),
    )
