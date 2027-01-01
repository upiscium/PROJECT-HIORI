"""Reading a reply aloud with a voice of TSUMGI (``read_aloud``).  Nothing is stored; the words and the sound only pass through."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
from typing import TypeVar

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict, Field

from hiori.config.schema import ReadAloudSettings
from hiori.speech.tsumgi import MAX_CHARS, MAX_NAME, Call, Reason, SpeechError

LOGGER = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["speech"])

AT_ONCE = 2  # the sentence that is read and the next one
LIST_SECONDS = 5.0
_T = TypeVar("_T")
_STATUS = {Reason.DOWN: 503, Reason.SLOW: 504, Reason.REFUSED: 502, Reason.FAILED: 502}


class VoiceSchema(BaseModel):
    model: str
    name: str
    credit: str | None


class VoicesResponse(BaseModel):
    enabled: bool
    voices: list[VoiceSchema]  # none while TSUMGI does not answer


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=MAX_NAME)
    voice: str = Field(min_length=1, max_length=MAX_NAME)
    text: str = Field(min_length=1, max_length=MAX_CHARS, pattern=r"\S")


def _call(http: Request, seconds: float | None = None) -> Call | None:
    settings: ReadAloudSettings = http.app.state.settings.read_aloud
    if not settings.enabled or settings.url is None:
        return None
    return Call(settings.url, settings.token_file, seconds or settings.timeout_seconds)


@router.get("/speech/voices", response_model=VoicesResponse)
async def voices(http: Request) -> VoicesResponse:
    call = _call(http, LIST_SECONDS)
    if call is None:
        return VoicesResponse(enabled=False, voices=[])
    try:
        found = await _ask(http, call, lambda call: call.voices())
    except SpeechError as error:
        LOGGER.warning("read_aloud: no voices (%s)", error.reason.value)
        found = []
    return VoicesResponse(enabled=True, voices=[VoiceSchema(model=v.model, name=v.name, credit=v.credit) for v in found])


@router.post("/speech", response_class=Response)
async def speech(request: SpeechRequest, http: Request) -> Response:
    call = _call(http)
    if call is None:
        raise HTTPException(status_code=404, detail="SPEECH_OFF")
    try:
        sound = await _ask(http, call, lambda call: call.sound(request.model, request.voice, request.text))
    except SpeechError as error:
        LOGGER.warning("read_aloud: no sound (%s)", error.reason.value)
        raise HTTPException(status_code=_STATUS[error.reason], detail=error.reason.value) from None
    return Response(sound, media_type="audio/wav", headers={"Cache-Control": "no-store"})


async def _ask(http: Request, call: Call, ask: Callable[[Call], _T]) -> _T:
    """``ask(call)`` in a thread, ended with the time limit or when the screen hangs up (it was stopped)."""

    state = http.app.state
    slots: asyncio.Semaphore | None = getattr(state, "speech_slots", None)
    if slots is None:
        slots = state.speech_slots = asyncio.Semaphore(AT_ONCE)

    async def work() -> _T:
        async with slots:
            thread = asyncio.ensure_future(run_in_threadpool(ask, call))
            try:
                return await asyncio.shield(thread)
            except asyncio.CancelledError:
                call.close()
                await asyncio.wait({thread})  # it ends now: no thread is left behind, and the place is free only then
                thread.exception()
                raise

    async def gone() -> None:
        while (await http.receive())["type"] != "http.disconnect":
            pass

    tasks = (asyncio.ensure_future(work()), asyncio.ensure_future(gone()))
    try:
        await asyncio.wait(tasks, timeout=call.seconds + 1, return_when=asyncio.FIRST_COMPLETED)
        if not tasks[0].done():
            raise SpeechError(Reason.SLOW)  # nobody reads it when the screen is gone
        return tasks[0].result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
