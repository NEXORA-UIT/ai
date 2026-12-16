"""Stable internal API response for board knowledge-base maintenance."""

from typing import NoReturn

from fastapi import HTTPException

from src.persistence.board_index import BoardIndexError


def raise_index_http_error(error: BoardIndexError) -> NoReturn:
    raise HTTPException(
        status_code=503, detail={"code": error.code, "message": error.message}
    ) from error
