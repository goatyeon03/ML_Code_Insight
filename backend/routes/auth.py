"""Create and validate browser sessions without exposing the session cookie to JavaScript."""

from contextlib import closing
import hashlib
from hmac import compare_digest
import secrets
import time

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from backend.db import get_conn


router = APIRouter(prefix="/auth")
GRANT_TTL_SECONDS = 60
SESSION_TTL_SECONDS = 12 * 60 * 60
COOKIE_PREFIX = "ml_insight_session_"


class LoginRequest(BaseModel):
    username: str
    password: str


class GrantRequest(BaseModel):
    grant: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")
    previous_tab: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{32}$")


class TabRequest(BaseModel):
    tab: str = Field(pattern=r"^[A-Za-z0-9_-]{32}$")


class SessionRequest(TabRequest):
    token: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


@router.post("/login")
def login(credentials: LoginRequest, response: Response):
    with closing(get_conn()) as conn, conn:
        user = conn.execute(
            "SELECT id, password_hash FROM users WHERE username = ?", (credentials.username,)
        ).fetchone()
        if not user or not compare_digest(user[1], _digest(credentials.password)):
            raise HTTPException(status_code=401, detail="Invalid username or password.")

        grant = secrets.token_urlsafe(32)
        now = int(time.time())
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
        conn.execute(
            "INSERT INTO auth_sessions (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
            (_digest(grant), user[0], now + GRANT_TTL_SECONDS),
        )
    response.headers["Cache-Control"] = "no-store"
    return {"grant": grant}


@router.post("/exchange")
def exchange(body: GrantRequest, request: Request, response: Response):
    token = secrets.token_urlsafe(32)
    tab = secrets.token_urlsafe(24)
    now = int(time.time())
    with closing(get_conn()) as conn, conn:
        updated = conn.execute(
            """
            UPDATE auth_sessions SET token_hash = ?, tab = ?, expires_at = ?
            WHERE token_hash = ? AND tab IS NULL AND expires_at > ?
              AND user_id IN (SELECT id FROM users)
            """,
            (_digest(token), tab, now + SESSION_TTL_SECONDS, _digest(body.grant), now),
        )
        if not updated.rowcount:
            raise HTTPException(status_code=401, detail="Login expired. Please try again.")

        # Replace the prior session if this tab is signing in again.
        previous_tab = body.previous_tab
        if previous_tab and (previous_token := request.cookies.get(COOKIE_PREFIX + previous_tab)):
            conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ? AND tab = ?",
                (_digest(previous_token), previous_tab),
            )
            response.delete_cookie(COOKIE_PREFIX + previous_tab, httponly=True, samesite="strict")

    response.set_cookie(
        COOKIE_PREFIX + tab,
        token,
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https" or request.headers.get("X-Forwarded-Proto") == "https",
    )
    response.headers["Cache-Control"] = "no-store"
    return {"tab": tab}


@router.post("/session")
def resolve_session(body: SessionRequest, response: Response):
    with closing(get_conn()) as conn:
        user = conn.execute(
            """
            SELECT users.id, users.username FROM auth_sessions
            JOIN users ON auth_sessions.user_id = users.id
            WHERE auth_sessions.token_hash = ? AND auth_sessions.tab = ?
              AND auth_sessions.expires_at > ?
            """,
            (_digest(body.token), body.tab, int(time.time())),
        ).fetchone()
    if not user:
        raise HTTPException(status_code=401, detail="Session expired.")
    response.headers["Cache-Control"] = "no-store"
    return {"user_id": user[0], "username": user[1]}


@router.post("/logout")
def logout(body: TabRequest, request: Request, response: Response):
    cookie = COOKIE_PREFIX + body.tab
    token = request.cookies.get(cookie)
    if token:
        with closing(get_conn()) as conn, conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ? AND tab = ?",
                (_digest(token), body.tab),
            )
    response.delete_cookie(cookie, httponly=True, samesite="strict")
    response.headers["Cache-Control"] = "no-store"
    return {"ok": True}
