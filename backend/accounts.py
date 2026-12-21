"""Local account storage and browser sessions for DeepShield."""

from contextlib import closing
from hashlib import scrypt, sha256
import os
from pathlib import Path
import re
from secrets import compare_digest, token_bytes, token_urlsafe
import sqlite3
from threading import BoundedSemaphore
from time import time
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

class AccountRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def route(request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                # Validation responses must never echo submitted passwords.
                raise HTTPException(422, "Check the email, name, and password fields.") from exc

        return route


router = APIRouter(prefix="/api/auth", route_class=AccountRoute)
COOKIE = "deepshield_session"
SESSION_TTL = 7 * 24 * 60 * 60
PUBLIC_PATHS = {"/api/auth/signup", "/api/auth/login", "/api/auth/session"}
PASSWORD_WORKERS = BoundedSemaphore(2)


def local_enabled():
    return os.getenv("DEEPSHIELD_AUTH_MODE") == "local"


def connect_accounts():
    results = Path(os.getenv("DEEPSHIELD_DB", "var/deepshield.sqlite3"))
    path = results.with_name(f"{results.stem}-identity.sqlite3")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS accounts (
            id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
            salt BLOB NOT NULL, password_hash BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires INTEGER NOT NULL
        );
    """)
    return db


def password_hash(password, salt):
    if not PASSWORD_WORKERS.acquire(blocking=False):
        raise HTTPException(429, "Sign-in capacity is busy. Try again shortly.")
    try:
        return scrypt(password.encode(), salt=salt, n=2**16, r=8, p=2,
                      maxmem=96 * 1024 * 1024, dklen=32)
    finally:
        PASSWORD_WORKERS.release()


def account_for(token):
    if not token or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        return None
    with closing(connect_accounts()) as db:
        row = db.execute("""
            SELECT accounts.id, accounts.email, accounts.name FROM sessions
            JOIN accounts ON accounts.id = sessions.user_id
            WHERE token_hash = ? AND expires > ?
        """, (sha256(token.encode()).hexdigest(), int(time()))).fetchone()
    return dict(zip(("id", "email", "name"), row)) if row else None


def require_local():
    if not local_enabled():
        raise HTTPException(404, "Local accounts are unavailable.")


def check_origin(request):
    origin = os.getenv("DEEPSHIELD_AUTH_ORIGIN", "http://localhost:3000")
    if request.headers.get("origin") != origin:
        raise HTTPException(403, "Open DeepShield from its configured website address.")


class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(min_length=1, max_length=128)


class Signup(Credentials):
    name: str = Field(min_length=1, max_length=80)


@router.post("/signup", status_code=201)
def signup(data: Signup):
    require_local()
    email, name = data.email.strip().lower(), data.name.strip()
    if not re.fullmatch(r"[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+", email) or not name:
        raise HTTPException(422, "Enter a name and a valid email address.")
    if len(data.password) < 12:
        raise HTTPException(422, "Use at least 12 characters for your password.")
    salt = token_bytes(16)
    digest = password_hash(data.password, salt)
    try:
        with closing(connect_accounts()) as db, db:
            db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?, ?)",
                       (f"user_{uuid4().hex}", email, name, salt, digest))
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "An account already exists for this email. Sign in instead.") from exc
    return {"created": True}


@router.post("/login")
def login(data: Credentials, request: Request):
    require_local()
    email = data.email.strip().lower()
    with closing(connect_accounts()) as db:
        row = db.execute("SELECT id, salt, password_hash FROM accounts WHERE email = ?", (email,)).fetchone()

    user, salt, expected = row if row else (None, bytes(16), bytes(32))
    if not compare_digest(password_hash(data.password, salt), expected) or user is None:
        raise HTTPException(401, "Email or password is incorrect.")

    token = token_urlsafe(32)
    previous = request.cookies.get(COOKIE)
    now = int(time())
    with closing(connect_accounts()) as db, db:
        db.execute("DELETE FROM sessions WHERE expires <= ? OR token_hash = ?",
                   (now, sha256(previous.encode()).hexdigest() if previous else ""))
        db.execute("INSERT INTO sessions VALUES (?, ?, ?)",
                   (sha256(token.encode()).hexdigest(), user, now + SESSION_TTL))
    response = JSONResponse({"signed_in": True})
    origin = os.getenv("DEEPSHIELD_AUTH_ORIGIN", "http://localhost:3000")
    response.set_cookie(COOKIE, token, max_age=SESSION_TTL, httponly=True,
                        samesite="lax", secure=origin.startswith("https://"))
    return response


@router.get("/session")
def session(request: Request):
    require_local()
    account = account_for(request.cookies.get(COOKIE))
    if account is None:
        raise HTTPException(401, "Sign in to continue.")
    return account


@router.post("/logout", status_code=204)
def logout(request: Request):
    require_local()
    token = request.cookies.get(COOKIE)
    if token:
        with closing(connect_accounts()) as db, db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (sha256(token.encode()).hexdigest(),))
    response = Response(status_code=204)
    response.delete_cookie(COOKIE)
    return response
