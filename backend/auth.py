"""JWT / OAuth2 authentication and SQLite user store using bcrypt + PyJWT."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

import bcrypt
import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


class UserRegisterRequest(BaseModel):
    email: str = Field(min_length=4, max_length=120)
    password: str = Field(min_length=6, max_length=128)
    full_name: str = Field(default="Godot Developer", max_length=80)
    role: Literal["developer", "admin"] = "developer"


class UserPublic(BaseModel):
    id: int
    email: str
    full_name: str
    role: Literal["developer", "admin"]


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserPublic


class AuthService:
    """SQLite-backed user store with bcrypt password hashing and HS256 JWT issuance."""

    def __init__(self, db_path: str | Path, settings: Settings) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self._init_db()
        if settings.seed_demo_user:
            self._ensure_demo_user()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'developer',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _ensure_demo_user(self) -> None:
        if self.get_user_by_email("demo@goassist.dev") is None:
            self.register_user(
                UserRegisterRequest(
                    email="demo@goassist.dev",
                    password="GoAssist2025!",
                    full_name="Demo Godot Architect",
                    role="developer",
                )
            )

    @staticmethod
    def hash_password(password: str) -> str:
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    @staticmethod
    def verify_password(password: str, password_hash: str) -> bool:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))

    def get_user_by_email(self, email: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, email, password_hash, full_name, role FROM users WHERE email = ?",
                (email.lower().strip(),),
            ).fetchone()
            return dict(row) if row else None

    def register_user(self, req: UserRegisterRequest) -> UserPublic:
        normalized = req.email.lower().strip()
        if "@" not in normalized:
            raise HTTPException(status_code=422, detail="Invalid email format.")
        if self.get_user_by_email(normalized) is not None:
            raise HTTPException(status_code=409, detail="Email is already registered.")
        pw_hash = self.hash_password(req.password)
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO users (email, password_hash, full_name, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (normalized, pw_hash, req.full_name.strip(), req.role, now),
            )
            conn.commit()
            user_id = int(cur.lastrowid)
        return UserPublic(
            id=user_id,
            email=normalized,
            full_name=req.full_name.strip(),
            role=req.role,
        )

    def authenticate_user(self, email: str, password: str) -> UserPublic:
        record = self.get_user_by_email(email)
        if record is None or not self.verify_password(password, record["password_hash"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return UserPublic(
            id=record["id"],
            email=record["email"],
            full_name=record["full_name"],
            role=record["role"],
        )

    def create_access_token(self, user: UserPublic) -> str:
        expire = datetime.now(UTC) + timedelta(minutes=self.settings.jwt_expire_minutes)
        payload = {
            "sub": user.email,
            "uid": user.id,
            "role": user.role,
            "exp": expire,
        }
        return jwt.encode(
            payload, self.settings.jwt_secret_key, algorithm=self.settings.jwt_algorithm
        )

    def decode_token(self, token: str) -> UserPublic:
        try:
            payload = jwt.decode(
                token,
                self.settings.jwt_secret_key,
                algorithms=[self.settings.jwt_algorithm],
            )
            email = str(payload.get("sub", ""))
        except jwt.PyJWTError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        record = self.get_user_by_email(email)
        if record is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User associated with token no longer exists.",
            )
        return UserPublic(
            id=record["id"],
            email=record["email"],
            full_name=record["full_name"],
            role=record["role"],
        )


def get_auth_service(settings: Annotated[Settings, Depends(get_settings)]) -> AuthService:
    return AuthService(db_path=settings.auth_db_path, settings=settings)


async def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> UserPublic:
    return auth_service.decode_token(token)


auth_router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


@auth_router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    body: UserRegisterRequest,
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> TokenResponse:
    user = auth_service.register_user(body)
    token = auth_service.create_access_token(user)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=auth_service.settings.jwt_expire_minutes,
        user=user,
    )


@auth_router.post("/login", response_model=TokenResponse)
async def login(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    auth_service: Annotated[AuthService, Depends(get_auth_service)],
) -> TokenResponse:
    user = auth_service.authenticate_user(form_data.username, form_data.password)
    token = auth_service.create_access_token(user)
    return TokenResponse(
        access_token=token,
        expires_in_minutes=auth_service.settings.jwt_expire_minutes,
        user=user,
    )


@auth_router.get("/me", response_model=UserPublic)
async def me(current_user: Annotated[UserPublic, Depends(get_current_user)]) -> UserPublic:
    return current_user
