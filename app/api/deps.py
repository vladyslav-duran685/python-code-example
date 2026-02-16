from __future__ import annotations

import uuid
from typing import Callable, Iterable, Optional

from fastapi import Depends, HTTPException, Request, status, Query
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.core.config import settings
from app.models.domain import UserDB, TeacherDB
from app.core.security import decode_token
from app.services.grades.conversion import GradingSystem

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/v1/auth/login", auto_error=False)


def get_current_user(
    request: Request,
    token: str | None = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> UserDB:
    # Prefer Authorization: Bearer <token> for API clients.
    # For browser-based sessions, fall back to HttpOnly cookie.
    if not token:
        cookie_token = request.cookies.get(settings.auth_cookie_name)
        token = cookie_token or None

    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")

    try:
        payload = decode_token(token)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    sub = payload.get("sub")
    if not sub:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    try:
        user_id = uuid.UUID(str(sub))
    except ValueError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    user = db.get(UserDB, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")

    # ensure roles loaded
    _ = user.roles
    return user


def user_has_role(user: UserDB, role: str) -> bool:
    return any(r.name == role for r in user.roles)


def is_super_admin(user: UserDB) -> bool:
    """Convenience helper for checking super-admin access."""
    return user_has_role(user, "super_admin")


def require_roles(*roles: str) -> Callable[[UserDB], UserDB]:
    role_set = set(roles)

    def _dep(user: UserDB = Depends(get_current_user)) -> UserDB:
        if any(r.name in role_set for r in user.roles):
            return user
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")

    return _dep


def get_current_teacher(
    user: UserDB = Depends(require_roles("teacher")),
    db: Session = Depends(get_db),
) -> TeacherDB:
    teacher = db.query(TeacherDB).filter(TeacherDB.user_id == user.id).one_or_none()
    if not teacher:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Teacher profile not found")
    return teacher


def get_grading_system(
    grading_system: Optional[str] = Query(
        default=None,
        description="Optional grading system identifier (e.g., 'default_scale'). If omitted, server default is used.",
    )
) -> GradingSystem:
    raw = grading_system or getattr(settings, "default_grading_system", "default_scale")
    try:
        return GradingSystem(raw)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Unknown grading_system: {raw!r}")
