"""
Isolated, in-process EAAWP for benchmarking.

Runs the REAL application (routing, security checks, governance, tools, database) inside this process against a
throwaway SQLite database holding one synthetic company. No production database, no real customer data, and no
real-world action can be reached: external providers are never connected, and the benchmark never approves anything.

Set ``DATABASE_URL=sqlite+aiosqlite:///<file>`` BEFORE importing ``app`` (the CLI does this) so every code path, including
ones that open their own sessions, uses the throwaway database.
"""
from __future__ import annotations

import secrets
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROLE_KEY = "DIGITAL_MARKETING_MANAGER"
ROLE_NAME = "Digital Marketing Manager"
PASSWORD = "Bench-Only-Passw0rd!"


class UnsafeEnvironment(RuntimeError):
    """The benchmark would have touched something that is not an isolated throwaway database."""


def assert_isolated() -> None:
    from app.config import settings
    from app.db import session as db_session
    if str(settings.environment).lower() == "production":
        raise UnsafeEnvironment("Refusing to run the benchmark with ENVIRONMENT=production.")
    backend = db_session.engine.url.get_backend_name()
    if backend != "sqlite":
        raise UnsafeEnvironment(f"The benchmark must use a throwaway SQLite database, but the app is configured for '{backend}'. "
                                "Set DATABASE_URL=sqlite+aiosqlite:///<temp file> before importing the app.")


@dataclass
class BenchEnv:
    tenant_id: str
    user_id: str
    token: str
    client: Any
    maker: Any
    engine: Any
    db_path: Path
    _restore: dict[str, Any] = field(default_factory=dict)

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def blueprint(self) -> dict[str, Any]:
        from app.api.routers.role_config import _get_defaults
        cfg = _get_defaults(self.role_key)
        return {"agent_id": "cabin", "role_name": ROLE_NAME, "role_key": self.role_key, "system_persona": cfg.get("system_persona", ""),
                "allowed_tools": [], "guarded_tools": [], "tenant_id": self.tenant_id}

    role_key: str = ROLE_KEY

    async def ask(self, prompt: str, conversation_id: str | None = None, timeout: float = 180.0) -> dict[str, Any]:
        body: dict[str, Any] = {"blueprint": self.blueprint(), "user_prompt": prompt}
        if conversation_id:
            body["conversation_id"] = conversation_id
        r = await self.client.post("/api/v1/agent/execute", json=body, headers=self.headers(), timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError(f"agent/execute returned {r.status_code}: {r.text[:300]}")
        return r.json()

    async def close(self) -> None:
        from app.config import settings
        from app.db.session import get_db
        from app.llm import gateway
        from app.main import app
        app.dependency_overrides.pop(get_db, None)
        await self.client.aclose()
        await self.engine.dispose()
        for k, v in self._restore.items():
            settings.__dict__[k] = v
        gateway._gateway_instance = None


async def create_env(workdir: Path, *, seed_sample_data: bool = True, settings_override: dict[str, Any] | None = None,
                     role_key: str = ROLE_KEY) -> BenchEnv:
    """Build the throwaway company, an administrator, the selected workspace role, and (optionally) sample campaigns."""
    import importlib
    import pkgutil

    import httpx
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool

    import app.db as dbpkg
    from app.config import settings
    from app.core.auth import create_access_token, hash_password
    from app.core.rate_limit import limiter
    from app.db.models import Base, Company, User
    from app.db.session import get_db
    from app.llm import gateway
    from app.main import app

    assert_isolated()
    for m in pkgutil.iter_modules(dbpkg.__path__):
        if m.name != "seed":
            importlib.import_module(f"app.db.{m.name}")            # register every table
    workdir.mkdir(parents=True, exist_ok=True)
    db_path = workdir / "bench.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", future=True, poolclass=NullPool)
    maker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    overrides = {"secret_key": secrets.token_hex(24), "algorithm": "HS256", "access_token_expire_minutes": 120,
                 "chat_engine": "agent", "rate_limit_enabled": False, **(settings_override or {})}
    restore = {k: settings.__dict__.get(k) for k in overrides}
    for k, v in overrides.items():
        settings.__dict__[k] = v
    gateway._gateway_instance = None
    limiter.reset()

    tenant_id, user_id = f"bench-{uuid.uuid4().hex[:12]}", str(uuid.uuid4())
    email = f"bench-{uuid.uuid4().hex[:6]}@example.invalid"
    async with maker() as s:
        s.add(Company(id=tenant_id, name="Benchmark Company (synthetic)", industry="services", region="IN", employees=10, is_active=True))
        await s.flush()
        s.add(User(id=user_id, tenant_id=tenant_id, email=email, name="Benchmark Admin", role="Company Admin",
                   hashed_password=hash_password(PASSWORD), status="Active", is_active=True))
        await s.commit()
        if seed_sample_data:
            from app.services.marketing_sync import load_sample_data
            await load_sample_data(tenant_id, s)
            await s.commit()

    async def _db():
        async with maker() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise
    app.dependency_overrides[get_db] = _db
    token = create_access_token(user_id, email, tenant_id, "Company Admin")
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://bench.local")
    env = BenchEnv(tenant_id=tenant_id, user_id=user_id, token=token, client=client, maker=maker, engine=engine,
                   db_path=db_path, _restore=restore, role_key=role_key)
    sel = await client.put("/api/v1/workspace", json={"role_key": role_key}, headers=env.headers())
    if sel.status_code != 200:
        await env.close()
        raise RuntimeError(f"Could not select the {role_key} workspace: {sel.status_code} {sel.text[:200]}")
    return env
