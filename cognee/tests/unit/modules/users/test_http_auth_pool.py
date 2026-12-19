"""HTTP authentication must work even when the pool has only one connection."""

from importlib import import_module
from types import SimpleNamespace

import pytest
from fastapi import Depends, FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool

from cognee.modules.users.authentication.get_api_auth_backend import get_api_auth_backend
from cognee.modules.users.authentication.get_client_auth_backend import get_client_auth_backend
from cognee.modules.users.methods.get_authenticated_user import get_authenticated_user
from cognee.modules.users.models import Role, Tenant, User, UserRole, UserTenant
from cognee.modules.users.models.Principal import Principal


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["bearer", "cookie"])
async def test_jwt_releases_connection_before_user_reload(tmp_path, monkeypatch, transport):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'users.db'}",
        poolclass=AsyncAdaptedQueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.5,
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    db = SimpleNamespace(get_async_session=sessions)
    for module in ("get_user_db", "methods.get_user"):
        target = import_module(f"cognee.modules.users.{module}")
        monkeypatch.setattr(target, "get_relational_engine", lambda: db)

    try:
        async with engine.begin() as conn:
            for model in (Principal, Tenant, Role, User, UserRole, UserTenant):
                await conn.run_sync(model.__table__.create)
        async with sessions() as session:
            user = User(email="test@example.org", hashed_password="test-hash")
            session.add(user)
            await session.commit()

        app = FastAPI()

        @app.get("/")
        async def inspect_user(current: User = Depends(get_authenticated_user)):
            assert engine.pool.checkedout() == 0
            return [str(current.id), current.tenants, current.roles]

        async with AsyncClient(transport=ASGITransport(app=app), base_url="https://test") as client:
            if transport == "cookie":
                backend = get_client_auth_backend()
                token = await backend.get_strategy().write_token(user)
                client.cookies.set(backend.transport.cookie_name, token)
            else:
                token = await get_api_auth_backend().get_strategy().write_token(user)
                client.headers["Authorization"] = f"Bearer {token}"
            response = await client.get("/")
            assert response.status_code == 200
            assert response.json() == [str(user.id), [], []]
    finally:
        await engine.dispose()
