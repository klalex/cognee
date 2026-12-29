"""Structural error diagnostics shared by logs, tracing, and operation records.

Keep this module free of ORM and application imports. Logging starts before either.
"""

import re


def _database_error_summary(error: BaseException) -> str | None:
    # SQLAlchemy formats SQL and bound row values; driver errors can include
    # PostgreSQL DETAIL with the failing row too. Keep structural diagnostics,
    # never their text. Duck typing keeps this module free of database imports.
    original = getattr(error, "orig", None)
    is_statement_error = hasattr(error, "statement") and hasattr(error, "params")
    driver = original if isinstance(original, BaseException) else error
    sqlstate = getattr(driver, "sqlstate", None) or getattr(driver, "pgcode", None)
    if (
        not is_statement_error
        and not isinstance(sqlstate, str)
        and not hasattr(driver, "sqlite_errorcode")
    ):
        return None
    summary = type(error).__name__
    if driver is not error:
        summary += f" ({type(driver).__name__})"
    if isinstance(sqlstate, str) and re.fullmatch(r"[A-Z0-9]{5}", sqlstate):
        summary += f" SQLSTATE {sqlstate}"
    return summary


def _formatted_statement_summary(value: str) -> str | None:
    # Callers sometimes interpolate SQLAlchemy errors before passing them on.
    if "[parameters:" in value or "[SQL:" in value:
        return "Database statement error"
    return None


def sensitive_error_summary(error: object) -> str | None:
    """Suppress a whole traceback if any visible cause can include row or ontology data."""
    if isinstance(error, str):
        return _formatted_statement_summary(error)
    if not isinstance(error, BaseException):
        return None
    pending: list[object] = [error]
    fallback = None
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        summary = _database_error_summary(current)
        if summary:
            return summary
        if type(current).__module__.startswith("cognee.modules.ontology.exceptions"):
            return type(current).__name__
        # Prefer a typed cause with SQLSTATE if it is still available.
        for arg in current.args:
            if isinstance(arg, str) and not fallback:
                fallback = _formatted_statement_summary(arg)
            elif isinstance(arg, BaseException):
                pending.append(arg)
        # ExceptionGroup is built in only on Python 3.11+.
        nested = getattr(current, "exceptions", None)
        if isinstance(nested, tuple):
            pending.extend(nested)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        elif not current.__suppress_context__:
            pending.append(current.__context__)
    return fallback


def sanitize_sentry_event(event: dict, hint: dict) -> dict:
    """Replace sensitive error events before export, including frames and breadcrumbs."""
    info = hint.get("exc_info") or getattr(hint.get("log_record"), "exc_info", None)
    error = info[1] if info else None
    if summary := sensitive_error_summary(error):
        return {
            **{k: event[k] for k in ("event_id", "timestamp", "platform", "level") if k in event},
            "message": summary,
        }
    return event
