"""
Утилита подключения к ClickHouse для платформы OlistGuard.
"""

import os
from typing import Any
import clickhouse_connect


def get_clickhouse_client(
    host: str | None = None,
    port: int | None = None,
    username: str | None = None,
    password: str | None = None,
    database: str | None = None,
) -> Any:
    """
    Возвращает клиент clickhouse_connect с параметрами из окружения или по умолчанию.
    """
    ch_host = host or os.getenv("CLICKHOUSE_HOST", "localhost")
    ch_port = port or int(os.getenv("CLICKHOUSE_PORT", "8123"))
    ch_user = username or os.getenv("CLICKHOUSE_USER", "default")
    ch_password = password or os.getenv("CLICKHOUSE_PASSWORD", "")
    ch_database = database or os.getenv("CLICKHOUSE_DB", "olist_dwh")

    client = clickhouse_connect.get_client(
        host=ch_host,
        port=ch_port,
        username=ch_user,
        password=ch_password,
        database=ch_database,
    )
    return client
