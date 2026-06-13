"""
comm/auth.py
============
Shared-secret 认证模块。

PC 和 Pi 之间通过 X-Pet-Secret 请求头互相验证。
所有 HTTP 端点（pc/server.py、pi/server.py）都必须校验此 header。

配置：
    在 .env 中设置 PET_SECRET=你的密钥
    PC 和 Pi 必须使用相同的密钥。
"""

import os
import logging
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

PET_SECRET = os.getenv("PET_SECRET", "desktop-pet-dev-secret-2026")
SECRET_HEADER = "X-Pet-Secret"


def get_secret_headers() -> dict[str, str]:
    """返回包含 secret 的请求头（发送端用）。"""
    return {SECRET_HEADER: PET_SECRET}


def verify_secret(header_value: str | None) -> bool:
    """校验请求头中的 secret 是否匹配（接收端用）。"""
    if not header_value:
        return False
    return header_value == PET_SECRET
