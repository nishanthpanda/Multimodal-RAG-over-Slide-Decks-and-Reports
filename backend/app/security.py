import hashlib
import hmac
import json
import time
from functools import lru_cache

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from app.config import get_settings
from app.db import consume

bearer = HTTPBearer(auto_error=False)

@lru_cache
def jwks(url):
    import jwt
    return jwt.PyJWKClient(url, timeout=5)

def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    if not credentials:
        raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
    cfg = get_settings()
    token = credentials.credentials
    if cfg.auth_mode == "local":
        try:
            entries = json.loads(cfg.auth_tokens_file.read_text())
        except (OSError, ValueError):
            raise HTTPException(503, "Authentication has not been configured") from None
        digest = hashlib.sha256(token.encode()).hexdigest()
        subject = next((name for name, stored in entries.items() if hmac.compare_digest(digest, stored)), None)
        issuer = "local"
    else:
        import jwt
        try:
            key = jwks(cfg.oidc_jwks_url).get_signing_key_from_jwt(token).key
            claims = jwt.decode(token, key, algorithms=["RS256"], issuer=cfg.oidc_issuer,
                audience=cfg.oidc_audience, options={"require": ["exp", "iat", "sub", "iss", "aud"]})
            subject, issuer = claims["sub"], claims["iss"]
        except Exception:
            raise HTTPException(401, "Invalid or expired access token") from None
    if not subject:
        raise HTTPException(401, "Invalid access token")
    # Never store raw tokens. Tenant/user scope comes only from verified identity.
    owner = hashlib.sha256(f"{issuer}:{subject}".encode()).hexdigest()
    if not consume(f"request:{owner}:{int(time.time() // 60)}", cfg.requests_per_minute):
        raise HTTPException(429, "Request limit reached", headers={"Retry-After": "60"})
    return owner
