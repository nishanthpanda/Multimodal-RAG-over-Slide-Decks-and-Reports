"""Run locally: python -m app.create_token alice. Prints a token ONCE."""
import hashlib
import json
import secrets
import sys
from app.config import get_settings

def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m app.create_token USERNAME")
    cfg = get_settings()
    path = cfg.auth_tokens_file
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = json.loads(path.read_text()) if path.exists() else {}
    token = secrets.token_urlsafe(32)
    entries[sys.argv[1]] = hashlib.sha256(token.encode()).hexdigest()
    path.write_text(json.dumps(entries, indent=2))
    print("Copy this access token privately. Re-running for this user rotates it:")
    print(token)

if __name__ == "__main__":
    main()
