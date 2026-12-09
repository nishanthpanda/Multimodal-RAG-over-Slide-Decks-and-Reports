import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from app.security import current_user

class OIDCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def validate(self, **overrides):
        cfg = SimpleNamespace(auth_mode="oidc", oidc_issuer="https://issuer.example", oidc_audience="rag", oidc_jwks_url="https://issuer.example/jwks", requests_per_minute=30)
        claims = {"iss": cfg.oidc_issuer, "aud": "rag", "sub": "alice", "iat": int(time.time()), "exp": int(time.time()) + 60}
        claims.update(overrides)
        token = jwt.encode(claims, self.key, algorithm="RS256")
        key_client = SimpleNamespace(get_signing_key_from_jwt=lambda _: SimpleNamespace(key=self.key.public_key()))
        with patch("app.security.get_settings", return_value=cfg), patch("app.security.jwks", return_value=key_client), patch("app.security.consume", return_value=True):
            return current_user(HTTPAuthorizationCredentials(scheme="Bearer", credentials=token))

    def test_valid_signed_token(self):
        self.assertEqual(len(self.validate()), 64)

    def test_expired_token(self):
        with self.assertRaises(HTTPException) as caught:
            self.validate(exp=int(time.time()) - 10)
        self.assertEqual(caught.exception.status_code, 401)

    def test_wrong_audience(self):
        with self.assertRaises(HTTPException):
            self.validate(aud="other-api")

    def test_wrong_issuer(self):
        with self.assertRaises(HTTPException):
            self.validate(iss="https://attacker.example")
