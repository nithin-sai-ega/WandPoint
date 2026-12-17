"""Local certificate authority for iOS Safari secure-context requirements.

iOS only exposes DeviceMotion/DeviceOrientation permission prompts on secure
origins, and WebSockets from an HTTPS page must be WSS. We create a private CA
once (the user installs and trusts it on the iPhone a single time) and issue a
short-lived server certificate whose SANs cover every LAN IP of this PC. The
leaf is re-issued automatically when the LAN IP changes.

Leaf certificates follow Apple's TLS requirements: ECDSA P-256, SHA-256,
subjectAltName present, serverAuth EKU, validity <= 397 days.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import ssl
from dataclasses import dataclass
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

log = logging.getLogger(__name__)

CA_NAME = "WandPoint Local CA"
LEAF_DAYS = 397


@dataclass(frozen=True)
class CertPaths:
    root: Path

    @property
    def ca_key(self) -> Path:
        return self.root / "ca.key"

    @property
    def ca_cert(self) -> Path:
        return self.root / "ca.crt"

    @property
    def ca_der(self) -> Path:
        return self.root / "WandPoint-CA.cer"

    @property
    def leaf_key(self) -> Path:
        return self.root / "server.key"

    @property
    def leaf_cert(self) -> Path:
        return self.root / "server.crt"


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _write_key(path: Path, key: ec.EllipticCurvePrivateKey) -> None:
    path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )


def _load_key(path: Path) -> ec.EllipticCurvePrivateKey:
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    assert isinstance(key, ec.EllipticCurvePrivateKey)
    return key


def ensure_ca(paths: CertPaths) -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate]:
    paths.root.mkdir(parents=True, exist_ok=True)
    if paths.ca_key.exists() and paths.ca_cert.exists():
        cert = x509.load_pem_x509_certificate(paths.ca_cert.read_bytes())
        if cert.not_valid_after_utc > _now() + dt.timedelta(days=30):
            if not paths.ca_der.exists():
                paths.ca_der.write_bytes(cert.public_bytes(serialization.Encoding.DER))
            return _load_key(paths.ca_key), cert
        log.warning("local CA expires soon; generating a new one (re-install it on the iPhone)")

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, CA_NAME),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "WandPoint (local development)"),
    ])
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False,
                key_encipherment=False, data_encipherment=False, key_agreement=False,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    _write_key(paths.ca_key, key)
    paths.ca_cert.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    paths.ca_der.write_bytes(cert.public_bytes(serialization.Encoding.DER))
    log.info("generated local CA at %s", paths.ca_cert)
    return key, cert


def _leaf_matches(cert: x509.Certificate, ips: list[str], dns: list[str], ca: x509.Certificate) -> bool:
    if cert.issuer != ca.subject:
        return False
    if cert.not_valid_after_utc < _now() + dt.timedelta(days=14):
        return False
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return False
    have_ips = {str(i) for i in san.get_values_for_type(x509.IPAddress)}
    have_dns = set(san.get_values_for_type(x509.DNSName))
    return set(ips) <= have_ips and set(dns) <= have_dns


def ensure_server_cert(paths: CertPaths, ips: list[str], dns_names: list[str]) -> bool:
    """Make sure a valid leaf exists for these names. Returns True if (re)issued."""
    ca_key, ca_cert = ensure_ca(paths)
    ips = sorted(set(ips) | {"127.0.0.1"})
    dns_names = sorted(set(dns_names) | {"localhost"})
    if paths.leaf_cert.exists() and paths.leaf_key.exists():
        existing = x509.load_pem_x509_certificate(paths.leaf_cert.read_bytes())
        if _leaf_matches(existing, ips, dns_names, ca_cert):
            return False

    key = ec.generate_private_key(ec.SECP256R1())
    now = _now()
    san = x509.SubjectAlternativeName(
        [x509.DNSName(d) for d in dns_names] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    )
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, ips[0] if ips else "localhost")]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=LEAF_DAYS))
        .add_extension(san, critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, key_encipherment=False, content_commitment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=False, crl_sign=False,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    _write_key(paths.leaf_key, key)
    paths.leaf_cert.write_bytes(
        cert.public_bytes(serialization.Encoding.PEM) + ca_cert.public_bytes(serialization.Encoding.PEM)
    )
    log.info("issued server certificate for %s", ", ".join(ips + dns_names))
    return True


def server_ssl_context(paths: CertPaths) -> ssl.SSLContext:
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(paths.leaf_cert, paths.leaf_key)
    return ctx


def client_ssl_context(paths: CertPaths) -> ssl.SSLContext:
    """SSL context that trusts only our CA (used by tests and the phone simulator)."""
    ctx = ssl.create_default_context(cafile=str(paths.ca_cert))
    return ctx
