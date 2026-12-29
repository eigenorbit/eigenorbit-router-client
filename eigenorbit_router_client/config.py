"""`RouterConfig`: run eigenkit circuits through EigenOrbit Router."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from eigenkit.core.secret_fields import SecretFieldsMixin

from .errors import RouterError


if TYPE_CHECKING:
    from .backend import RouterBackend


DEFAULT_BASE_URL = "https://router.eigenorbit.com"
API_KEY_ENV = "EIGENORBIT_ROUTER_API_KEY"
BASE_URL_ENV = "EIGENORBIT_ROUTER_URL"

# `device` that lets the router pick the QPU for each circuit.
AUTO = "auto"

# Every other device is treated as a QPU (no gradients).
_SIMULATORS = frozenset({"braket/sv1", "braket/dm1"})

_DEVICE_PATTERN = r"[a-z0-9]+/[a-z0-9_-]+"
_DEVICE_MAX_LENGTH = 64

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class RouterConfig(SecretFieldsMixin):
    """Router device and connection settings; pass as `provider=`.

    For a `quandela/` device the config goes to `RouterPhotonicBackend` instead,
    and `shots` must be 1 or more.

    Attributes:
        device: Router device ID `<vendor>/<device>`, e.g. `"braket/sv1"`, or
            `"auto"`: the router then compares every quantum computer for the
            circuit when it is built, and picks the one most likely to succeed
            within `max_usd`. `RouterCompiled.recommendation` shows the comparison.
        shots: 0 asks a simulator for exact results; a positive int samples.
        max_usd: The most one job may cost, in US dollars; None sets no limit.
            Required for `device="auto"`. Checked when the circuit is built and
            again by the router on every submit, for one job: each row of a 2-D
            batch is a job of its own. Not for the simulators, which are billed
            for the time they ran.
        api_key: EigenOrbit API key; None reads `EIGENORBIT_ROUTER_API_KEY`.
            Never saved, pickled or shown in `repr`.
        base_url: Router URL; None reads `EIGENORBIT_ROUTER_URL`, then the default.
        poll_timeout_seconds: How long a blocking call waits for its job.
        max_concurrent_submits: How many jobs a batch submits at once.
        request_timeout_seconds: Timeout of each HTTP request.
        primitive_options: Qiskit Runtime primitive options for an IBM device,
            the same field as eigenkit's `QiskitRuntimeConfig.primitive_options`,
            for example `{"dynamical_decoupling": {"enable": True}}`. Sent to the
            router as the job's `ibm_options`, which accepts `dynamical_decoupling`
            (`enable`, `sequence_type`) and `twirling` (`enable_gates`,
            `enable_measure`, `num_randomizations`, `shots_per_randomization`)
            and checks them itself. With twirling, `num_randomizations *
            shots_per_randomization` must equal `shots`. The default, `{}`,
            sends nothing. Only for `ibm/` devices.
    """

    device: str
    _: KW_ONLY
    shots: int = 0
    max_usd: float | None = None
    api_key: str | None = field(default=None, repr=False, metadata={"secret": True})
    base_url: str | None = None
    poll_timeout_seconds: int = 3600
    max_concurrent_submits: int = 4
    request_timeout_seconds: float = 30.0
    primitive_options: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.device != AUTO:
            _check_device(self.device)
        if not _is_int(self.shots) or self.shots < 0:
            raise ValueError(f"shots must be an int >= 0, got {self.shots!r}")
        if self.max_usd is not None and not (
            _is_number(self.max_usd) and math.isfinite(self.max_usd) and self.max_usd >= 0
        ):
            raise ValueError(
                f"max_usd must be a number of dollars >= 0 or None, got {self.max_usd!r}"
            )
        if self.max_usd is not None and self.device in _SIMULATORS:
            raise ValueError(
                f"max_usd cannot be kept on {self.device}: a simulator is billed for the "
                f"time it ran. Leave max_usd out, or name a quantum computer"
            )
        if self.device == AUTO:
            if self.max_usd is None:
                raise ValueError(
                    "device='auto' needs max_usd, the most one job may cost in US "
                    "dollars, for example RouterConfig(device='auto', shots=1000, "
                    "max_usd=5)"
                )
            if self.shots < 1:
                raise ValueError(
                    "device='auto' picks a quantum computer, which needs shots >= 1"
                )
        if not _is_number(self.poll_timeout_seconds) or self.poll_timeout_seconds <= 0:
            raise ValueError(
                f"poll_timeout_seconds must be a number > 0, "
                f"got {self.poll_timeout_seconds!r}"
            )
        if not _is_int(self.max_concurrent_submits) or self.max_concurrent_submits < 1:
            raise ValueError(
                f"max_concurrent_submits must be an int >= 1, "
                f"got {self.max_concurrent_submits!r}"
            )
        if (
            not _is_number(self.request_timeout_seconds)
            or self.request_timeout_seconds <= 0
        ):
            raise ValueError(
                f"request_timeout_seconds must be a number > 0, "
                f"got {self.request_timeout_seconds!r}"
            )
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("api_key must be a str or None")
        if self.base_url is not None:
            _check_base_url(self.base_url, source="base_url")
        ibm_options(self)

    def make_backend(self) -> RouterBackend:
        """Build the backend; called by the kit's provider layer."""
        from .backend import RouterBackend

        return RouterBackend(config=self)

    @property
    def vendor(self) -> str:
        """The vendor part of `device`, e.g. `"braket"`; `"auto"` before a pick."""
        return self.device.split("/", 1)[0]

    @property
    def max_usd_micro(self) -> int | None:
        """`max_usd` in the router's integer micro-USD, rounded down."""
        if self.max_usd is None:
            return None
        # The decimal the user wrote, exactly: never rounded up past it.
        return math.floor(Fraction(str(self.max_usd)) * 1_000_000)

    @property
    def is_qpu(self) -> bool:
        """False for the Braket simulators SV1 and DM1, True otherwise."""
        return self.device not in _SIMULATORS

    @property
    def is_photonic(self) -> bool:
        """True for the Quandela photonic devices (limited preview)."""
        return self.vendor == "quandela"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _check_device(device: object) -> None:
    if (
        not isinstance(device, str)
        or len(device) > _DEVICE_MAX_LENGTH
        or re.fullmatch(_DEVICE_PATTERN, device) is None
    ):
        raise ValueError(
            f"device must be 'auto' or '<vendor>/<device>' in ASCII lower case (letters, "
            f"digits, '_' and '-' after the '/'), at most {_DEVICE_MAX_LENGTH} "
            f"characters, for example 'braket/sv1'; got {device!r}"
        )


def _plain(value: Any) -> Any:
    """`value` with every mapping in it copied to a dict, so it encodes as JSON."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return value


def ibm_options(config: RouterConfig) -> dict[str, Any] | None:
    """The job request's `ibm_options` from `config.primitive_options`, or None
    when it is empty. The router checks the option names and values.

    Raises:
        TypeError: `primitive_options` is not a mapping.
        ValueError: `primitive_options` is set for a device that is not `ibm/`.
    """
    options = config.primitive_options
    if not isinstance(options, Mapping):
        raise TypeError(
            "primitive_options must be a mapping of Qiskit Runtime options, "
            f"got {type(options).__name__}"
        )
    if not options:
        return None
    if config.vendor != "ibm":
        raise ValueError(
            f"primitive_options are Qiskit Runtime options for IBM devices "
            f"(ibm/<backend>) only; {config.device} takes none"
        )
    return _plain(options)


def _check_base_url(url: object, *, source: str) -> str:
    """Return `url` without a trailing `/`; https only, except http to loopback."""
    if not isinstance(url, str):
        raise ValueError(f"{source} must be a str, got {type(url).__name__}")
    url = url.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        host = parts.hostname
    except ValueError:
        host = None
    if not host:
        raise ValueError(
            f"{source} must be an absolute https:// URL such as "
            f"'https://router.eigenorbit.com', got {url!r}"
        )
    if parts.scheme == "https":
        return url
    if parts.scheme == "http" and host in _LOOPBACK_HOSTS:
        return url
    raise ValueError(
        f"{source} must use https:// (plain http:// is allowed only for "
        f"localhost, 127.0.0.1 and ::1, so the API key never travels in clear "
        f"text), got {url!r}"
    )


def resolve_api_key(config: RouterConfig) -> str:
    """Return the API key: `config.api_key`, else `EIGENORBIT_ROUTER_API_KEY`.

    Raises:
        RouterError: `unauthenticated` when no key is set.
    """
    key = config.api_key if config.api_key is not None else os.environ.get(API_KEY_ENV)
    key = (key or "").strip()
    if not key:
        raise RouterError(
            "unauthenticated",
            "No EigenOrbit API key: set EIGENORBIT_ROUTER_API_KEY or pass "
            "RouterConfig(api_key=...)",
            http_status=None,
        )
    return key


def resolve_base_url(config: RouterConfig) -> str:
    """Return the base URL: `config.base_url`, the env variable, then the default.

    Raises:
        ValueError: The URL is not https:// (http:// is allowed only for loopback).
    """
    if config.base_url is not None:
        return _check_base_url(config.base_url, source="base_url")
    env_url = (os.environ.get(BASE_URL_ENV) or "").strip()
    if env_url:
        return _check_base_url(env_url, source=BASE_URL_ENV)
    return DEFAULT_BASE_URL
