"""The router's answer to `device="auto"`: the device it picked and the comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import RouterError


# Below this expected success most shots carry an error.
LOW_SUCCESS = 0.5

_REASONS = {
    "price_limit_exceeded": "over max_usd",
    "observables_not_supported": "one measurement basis per job",
    "insufficient_balance": "not enough balance",
    "no_calibration": "no published error rates",
    "circuit_does_not_fit": "circuit does not fit",
    "circuit_invalid": "cannot run this circuit",
    "device_unavailable": "offline",
    "ibm_account_not_connected": "no IBM Quantum account connected",
}


@dataclass(frozen=True)
class Recommendation:
    """What the router compared for one circuit. `print()` shows it as a table.

    Attributes:
        device: The ID of the picked device.
        devices: Every compared device as the router sent it (`RecommendedDeviceOut`
            of the contract), the picked one first.
    """

    device: str
    devices: tuple[dict[str, Any], ...]

    @classmethod
    def from_answer(cls, answer: dict[str, Any]) -> Recommendation:
        """Read a RecommendOut.

        Raises:
            RouterError: `no_device` when no device can run the job, or
                `invalid_response`.
        """
        devices = answer.get("devices")
        picked = answer.get("recommended")
        if not isinstance(devices, list) or not all(isinstance(d, dict) for d in devices):
            raise RouterError(
                "invalid_response", "the router's comparison has no devices"
            )
        if picked is None:
            raise RouterError(
                "no_device",
                "no quantum computer can run this circuit now within max_usd:\n"
                + _table(devices),
                {"devices": devices},
            )
        if not devices or devices[0].get("device") != picked:
            raise RouterError(
                "invalid_response", "the router's comparison does not start with its pick"
            )
        return cls(picked, tuple(devices))

    @property
    def expected_success(self) -> float | None:
        """The chance that one shot finishes without an error on the picked device."""
        return self.devices[0].get("expected_success")

    def __str__(self) -> str:
        return _table(self.devices, picked=self.device)

    def summary(self) -> str:
        """The pick in words, for the cost warning."""
        best = self.devices[0]
        others = sum(d.get("skip_reason") is None for d in self.devices) - 1
        text = (
            f"device='auto' picked {best.get('name')} ({self.device}), compared with "
            f"{others} other device{'' if others == 1 else 's'} within max_usd"
        )
        success = self.expected_success
        if success is not None:
            text += f": {success:.0%} expected success per shot"
        text += "."
        if success is not None and success < LOW_SUCCESS:
            text += " Most shots will carry an error: use fewer two-qubit gates."
        if best.get("available_now") is False:
            text += " It is outside its availability window: the job waits in its queue."
        return text


def _table(devices, picked: str | None = None) -> str:
    rows = []
    for entry in devices:
        micro, success = entry.get("estimate_usd_micro"), entry.get("expected_success")
        reason = entry.get("skip_reason")
        if entry.get("device") == picked:
            note = "<- picked"
        elif reason:
            note = _REASONS.get(reason, str(reason).replace("_", " "))
        else:
            note = "closed now" if entry.get("available_now") is False else ""
        rows.append(
            (
                str(entry.get("name")),
                "-" if micro is None else f"${micro / 1_000_000:.2f}",
                "-" if success is None else f"{success:.1%}",
                note,
            )
        )
    rows.insert(0, ("device", "per job", "expected success", ""))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    return "\n".join(
        f"{name:<{widths[0]}}  {price:>{widths[1]}}  {success:>{widths[2]}}  {note}".rstrip()
        for name, price, success, note in rows
    )
