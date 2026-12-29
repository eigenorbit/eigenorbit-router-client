"""`RouterConfig(device="auto")`: the router names the device, the client runs on it.

The pick happens once, when the circuit is built, and never without a price limit.
"""

import copy
import json
import pickle
import warnings

import numpy as np
import pytest
from eigenkit import Circuit, CostWarning
from eigenkit.core.ir import CircuitSpec, Gate
from eigenkit.core.observables import all_z

from eigenorbit_router_client import RouterConfig, RouterError
from fake_router import VALID_KEY


SPEC = CircuitSpec(
    n_qubits=2, n_weights=0, n_inputs=0, gates=(Gate("H", (0,)), Gate("CNOT", (0, 1)))
)
NOTHING = np.zeros(0)
FORTE = "braket/ionq_forte"


def entry(device, name, micro, success, skip=None, open_now=True) -> dict:
    return {
        "device": device,
        "name": name,
        "estimate_usd_micro": micro,
        "expected_success": success,
        "calibrated_at": None if success is None else "2026-12-29T05:12:40Z",
        "available_now": open_now,
        "skip_reason": skip,
    }


COMPARED = {
    "recommended": FORTE,
    "devices": [
        entry(FORTE, "IonQ Forte", 90_000, 0.971),
        entry("ibm/ibm_fez", "IBM Fez", 0, 0.94),
        entry("braket/iqm_garnet", "IQM Garnet", 9_000_000, None, "over_budget"),
    ],
}


def config(**overrides) -> RouterConfig:
    settings = {
        "device": "auto",
        "shots": 100,
        "max_usd": 5,
        "api_key": VALID_KEY,
        "base_url": "https://router.test",
    }
    return RouterConfig(**(settings | overrides))


def build(**overrides):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        circuit = Circuit(SPEC, all_z(2), provider=config(**overrides))
    [warning] = [w for w in caught if issubclass(w.category, CostWarning)]
    return circuit, str(warning.message)


def bodies(router, path):
    return [json.loads(r.content) for r in router.requests if r.url.path == path]


def test_the_circuit_runs_on_the_device_the_router_picked(fake_router):
    fake_router.recommendation = COMPARED
    circuit, message = build()
    circuit(NOTHING, NOTHING)
    circuit(NOTHING, NOTHING)

    [asked] = bodies(fake_router, "/v1/jobs/recommend")
    assert "device" not in asked and "ibm_options" not in asked
    assert asked["max_usd_micro"] == 5_000_000
    assert asked["shots"] == 100
    [priced] = bodies(fake_router, "/v1/jobs/estimate")
    ran = bodies(fake_router, "/v1/jobs")
    assert priced["device"] == FORTE
    assert [job["device"] for job in ran] == [FORTE, FORTE]
    assert circuit.dry_run_info()["backend_name"] == FORTE
    assert "picked IonQ Forte (braket/ionq_forte)" in message
    assert "97% expected success" in message and "$0.09" in message


def test_the_comparison_prints_as_a_table(fake_router):
    fake_router.recommendation = COMPARED
    circuit, _ = build()

    assert str(circuit.compiled.recommendation).splitlines() == [
        "device      per job  expected success",
        "IonQ Forte    $0.09             97.1%  <- picked",
        "IBM Fez       $0.00             94.0%",
        "IQM Garnet    $9.00                 -  over max_usd",
    ]


def test_no_device_is_an_error_that_says_why(fake_router):
    fake_router.recommendation = {
        "recommended": None,
        "devices": [entry(FORTE, "IonQ Forte", 90_000_000, None, "over_budget")],
    }
    with pytest.raises(
        RouterError, match="IonQ Forte +\\$90.00 +- +over max_usd"
    ) as caught:
        build()
    assert caught.value.code == "no_device"
    assert caught.value.details["devices"][0]["skip_reason"] == "over_budget"


def test_the_warning_tells_when_the_result_would_be_noise_or_late(fake_router):
    noisy = entry(FORTE, "IonQ Forte", 90_000, 0.12, open_now=False)
    fake_router.recommendation = {"recommended": FORTE, "devices": [noisy]}
    _, message = build()
    assert "Most shots will carry an error" in message
    assert "waits in its queue" in message


def test_a_router_without_the_route_says_so(fake_router):
    with pytest.raises(RouterError, match="does not support device='auto'"):
        build()


def test_an_unreachable_router_cannot_pick(fake_router, monkeypatch):
    monkeypatch.setattr(fake_router, "handle", None)
    config_without_key = config(api_key=None)
    with pytest.raises(RouterError) as caught:
        Circuit(SPEC, all_z(2), provider=config_without_key)
    assert caught.value.code == "unauthenticated"


def test_a_copy_keeps_the_picked_device(fake_router):
    fake_router.recommendation = COMPARED
    compiled = build()[0].compiled
    for twin in (copy.deepcopy(compiled), pickle.loads(pickle.dumps(compiled))):
        assert twin.recommendation == compiled.recommendation
        assert twin.build_request("run", NOTHING, NOTHING)["device"] == FORTE
    assert len(bodies(fake_router, "/v1/jobs/recommend")) == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"max_usd": None}, "needs max_usd"),
        ({"shots": 0}, "shots >= 1"),
        ({"max_usd": -1}, "max_usd must be"),
        ({"max_usd": float("nan")}, "max_usd must be"),
        ({"max_usd": True}, "max_usd must be"),
        ({"primitive_options": {"twirling": {}}}, "takes none"),
    ],
)
def test_auto_refuses_a_config_it_cannot_honour(change, message):
    with pytest.raises(ValueError, match=message):
        config(**change)


def test_max_usd_also_limits_a_named_device(fake_router):
    build(device="braket/sv1", max_usd=0.09)
    with pytest.raises(
        RouterError, match=r"costs \$0.09, more than max_usd=0.0899"
    ) as caught:
        build(device="braket/sv1", max_usd=0.0899)
    assert caught.value.code == "over_max_usd"


def test_a_limit_that_cannot_be_checked_is_not_ignored(fake_router):
    """Without a limit a failed estimate still compiles; with one it must not."""
    with pytest.raises(RouterError) as caught:
        Circuit(SPEC, all_z(2), provider=config(device="braket/sv1", api_key=None))
    assert caught.value.code == "unauthenticated"
