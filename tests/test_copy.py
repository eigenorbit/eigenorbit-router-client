"""A compiled router circuit can be copied and pickled.

`copy.deepcopy` of a model holding a router layer used to fail with "cannot
pickle '_thread.RLock' object": the copy reached the lock of
`RouterHttpClient` and its open httpx clients, whose cookie jars hold a lock.
eigenkit copies the model it is given in `GenericRegressor.fit` and `.load`,
so such a model could be neither trained through it nor loaded.

The copy must not share the original's httpx clients or lock, must still
authenticate (deepcopy keeps the key, as for `RouterConfig` itself), and must
still run. Pickle must keep dropping the key.
"""

import copy
import pickle
import warnings

import numpy as np
from eigenkit import Circuit
from eigenkit.core.blocks import AngleEncoding, BasicVariational, assemble
from eigenkit.core.ir import InputRef, WeightRef
from eigenkit.core.observables import all_z
from eigenkit.photonics.ir import (
    BeamSplitter,
    Permutation,
    PhaseShifter,
    PhotonicCircuitSpec,
)

from eigenorbit_router_client import RouterConfig, RouterPhotonicBackend
from eigenorbit_router_client._client import RouterHttpClient
from fake_router import VALID_KEY


SPEC = assemble([AngleEncoding(in_features=2), BasicVariational(depth=1)])
OBSERVABLES = all_z(2)
BASE_URL = "https://router.test"
PHOTONIC_SPEC = PhotonicCircuitSpec(
    n_modes=4,
    n_weights=1,
    n_inputs=1,
    components=(
        PhaseShifter(1, InputRef(0)),
        BeamSplitter((0, 1), WeightRef(0)),
        Permutation((1, 0, 2, 3)),
    ),
    input_state=(1, 0, 1, 0),
)


def _config() -> RouterConfig:
    return RouterConfig(device="braket/sv1", api_key=VALID_KEY, base_url=BASE_URL)


def _photonic_config() -> RouterConfig:
    return RouterConfig(
        "quandela/sim_slos", shots=537, api_key=VALID_KEY, base_url=BASE_URL
    )


def _circuit():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Circuit(SPEC, OBSERVABLES, provider=_config())


def _params():
    rng = np.random.default_rng(3)
    return rng.uniform(-np.pi, np.pi, SPEC.n_weights), rng.uniform(0, np.pi, SPEC.n_inputs)


def test_http_client_deepcopy_gets_its_own_clients_and_lock(fake_router):
    http = RouterHttpClient(_config())
    http._client_for(BASE_URL)  # open one httpx client, as a request would

    twin = copy.deepcopy(http)

    assert twin is not http
    assert twin._clients == {}
    assert twin._lock is not http._lock
    assert twin._config.api_key == VALID_KEY
    assert http._clients  # the original keeps its open client
    http.close()


def test_compiled_router_circuit_deepcopies_and_still_runs(fake_router):
    circuit = _circuit()
    compiled = circuit.compiled
    weights, inputs = _params()
    want = circuit(weights, inputs)

    twin = copy.deepcopy(compiled)

    assert twin._http is not compiled._http
    circuit.compiled = twin  # run the copy through the kit's own call path
    got = circuit(weights, inputs)
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12)
    # The copy authenticated with the key it kept.
    submits = [r for r in fake_router.requests if r.method == "POST" and r.url.path == "/v1/jobs"]
    assert submits[-1].headers["Authorization"] == f"Bearer {VALID_KEY}"


def test_a_kit_circuit_on_the_router_deepcopies_and_still_runs(fake_router):
    # The whole kit circuit, as a model holding a router layer copies it; this
    # must work whether or not the installed eigenkit handles such handles.
    circuit = _circuit()
    weights, inputs = _params()
    want = circuit(weights, inputs)

    twin = copy.deepcopy(circuit)

    assert twin.compiled is not circuit.compiled
    np.testing.assert_allclose(twin(weights, inputs), want, rtol=0.0, atol=1e-12)


def test_compiled_photonic_circuit_deepcopies_and_still_runs(fake_router):
    compiled = RouterPhotonicBackend(_photonic_config()).compile(PHOTONIC_SPEC)
    want = compiled.run(np.array([0.3]), np.array([0.276]))

    twin = copy.deepcopy(compiled)

    assert twin._http is not compiled._http
    assert twin.run(np.array([0.3]), np.array([0.276])) == want


def test_pickled_compiled_circuits_drop_the_key(fake_router):
    qubit = _circuit().compiled
    photonic = RouterPhotonicBackend(_photonic_config()).compile(PHOTONIC_SPEC)

    for compiled in (qubit, photonic):
        data = pickle.dumps(compiled)
        assert VALID_KEY.encode() not in data
        assert b"eo_test_" not in data and b"eo_live_" not in data
        assert pickle.loads(data)._http._config.api_key is None


def test_pickled_http_client_drops_the_key():
    data = pickle.dumps(RouterHttpClient(_config()))

    assert VALID_KEY.encode() not in data
    restored = pickle.loads(data)
    assert restored._config.api_key is None
    assert restored._config.device == "braket/sv1"
    assert restored._clients == {}
