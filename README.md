# eigenorbit-router-client

**Run eigenkit circuits on real quantum hardware.**

eigenorbit-router-client lets [eigenkit](https://pypi.org/project/eigenkit/)
users run circuits on real quantum hardware through EigenOrbit Router, with one
EigenOrbit API key instead of separate vendor credentials.

You write the same eigenkit code as with your own vendor credentials and pass
`provider=RouterConfig(...)`. The router runs the circuit on an Amazon Braket
simulator or QPU, or on an IBM Quantum device. Photonic circuits run on Quandela
Cloud devices through `RouterPhotonicBackend` (see
[Photonic circuits on Quandela Cloud](#photonic-circuits-on-quandela-cloud)). Results have the same shape,
dtype and bit ordering as the same code on the vendor directly. Braket jobs
are billed to your prepaid EigenOrbit balance. IBM jobs run on your own IBM
Quantum account and carry no router charge.

## Install

```bash
pip install "eigenkit[router]"
```

The `router` extra of eigenkit installs this client. New router features ship
in the client, so upgrade it by name:

```bash
pip install -U eigenorbit-router-client
```

Upgrading eigenkit alone keeps an installed client that still satisfies the
`router` extra, because pip upgrades a dependency only when it has to.

## API key

1. Sign in to EigenOrbit Router at https://router.eigenorbit.com and accept
   the router terms.
2. Add funds on the Balance page if you run Braket jobs.
3. Create an API key on the Keys page. The key is shown once; copy it then.

```bash
export EIGENORBIT_ROUTER_API_KEY=eo_live_...
```

| Variable | Used when |
|----------|-----------|
| `EIGENORBIT_ROUTER_API_KEY` | `RouterConfig(api_key=...)` is None |
| `EIGENORBIT_ROUTER_URL` | `RouterConfig(base_url=...)` is None; unset means https://router.eigenorbit.com |

The router URL must be `https://` (plain `http://` only for localhost). The
key is never written to a pickle or a saved model, and never appears in `repr`.

## Quickstart

```python
import numpy as np
from eigenkit import Circuit
from eigenkit.core.blocks import (
    AngleEncoding, BasicVariational, assemble,
)
from eigenkit.core.observables import all_z
from eigenorbit_router_client import RouterConfig

spec = assemble([
    AngleEncoding(in_features=2),
    BasicVariational(depth=1),
])

# The API key is read from EIGENORBIT_ROUTER_API_KEY.
# On a real QPU: device="braket/iqm_garnet" (see Devices)
provider = RouterConfig(device="braket/sv1", shots=1000)
circuit = Circuit(spec, all_z(2), provider=provider)

weights = np.linspace(-0.9, 1.1, spec.n_weights)
inputs = np.array([0.2, 0.6])
values = circuit(weights, inputs)  # one router job
print(values)
```

`values` holds one expectation value per observable, as on any other eigenkit
provider. `sample(...)` and `probabilities(...)` work as well, and a 2-D batch
runs as one router job per row.

## Devices

A device ID is `<vendor>/<device>`, for example `braket/sv1`, `braket/dm1`,
`braket/iqm_garnet`, `ibm/ibm_fez` or `quandela/sim_slos`. The catalog at
https://router.eigenorbit.com/devices (no sign-in needed) lists every device
with its status, availability windows, shot ranges and price.

## Let the router pick the device

With `device="auto"` the router compares every quantum computer it reaches for
your circuit, and picks the one most likely to succeed within your price limit:

```python
provider = RouterConfig(device="auto", shots=1000, max_usd=5)
circuit = Circuit(spec, all_z(2), provider=provider)  # picks; runs nothing
print(circuit.compiled.recommendation)
```

```
device                   per job  expected success
IQM Emerald                $2.28             94.5%  <- picked
IQM Garnet                 $2.10             89.8%
IonQ Forte Enterprise-1   $96.36                 -  over max_usd
```

`max_usd` is required and limits one job. Expected success is the estimated
chance that one shot has no error, from the error rates the vendors publish.
Use it to compare devices, not as a promise. When no device fits, building the
circuit raises `RouterError` with the code `no_device` and the same table.
How the router chooses: https://router.eigenorbit.com/docs/auto

`max_usd` also works with a named quantum computer: a circuit whose job would
cost more raises `price_limit_exceeded`. Every job carries the limit, and the
router checks it again when the job arrives.

## Cost

Building a circuit asks the router for an estimate and shows one
`CostWarning` with the price of a job: the vendor's cost plus the EigenOrbit
fee. `circuit.dry_run_info()` returns the same estimate without sending
anything. Every job holds its estimate on your balance first, so the router
never runs a job your balance cannot cover. Each row of a batch and each
parameter-shift gradient evaluation is a separate paid job.

## New router terms

When a new version of the EigenOrbit Router terms is published, your scripts
keep running until the date it takes effect. Until you accept it, a submit and
an estimate show a `TermsWarning` with the version, the address where you
accept it and that date. Python shows it once per calling line, so a loop of
jobs prints it once, and it never fails the call:

```
TermsWarning: Accept the EigenOrbit Router terms 2026-11-20 at
https://router.eigenorbit.com/ before 2026-11-27 (UTC). From that date this
account cannot run new jobs until you accept them.
```

Accept the terms in the web app and the warning stops. From the date on, a
job from an account that has not accepted them fails with `RouterError` code
`terms_not_accepted`.

## Jobs

Every call blocks until its job finishes. To come back to a job later:

```python
handle = circuit.submit(weights, inputs)
print(handle.job_id(), handle.status())
values = handle.result()
```

`handle.cancel()` asks the router to cancel the job. A job still queued at
the router is cancelled at once; a job at the vendor ends the way the vendor
decides. The job ID is also on the router web app's Jobs page.

## Errors

Every router failure raises `eigenorbit_router_client.RouterError` with
`code`, `message`, `details` and `http_status`. Branch on `code`, never on the
message. The most common codes:

| Code | What to do |
|------|------------|
| `unauthenticated` | Check `EIGENORBIT_ROUTER_API_KEY`. |
| `terms_not_accepted` | Accept the current terms at `details["accept_url"]`. |
| `insufficient_balance` | Add funds on the Balance page. |
| `device_unavailable` | The device is offline; pick another or retry later. |
| `shots_invalid` | Use shots within `details["min_shots"]..details["max_shots"]`. |
| `router_unreachable` | No answer after the retries; see below. |

The client retries 502, 503, 504 and dropped connections with the same
`Idempotency-Key`, so a retry never creates a second job. If every attempt
loses its answer, `router_unreachable` carries `details["idempotency_key"]`:
the job may already exist. Pass that key as
`circuit.compiled.submit(..., idempotency_key=...)` to get the same job back
instead of a second, separately billed one.

## IBM Quantum

IBM devices are `ibm/<backend>` and run on your own IBM Quantum account.
Connect it once on the router's IBM account page
(https://router.eigenorbit.com/ibm) with your IBM API key and instance CRN.
IBM jobs are free through the router; IBM bills your instance for the quantum
time they use.

`primitive_options` passes Qiskit Runtime options to the job's primitive. It
has the name and shape of `primitive_options` on eigenkit's
`QiskitRuntimeConfig`, so the same options work with your own IBM credentials:

```python
from eigenorbit_router_client import RouterConfig

provider = RouterConfig(
    device="ibm/ibm_fez",
    shots=4000,
    primitive_options={
        "dynamical_decoupling": {"enable": True, "sequence_type": "XpXm"},
        "twirling": {
            "enable_gates": True,
            "num_randomizations": 40,
            "shots_per_randomization": 100,
        },
    },
)
```

The router accepts `dynamical_decoupling` (`enable`, and `sequence_type`
`XX`, `XpXm` or `XY4`) and `twirling` (`enable_gates`, `enable_measure`,
`num_randomizations`, `shots_per_randomization`). With twirling,
`num_randomizations * shots_per_randomization` must equal `shots`. Anything
else is refused with `validation_error` before the job is created. Only IBM
devices take `primitive_options`; on any other device `RouterConfig` raises
`ValueError`.

`handle.execution()` returns what the router ran on the vendor for a finished
job, from the same request as `handle.result()`. For an IBM job: the IBM job
ID (`vendor_job_id`), the physical qubits (`initial_layout`, `final_layout`,
`active_qubits`), the transpiled circuit as OpenQASM 3 (`transpiled_qasm3`),
`seed_transpiler`, `optimization_level` and the Qiskit versions. For a Braket
job: the task ID (`vendor_job_id`); on IQM and AQT devices also the compiled
OpenQASM 3 program (`transpiled_qasm3`); on Rigetti devices the compiled Quil
program (`compiled_quil`). On all three, the physical qubits the program
touches (`active_qubits`) and the physical qubit each classical bit was
measured on (`final_layout`).

## Photonic circuits on Quandela Cloud

`RouterPhotonicBackend` runs photonic circuits from `eigenkit.photonics` on
Quandela devices. It is an executor you pass to eigenkit's photonic functions,
not a `provider=`, and it needs
eigenkit 1.4.0 or later (currently the 1.4.0rc1 release candidate).
Devices are `quandela/<device>`, for example `quandela/sim_slos`, and are in
limited preview: an account outside the preview gets a `RouterError` with the
code `device_access_restricted`. Quandela jobs carry no router charge and need
no Quandela token.

```python
import numpy as np
from eigenkit.photonics.reservoir import random_reservoir_spec, run_photonic_reservoir
from eigenorbit_router_client import RouterConfig, RouterPhotonicBackend

spec, weights = random_reservoir_spec(4, 2, input_state=(1, 1, 0, 0))
sequences = np.random.default_rng(0).uniform(-1, 1, (2, 5, 2))
router = RouterPhotonicBackend(RouterConfig(device="quandela/sim_slos", shots=2000))
features = run_photonic_reservoir(spec, weights, sequences, executor=router)
```

`run` returns a Fock distribution, `{photon_counts: probability}`, from one
job. `run_batch`, which `run_photonic_reservoir` uses, sends all rows as one
job, or several jobs one after another when the batch is above the device's row
limit. The whole batch must still fit one router request: a larger one is
refused with a `RouterError` with the code `request_too_large` (its `details`
give the limit), so split it yourself. `shots` must be 1 or more. Results are sampled, so there are no
gradients. A run that is interrupted or times out cancels its job.

## Saved models

A model whose provider is a `RouterConfig` saves the device and the settings,
never the API key. Pass the router config again when you load it:

```python
from eigenkit import QSVC
from eigenorbit_router_client import RouterConfig

model = QSVC.load("model.eigenkit", provider=RouterConfig(device="braket/sv1"))
```

## Contributing

Development, the contract sync, releases and the live checks are described in
[CONTRIBUTING.md](https://github.com/eigenorbit/eigenorbit-router-client/blob/main/CONTRIBUTING.md).

## Support

Write to support@eigenorbit.com. Include the router job ID for a question
about a job.

## License

eigenorbit-router-client is licensed under the Apache License 2.0.
