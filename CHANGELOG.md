# Changelog

<!-- version list -->

## v0.5.0 (2026-12-29)

### Features

- Let the router pick the device with device="auto", and limit a job's price with max_usd
  ([#12](https://github.com/eigenorbit/eigenorbit-router-client/pull/12),
  [`6689440`](https://github.com/eigenorbit/eigenorbit-router-client/commit/6689440f6e79417ab640cf007b36458a8e688db2))


## v0.4.1 (2026-12-14)

### Bug Fixes

- Let compiled router circuits be deep-copied and pickled
  ([#10](https://github.com/eigenorbit/eigenorbit-router-client/pull/10),
  [`e3dc218`](https://github.com/eigenorbit/eigenorbit-router-client/commit/e3dc2184a675e62785e706964b8a3fe0e46aa8bb))


## v0.4.0 (2026-11-26)

### Features

- Run photonic circuits on Quandela Cloud through the router
  ([#9](https://github.com/eigenorbit/eigenorbit-router-client/pull/9),
  [`ac5eeb2`](https://github.com/eigenorbit/eigenorbit-router-client/commit/ac5eeb20703be2f1899ad1460441e0d2a3f389f4))


## v0.3.0 (2026-11-20)

### Documentation

- Describe what execution() returns for Braket jobs
  ([#6](https://github.com/eigenorbit/eigenorbit-router-client/pull/6),
  [`e07d4de`](https://github.com/eigenorbit/eigenorbit-router-client/commit/e07d4de03f8a460435223db5daa2a3c5a4bd709b))

- Say how to upgrade the client
  ([#5](https://github.com/eigenorbit/eigenorbit-router-client/pull/5),
  [`503a2cd`](https://github.com/eigenorbit/eigenorbit-router-client/commit/503a2cd7e6584837d552019867e5ff6c2f64c189))

### Features

- Print the router's terms notice as a TermsWarning
  ([#8](https://github.com/eigenorbit/eigenorbit-router-client/pull/8),
  [`d7dfbe6`](https://github.com/eigenorbit/eigenorbit-router-client/commit/d7dfbe65754bfebd65b5303c99368721f29f61c3))

### Testing

- Sync the vendored contract with Braket final layouts and Rigetti active qubits
  ([#7](https://github.com/eigenorbit/eigenorbit-router-client/pull/7),
  [`35c1af8`](https://github.com/eigenorbit/eigenorbit-router-client/commit/35c1af8e03871ec13d1de63a564656e8588f0042))


## v0.2.0 (2026-11-05)

### Build System

- **deps**: Bump certifi from 2026.7.22 to 2026.10.23
  ([#3](https://github.com/eigenorbit/eigenorbit-router-client/pull/3),
  [`51cc6b5`](https://github.com/eigenorbit/eigenorbit-router-client/commit/51cc6b5c6e1e49f88667f3b88c70802bce4ff1b3))

### Continuous Integration

- Pin pypa/gh-action-pypi-publish to v1.14.3
  ([#1](https://github.com/eigenorbit/eigenorbit-router-client/pull/1),
  [`185f2f6`](https://github.com/eigenorbit/eigenorbit-router-client/commit/185f2f6c1534bbaa3be836be0b70832378584033))

### Features

- Add execution() and primitive_options for IBM jobs
  ([#4](https://github.com/eigenorbit/eigenorbit-router-client/pull/4),
  [`8ab253e`](https://github.com/eigenorbit/eigenorbit-router-client/commit/8ab253e0bdfdc6f801cd6483d50e463352a6834d))


## v0.1.0 (2026-10-19)

- Initial Release
