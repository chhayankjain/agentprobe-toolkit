# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.10.x  | Yes       |
| 1.9.x   | Security fixes only |
| < 1.9   | No        |

## Reporting a Vulnerability

Please report vulnerabilities privately through GitHub, not in a public issue:

1. Open [Report a vulnerability](https://github.com/chhayankjain/agentprobe-toolkit/security/advisories/new) (the **Security** tab, then **Report a vulnerability**).
2. Describe the problem and include steps to reproduce if you can.
3. Allow reasonable time for a fix before public disclosure.

Only the maintainers can see the report. We aim to acknowledge reports within 48 hours and to fix critical issues within 7 days.

## Verifying a release

Releases are built and published by the `release.yml` workflow in this repository, never from a maintainer's machine. Each file carries a signed provenance attestation that records which repository and workflow built it, so you can check that a file you downloaded came from here.

Files from PyPI (PyPI stores an attestation for every file it receives through trusted publishing):

```bash
pip install pypi-attestations
pypi-attestations verify pypi --repository https://github.com/chhayankjain/agentprobe-toolkit \
    pypi:agentprobe_toolkit-1.10.1-py3-none-any.whl
```

Files attached to a GitHub release (1.7.0 and later):

```bash
gh attestation verify agentprobe_toolkit-1.10.1-py3-none-any.whl --repo chhayankjain/agentprobe-toolkit
```

The workflow's third-party actions are pinned to full commit SHAs, so a moved tag can't change what runs.

## Scope notes

- The demo agents in `agentprobe.agents` include a calculator tool whose input comes from a model. It evaluates arithmetic only, without `eval`, and refuses very large results.
- Since 1.7, probe reports redact recognized secrets by default (1.6.x reports are unredacted), but raw evidence such as `raw_args` is not redacted. Don't publish it.
