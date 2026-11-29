# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.6.x   | Yes       |
| < 1.6   | No        |

## Reporting a Vulnerability

Please report vulnerabilities privately through GitHub, not in a public issue:

1. Open [Report a vulnerability](https://github.com/chhayankjain/agentprobe-toolkit/security/advisories/new) (the **Security** tab, then **Report a vulnerability**).
2. Describe the problem and include steps to reproduce if you can.
3. Allow reasonable time for a fix before public disclosure.

Only the maintainers can see the report. We aim to acknowledge reports within 48 hours and to fix critical issues within 7 days.

## Scope notes

- The demo agents in `agentprobe.agents` include a calculator tool whose input comes from a model. It evaluates arithmetic only, without `eval`, and refuses very large results.
- Probe reports redact recognized secrets by default (unreleased; see the docs), but raw evidence such as `raw_args` is not redacted. Don't publish it.
