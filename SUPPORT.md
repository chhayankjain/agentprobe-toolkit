# Getting help

- **How do I…?** Start with the [docs](https://agentprobe-toolkit.pages.dev/): [getting started](https://agentprobe-toolkit.pages.dev/getting-started/), the task guides, and the reference for scenarios and assertions.
- **Questions and ideas:** open a [Discussion](https://github.com/chhayankjain/agentprobe-toolkit/discussions).
- **Bugs:** open an [issue](https://github.com/chhayankjain/agentprobe-toolkit/issues/new/choose). Include your AgentProbe version (`python -c "import agentprobe; print(agentprobe.__version__)"`), your Python version and operating system, and the smallest test that shows the problem. If you can, attach `result.summary()` or `result.to_dict()`. **Published versions 1.6.x do not redact reports:** before attaching one, remove API keys, tokens, passwords, email addresses and any other private data from it. Redaction by default is Unreleased; even with it, check a report before sharing, since only recognized secrets are filtered.
- **Security issues:** don't open a public issue. Report them privately, as described in [SECURITY.md](SECURITY.md).
- **Trying AgentProbe on a real agent?** Tell us where it hurt in #68. That feedback decides what we build next.

We aim to reply to issues and pull requests within two working days; see the [maintainer service targets](ROADMAP.md#maintainer-service-targets).

## Supported versions

Bug fixes go into the latest release. Security fixes go into the latest minor release; see [SECURITY.md](SECURITY.md) for which versions are supported. What can change between versions is set by the [API stability policy](docs/stability.md).
