# Governance

AgentProbe is an open source project. This document describes the roles people take on, how decisions are made, and how to take on more responsibility. The current maintainers are listed in [MAINTAINERS.md](MAINTAINERS.md).

## Roles

**Contributor.** Anyone who opens an issue, answers a question, improves the docs or sends a pull request. No permission needed: see [CONTRIBUTING.md](CONTRIBUTING.md).

**Triager.** Labels issues, reproduces bug reports, asks for missing details and closes duplicates. Triagers have the GitHub *Triage* role.

**Reviewer.** Reviews pull requests in one or more areas (for example the probe, scripted models, redaction, adapters or docs). Reviewers are listed in `.github/CODEOWNERS` for their areas, so they are asked to review automatically.

**Maintainer.** Merges pull requests, sets the roadmap, publishes releases and handles security reports. Maintainers are listed in [MAINTAINERS.md](MAINTAINERS.md). The **lead maintainer** has the final say when maintainers can't agree.

## Moving up

Responsibility follows sustained, good-quality work:

- **Contributor → triager:** helpful, accurate activity on issues over a few weeks.
- **Triager → reviewer:** several merged pull requests in an area, and reviews that catch real problems.
- **Reviewer → maintainer:** a track record of reviews and contributions across the project, and good judgement on what belongs in it.

Any maintainer can propose someone for a role, or you can ask. The maintainers decide by consensus. New roles are recorded by pull request to `MAINTAINERS.md` and `.github/CODEOWNERS`.

Maintainers who step back become **emeritus** maintainers, credited in `MAINTAINERS.md`, and can return by asking.

## How decisions are made

- **Day to day:** through pull requests and issues. Changes reach `main` only through pull requests that pass the required checks; maintainers review and merge them.
- **Larger changes** (a new integration, a change to the stable API, new dependencies): open an issue or a Discussion first, so the design can be agreed before the code is written.
- **Disagreements:** maintainers aim for consensus. If they can't reach it, the lead maintainer decides and records the reasoning in the issue or pull request.
- **Direction:** the [roadmap](ROADMAP.md) says what comes next and why. It changes when users ask for something; see [what we're deliberately not doing yet](ROADMAP.md#what-were-deliberately-not-doing-yet).

## Releases and stability

Maintainers publish releases following [RELEASE.md](RELEASE.md). What a release may change is set by the [API stability policy](docs/stability.md).

## Recognition

Every merged contribution is credited in the release notes. Contributors who take on a role are listed in `MAINTAINERS.md` or `.github/CODEOWNERS`.

## Code of conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md).
