# Release Process

AgentProbe is published to PyPI as **`agentprobe-toolkit`** (import name `agentprobe`).
Releases are built and uploaded by `.github/workflows/release.yml` using PyPI
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/); no API tokens live in the repo.

## Versioning

We follow [Semantic Versioning](https://semver.org/):
- **MAJOR** — breaking changes to the public `agentprobe` API
- **MINOR** — new features, backward-compatible
- **PATCH** — bug fixes only

A published version is immutable. If a release is wrong, yank it on PyPI and ship a patch release;
never try to re-upload the same version number.

## Cadence

The target is at most one planned minor release a month, with no obligation to release every
month. Features build up on `main` under `[Unreleased]` in the changelog until a release. Patch
releases carry confirmed bug fixes only. A serious security or wrong-results bug in a published
version can still justify an out-of-cycle patch release.

## One-time setup (done once per PyPI account)

1. **GitHub environments.** In the repo settings create two environments, `pypi` and `testpypi`.
   Optionally add yourself as a required reviewer on `pypi` so a tag push pauses for approval.
2. **PyPI pending publisher.** On <https://pypi.org/manage/account/publishing/> add a *pending*
   publisher for project `agentprobe-toolkit` with owner `chhayankjain`, repository `agentprobe-toolkit`,
   workflow `release.yml`, environment `pypi`. The first successful upload creates the project.
3. **TestPyPI pending publisher.** Same on <https://test.pypi.org/manage/account/publishing/>
   with environment `testpypi`.

> **If the repository is ever renamed:** PyPI and TestPyPI only accept uploads from the repository
> name in the trusted publisher, and green CI does not check this. On each site open the project's
> **Manage → Publishing** page, add a publisher with the new repository name (same owner, workflow
> and environment), then remove the old one. The repository was renamed from `AgentProbe` to
> `agentprobe-toolkit` on 2026-11-18.

## Dry run (TestPyPI)

Run the **Release** workflow manually from the Actions tab (`workflow_dispatch`) on `main` or a
`release/*` maintenance line; a manual run on any other branch or on a tag publishes nowhere. It first
runs the full CI workflow on the selected commit (a tag push does the same before publishing), then
builds the package, checks the metadata and README rendering, smoke-tests the wheel, checks provider
faults against the real SDKs (below), and uploads to TestPyPI.
Check <https://test.pypi.org/project/agentprobe-toolkit/> renders correctly, then:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ agentprobe-toolkit
python -c "import agentprobe; print(agentprobe.__version__)"
```

## Provider-fault check

Injected rate-limit and timeout errors (`script.rate_limited()`, `script.timed_out()`) must match
what each SDK raises for a real error, and SDK releases change those classes (openai and anthropic
moved to `httpx2`; openai 1.0.0 doesn't unwrap the error body). The release workflow runs
`.github/scripts/check_provider_sdks.py` against the built wheel in four environments: openai latest
and 1.0.0, anthropic latest and 0.34.0 (the floors of the `openai` and `anthropic` extras). It compares
injected errors with ones the SDK raises itself over a mock transport, and runs the retry patterns
the docs show. A failed check stops the release, and so does a skipped one: each environment is
built on purpose, so a check that can't run means the environment isn't the one intended. If you raise an SDK floor in `pyproject.toml`, raise it
in the workflow step too.

To run one environment by hand (from outside the repository root, so the wheel is imported):

```bash
python -m build
python -m venv /tmp/sdk && /tmp/sdk/bin/pip install "$(ls $PWD/dist/*.whl)[langchain]" "openai==1.0.0" "httpx==0.25.2"
(cd /tmp && /tmp/sdk/bin/python "$OLDPWD/.github/scripts/check_provider_sdks.py" openai)
```

## Steps

### 1. Prepare the release branch

```bash
git checkout main && git pull
git checkout -b prepare/vX.Y.Z
```

Use `prepare/`, not `release/`: branches matching `release/*` are long-lived maintenance lines (such as `release/1.6.x`, where patch releases for an older minor version are made), and a repository rule stops them from being deleted.

### 2. Bump version numbers

Update in **three** places (the test suite checks they agree):
- `pyproject.toml` → `version = "X.Y.Z"`
- `agentprobe/__init__.py` → `__version__ = "X.Y.Z"`
- `CITATION.cff` → `version: "X.Y.Z"` and `date-released`

Also update the supported-versions table in `SECURITY.md`.

### 3. Update CHANGELOG.md

Add a new section at the top with the release date and changes:
```markdown
## [X.Y.Z] - YYYY-MM-DD

### Added
- ...

### Fixed
- ...

### Changed
- ...
```

### 4. Open a PR, merge, tag

```bash
git add -A && git commit -m "Bump version to X.Y.Z"
git push -u origin prepare/vX.Y.Z
gh pr create --title "Release vX.Y.Z" --base main
# Merge the PR, then:
git checkout main && git pull
git tag vX.Y.Z
git push origin vX.Y.Z
```

Pushing the tag triggers the **Release** workflow, which:
1. refuses to continue unless the tagged commit is on `main` or a `release/*` branch and the tag
   matches `pyproject.toml`, then builds the sdist and wheel and checks it produced exactly those two
   files, by name. The
   build job installs only the hash-locked tooling in `.github/release-build.txt` (`build` and a
   pinned `hatchling`), builds without isolation so no other version is fetched, records each file's
   SHA-256 and uploads the files untouched;
2. in a separate job, checks those digests, runs `twine check --strict`, installs the wheel in clean
   venvs (no extras and each extra) and runs its checks from outside the checkout with `python -I`,
   asserting `agentprobe` was imported from the venv, and runs `.github/scripts/check_provider_sdks.py` against the
   wheel with openai and anthropic at their latest versions and at their declared minimums. Nothing
   installed there can reach the files that are published;
3. checks the files against the build's digests again, then publishes to PyPI via Trusted Publishing;
4. creates the GitHub release with auto-generated notes and the built files attached, after checking
   the digests and attesting their build provenance.

To update the build tooling, regenerate `.github/release-build.txt` with the command in its header,
and check that a build of the previous release tag with it still gives the files on PyPI byte for
byte (`git archive vX.Y.Z`, then `python -m build --no-isolation` in a venv with only the lock
installed, and compare SHA-256 values).

PyPI stores a provenance attestation for each uploaded file as part of trusted publishing.

### 5. Verify

```bash
pip install agentprobe-toolkit==X.Y.Z
python -c "import agentprobe; print(agentprobe.__version__)"

# Provenance: the PyPI file and the GitHub release copy were both built by release.yml here
pip install pypi-attestations
pypi-attestations verify pypi --repository https://github.com/chhayankjain/agentprobe-toolkit \
    pypi:agentprobe_toolkit-X.Y.Z-py3-none-any.whl
gh release download vX.Y.Z --pattern '*.whl' --dir /tmp/verify
gh attestation verify /tmp/verify/agentprobe_toolkit-X.Y.Z-py3-none-any.whl \
    --repo chhayankjain/agentprobe-toolkit
```

Then edit the generated GitHub release notes: start them with a one-line summary and, if the release has one, the CHANGELOG's upgrade note, so people upgrading see what can change for them before the list of PRs.

Don't re-run the release workflow for a tag after editing its notes: with
`generate_release_notes: true`, a re-run replaces the existing notes, manual edits included. If a
re-run is unavoidable (for example, an asset upload failed), redo the edits afterwards.

### 6. Clean up

```bash
git push origin --delete prepare/vX.Y.Z
```

## Who can release

Publishing to PyPI needs a pushed `v*` tag and an approval on the `pypi` environment, whose
required reviewer is the maintainer. Both PyPI publishers are tied to this repository, the
`release.yml` workflow and their environment, so a fork can't publish. Anyone with write access can
push a tag, so the environment approval is the control that matters: approve only a run whose tag
and commit you expect.
