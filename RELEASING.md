# Development and release protocol

This is the contract for how code reaches `main` and how `main` reaches users, for **RoboVerse**
(distribution `roboverse-py`, repo root) and its core **MetaSim**
(`roboverse-metasim`, import name `metasim`, `packages/metasim` in this monorepo). One protocol, one tag, two packages;
keep both in sync.

## 1. Branches

- `main` is always releasable: every commit on it passed the required checks below.
- Work happens on short-lived branches named `<type>/<scope>-<slug>`, e.g. `feat/superdex-backend`,
  `fix/hf-util-lock`, `maint/lint`. Types are the Conventional Commits types
  (`feat|fix|docs|style|refactor|test|chore|ci|perf`).
- No long-lived `develop`. Backports go to `release/vX.Y` branches created from the tag only when a
  patch release is needed.
- Branch protection on `main` (configured through the GitHub API, see §6): pull requests only, no
  force pushes, no deletion, required status checks must pass, conversations must be resolved.

## 2. Pull requests

- One concern per PR. Title is a Conventional Commit (`type(scope): summary`); the `pr-title`
  check enforces it because the squash-merge commit takes the PR title.
- Required checks: `lint` (ruff check + format at the pre-commit pin), `tests` (the whole
  `tests/` suite on CPU; tests that need a GPU simulator or `roboverse_data` skip with a reason),
  `task-contract`, `pr-title`, and `changelog` (every PR that touches `roboverse_pack/`,
  `roboverse_learn/`, `scripts/` or `examples/` adds a line under `## [Unreleased]` in
  `CHANGELOG.md`, or carries the `no-changelog` label).
- Simulator-backed parity runs (`scripts/parity_*.py`, `scripts/eval_*_cross_sim.py`) are executed
  locally before a release (§4) and their numbers go into the release notes.
- Every behaviour change ships with a test; every public API change ships with docs and a
  `CHANGELOG.md` entry that says what a user must do (migration line) if anything breaks.
- Reviews: at least one maintainer review before merge once a second maintainer is active
  (`required_approving_review_count` in §6 is 0 today for a single-maintainer repo; raise it then).
- Merge method: **squash** (linear history, one commit per PR, commit message = PR title + body).

## 3. Versioning

- Semantic Versioning. `MAJOR.MINOR.PATCH`; pre-releases `X.Y.ZrcN`.
  - PATCH: fixes only, no API change.
  - MINOR: new backends, new config fields, new queries; existing call sites keep working.
  - MAJOR: a documented breaking change to `BaseSimHandler`, the scenario cfg types, or the task
    registry contract.
- The version is stored in exactly two places that must agree: `pyproject.toml` and
  `packages/metasim/pyproject.toml` (`[project] version`). The packages are released in **lockstep**:
  one `vX.Y.Z` tag builds and publishes both, and `release.yml` refuses a tag that does not match
  both versions. `roboverse-py` depends on `roboverse-metasim>=X.Y,<X.Y+1`.
- Tags are `vX.Y.Z` on `main` and are immutable. A tag that turns out broken gets a new patch
  release, never a moved tag.
- Each package keeps its own `CHANGELOG.md` (`CHANGELOG.md`, `packages/metasim/CHANGELOG.md`);
  `changelog.yml` requires an `[Unreleased]` line in the one whose library code a PR touches. The
  GitHub Release body concatenates both sections for the version.

## 4. Release checklist (RoboVerse)

1. `main` is green and the merge queue is empty.
2. Run the `get_started` tutorials on MuJoCo and at least one other backend (`--headless`) and the
   parity scripts; record pass/skip/xfail counts and parity numbers in the release notes.
3. Open a `chore(release): vX.Y.Z` PR that
   - bumps `[project] version` in both `pyproject.toml` files (and the `roboverse-metasim` pin at the root),
   - renames `## [Unreleased]` in `CHANGELOG.md` **and** `packages/metasim/CHANGELOG.md` to
     `## [X.Y.Z] - YYYY-MM-DD` and adds a fresh empty `## [Unreleased]`
     (`python tools/release/changelog_check.py --version X.Y.Z --require-empty-unreleased` is what the tag path runs),
   - confirms the benchmark is what it was scored on: `tools/release/lock.sh --check`,
     `python tools/assets/freeze_suite_manifest.py --suite tabletop-mujoco --check`, and no change to
     `roboverse_pack/suites/instances/` unless the release deliberately re-freezes a set (every row then stops being
     comparable with the new ones; say so in the changelog).
4. Merge it, then tag the squash commit: `git tag -a vX.Y.Z -m "RoboVerse vX.Y.Z" && git push origin vX.Y.Z`.
5. `release.yml` runs on the tag: it verifies the tag equals the `pyproject.toml` version and the changelog
   guard, builds both sdists and wheels, checks them with `twine` and `tools/release/wheel_check.py` (the instance
   sets, manifests and NOTICE files are inside), publishes the evaluation image, creates the GitHub Release with
   the two changelog sections as body, and (when the `pypi` environment is configured and `PYPI_PUBLISH` is set,
   §5) publishes to PyPI through trusted publishing.
6. Announce in Discussions / Discord with the changelog link and the MetaSim version it pairs with.

Patch releases: branch `release/vX.Y` from the tag, cherry-pick fixes, repeat steps 3-5 with
`base = release/vX.Y`.

## 5. Publishing to PyPI (one-time setup)

- The distribution name is `roboverse-py`. PyPI already lists `roboverse-py` 0.1.17 with no
  author metadata; confirm the RoboVerseOrg account owns that project before the first automated
  upload (if it does not, pick `roboverse-pack` and update `pyproject.toml`).
- Add a *trusted publisher* on the PyPI project: owner `RoboVerseOrg`, repository `RoboVerse`,
  workflow `release.yml`, environment `pypi`.
- In the GitHub repo create the `pypi` environment (Settings → Environments), restricted to tags
  `v*`, with required reviewers = the release managers, then set the repository variable
  `PYPI_PUBLISH` to `true`. Until the variable is set the publish job is skipped (not failed) and the
  GitHub Release says the wheels are attached only; once it is set, the Release is cut only after PyPI
  accepted the upload.
- Rehearse once with a pre-release tag (`v1.0.0rc1`): it exercises the version check, the CHANGELOG
  guard, the build, the image publish (no `latest`) and the notes, and marks the Release a pre-release.

## 6. Repository settings (rulesets; re-apply after any change)

`main` is protected by the ruleset "Protect main branch" (Settings → Rules → Rulesets). What it must
require, so that a green merge means what the docs say it means:

- status checks: `lint`, `tests`, `lock`, `metasim general (3.10)`, `metasim general (3.11)`,
  `metasim general (3.12)`, `release-dry-run`, `pr-title`, `changelog`, `pre-commit.ci - pr`
  (`task-contract` and `attribution` are path-filtered and cannot be required as they stand);
  strict (the branch must be up to date);
- a pull request before merging, squash only, conversation resolution required, linear history,
  no deletion, no force push;
- bypass: repository administrators only.

```bash
gh api repos/RoboVerseOrg/RoboVerse/rulesets --jq '.[] | {id, name}'   # find the ruleset id
gh api -X PUT repos/RoboVerseOrg/RoboVerse/rulesets/<id> --input - <<'JSON'
{"name":"Protect main branch","target":"branch","enforcement":"active",
 "conditions":{"ref_name":{"include":["~DEFAULT_BRANCH"],"exclude":[]}},
 "rules":[{"type":"deletion"},{"type":"non_fast_forward"},{"type":"required_linear_history"},
  {"type":"pull_request","parameters":{"required_approving_review_count":0,"dismiss_stale_reviews_on_push":true,
   "require_code_owner_review":false,"require_last_push_approval":false,"required_review_thread_resolution":true,
   "allowed_merge_methods":["squash"]}},
  {"type":"required_status_checks","parameters":{"strict_required_status_checks_policy":true,"do_not_enforce_on_create":false,
   "required_status_checks":[{"context":"lint"},{"context":"tests"},{"context":"lock"},{"context":"metasim general (3.10)"},
    {"context":"metasim general (3.11)"},{"context":"metasim general (3.12)"},{"context":"release-dry-run"},
    {"context":"pr-title"},{"context":"changelog"},{"context":"pre-commit.ci - pr","integration_id":68672}]}}]}
JSON
gh api -X PATCH repos/RoboVerseOrg/RoboVerse -F allow_squash_merge=true -F allow_merge_commit=false \
  -F allow_rebase_merge=false -F delete_branch_on_merge=true -f squash_merge_commit_title=PR_TITLE \
  -f squash_merge_commit_message=PR_BODY
# Actions: read-only default token (jobs that write declare it); "create and approve pull requests" on, so the
# weekly verify-submissions job can open its PR; only the actions this repo uses; SHA pinning required
gh api -X PUT repos/RoboVerseOrg/RoboVerse/actions/permissions/workflow -f default_workflow_permissions=read \
  -F can_approve_pull_request_reviews=true
gh api -X PUT repos/RoboVerseOrg/RoboVerse/actions/permissions -F enabled=true -f allowed_actions=selected \
  -F sha_pinning_required=true
gh api -X PUT repos/RoboVerseOrg/RoboVerse/actions/permissions/selected-actions -F github_owned_allowed=true \
  -F verified_allowed=true -f 'patterns_allowed[]=amannn/action-semantic-pull-request@*' \
  -f 'patterns_allowed[]=softprops/action-gh-release@*' -f 'patterns_allowed[]=pypa/gh-action-pypi-publish@*' \
  -f 'patterns_allowed[]=cloudflare/wrangler-action@*'
```

Every call above needs a token with the `administration:write` repository permission (a classic token with
`repo` + `admin:repo_hook` is not enough; the fine-grained one used for day-to-day work gets `403 Resource not
accessible by personal access token`). The Settings UI does the same with the account's own rights.

Also under Settings → Code security: secret scanning, push protection, Dependabot security updates and
private vulnerability reporting (SECURITY.md points at it) all on. The workflows reference every action by
commit SHA with the version in a trailing comment; Dependabot keeps both current.

Variables and secrets the release path reads: `PYPI_PUBLISH` (variable, `"true"` once the `pypi`
environment with its trusted publisher exists, §5); `HF_TOKEN` (secret, the nightly gate's Hub downloads);
`CLOUDFLARE_API_TOKEN` / `CLOUDFLARE_ACCOUNT_ID` (docs deploy); `GPU_RUNNER` (variable, `"true"` once the
self-hosted GPU runner is registered: the nightly gate's Isaac Sim lane is skipped until then); `ISAACSIM_PYTHON`
(variable, that runner's Isaac Sim interpreter, default `/opt/isaacsim6/bin/python`); `VERIFY_OPEN_PR` (variable,
`"true"` lets the weekly `verify-submissions` workflow open a pull request with the `VERIFIED.json` records it
wrote, which also needs Settings → Actions → "Allow GitHub Actions to create and approve pull requests"; until
then the records are an artifact of the run).

## 7. Package boundary

MetaSim (`packages/metasim`) owns the simulator contract, config types and the registry; the repo
root owns content, learning code and examples (see `AGENTS.md`). A feature that spans both lands in
one PR with a CHANGELOG line in each package. The boundary is enforced by imports, not by repos:
nothing outside `packages/metasim` may import a `metasim.sim.*` underscore name, and
`roboverse_pack` must not import `roboverse_learn`.

The former standalone repository `RoboVerseOrg/MetaSim` is a read-only mirror of `packages/metasim`
kept for one release cycle so `git+https://github.com/RoboVerseOrg/MetaSim.git` installs keep
working; new work happens here.

## 8. Simulator backend versions

Simulator packages change their APIs between minor releases. The policy is declarative and checked:

- `packages/metasim/metasim/sim/_versions.py` lists, per backend, the distributions it depends on,
  the version range its code paths support (`spec`) and the exact version its test suite last
  passed with (`tested`). `get_sim_handler_class` refuses a version outside `spec` (message names
  the installed and supported versions; `METASIM_SKIP_VERSION_CHECK=1` downgrades it to a warning)
  and warns once on an untested version inside it.
- `python -m metasim doctor` prints the table for every backend (`--json` for scripts; exit 1 when
  an installed backend is unsupported). Run it first when a simulator misbehaves; paste it in issues.
- `backend-compat.yml` runs weekly (and on demand): it installs the **newest** release of each
  CPU-installable backend, runs `metasim doctor` and that backend's suite, and opens/updates a
  `backend-compat` issue on failure. GPU backends are covered by the merge-queue workflow.
- Dependabot (`.github/dependabot.yml`) groups simulator bumps into one weekly PR per package root.
- When a new simulator release passes: bump `tested`; when a range must widen or a shim is needed:
  change `spec` and the compat module (`metasim/sim/<backend>/_*_compat.py`) in the same PR, with a
  CHANGELOG line. Never widen `spec` without a passing run.
