# Release Prep

Prepare a new release of llm-minder. This skill handles changelog
generation, version bumping, and creating the release PR.

## Arguments

- `$ARGUMENTS` — optional version string (e.g., `0.7.0`). If omitted, infer from changelog categories.
  Pass it explicitly for a major release such as `1.0.0`; the heuristic below never suggests one.

## Steps

### 0. Pre-flight checks

- Run `git fetch origin main` to ensure we have the latest remote state.
- Capture the candidate release commit once with `git rev-parse origin/main`. `$candidate` below stands for that
  full SHA, pasted from the output (shell variables don't carry between commands). Every later step uses it, never
  `origin/main` again: another session's fetch can move that ref mid-run.
- Create a detached worktree at the candidate (`git worktree add --detach <dir> "$candidate"`) and run every
  later step inside it. Read the fixtures, `CHANGELOG.md` and `pyproject.toml` there, not in the main checkout,
  which may be on another commit or hold another session's uncommitted work. Don't switch the main checkout's
  branch or use `git stash` there (the stash is shared across worktrees).
- Check that the previous release has legacy fixtures: `tests/fixtures/vX_Y/` exists and `RELEASES` in
  `tests/test_legacy_fixtures.py` lists it. If not, tell the user and offer to add them first, in their own PR:

  ```bash
  uv run --no-project --python 3.12 --with llm-minder==X.Y.Z \
      python scripts/write_legacy_fixtures.py tests/fixtures/vX_Y
  ```

  then add `"vX_Y": "X.Y.Z"` to `RELEASES` and to the expected counts in `test_every_release_has_its_fixtures`.
  Never regenerate a fixture directory that is already committed.

### 1. Generate changelog entries

- Run `git describe --tags --abbrev=0 "$candidate"` to find the latest tag.
- Run `git log <latest-tag>.."$candidate" --oneline` to get commits since that tag.
- Read `CHANGELOG.md` and check the `[Unreleased]` section.
- If `[Unreleased]` is empty, auto-generate entries from the commit log, grouped by category:
  - **Added** — new features or capabilities
  - **Changed** — changes to existing functionality
  - **Deprecated** — features that still work but will be removed
  - **Removed** — features removed in this release
  - **Fixed** — bug fixes
  - **Performance** — performance improvements
  - **Documentation** — docs changes
  - **Refactor** — code restructuring without behavior change
- If `[Unreleased]` is already populated (usual when feature PRs add their own entries), keep it. Compare it with
  the commit log and point out any merged PR without an entry.
- Present the entries to the user and ask for confirmation before proceeding.

### 2. Determine version

- Read the current version from `pyproject.toml` (`version = "..."`).
- If a version was provided as `$ARGUMENTS`, use that.
- Otherwise, infer the bump type from the changelog categories using semver conventions:
  - If there are **Added**, **Changed**, **Deprecated**, or **Removed** entries → suggest a **minor** bump
  - If there are only **Fixed**, **Documentation**, **Performance**, or **Refactor** entries → suggest a **patch** bump
- Present the suggested version to the user and ask for confirmation.
- Check that the range since the last release has been reviewed and approved (AGENTS.md, "When review is
  required"): `docs/internal/reviews/release-v<version>-range_review.md` (in the main checkout) holds a reviewer
  verdict that approves exactly `$candidate`. If it is missing, or it approves a different commit, stop and tell
  the user.
- In the release worktree, create the branch at the candidate: `git switch -c release/v<version>`. Make every
  edit below there.

### 3. Update CHANGELOG.md

- Move the whole `[Unreleased]` body (lead-in lines, category sections, and the reference-link definitions such as
  `[#177]: https://...` at its end) under a new `[<version>] - <YYYY-MM-DD>` heading directly below `[Unreleased]`.
  Leave `[Unreleased]` empty.
- Update the compare links at the end of the file: point `[Unreleased]:` at `compare/v<version>...HEAD` and add
  `[<version>]: https://github.com/geoff-davis/llm-minder/compare/v<previous>...v<version>` above the previous
  release's line.
- Check every link in the new section: each `[#NNN]` has a definition, and each relative link (for example the
  migration guide) points to a file that exists.

### 4. Bump version

- Update `version` in `pyproject.toml` to the new version.
- Update `test_release_version_and_tag_workflow_agree` in `tests/test_release_docs.py`: it pins the version and the
  first release heading (`## [<version>] - <YYYY-MM-DD>`).
- Run `uv lock` — the lockfile records the project's own version, so it must
  be regenerated with the bump (otherwise `uv lock --check` / `--frozen`
  consumers, e.g. the CI security job's `uv export --frozen`, fail).

### 5. Update the roadmap

- Add a one-line row for the new version to the table in `docs/roadmap.md`, matching the existing rows, with a
  link to its migration guide if the release has one. Update any footnote there that names the previous release.

### 6. Check the package

- Run `make package-check` (build, `twine check --strict`, `check-wheel-contents`). The tag-triggered publish
  workflow runs the same gate, so a failure there would otherwise show up only after tagging.

### 7. Commit, get the review, then push and open the PR

The release-prep commit changes `pyproject.toml`, which is always reviewed, so it needs its own Codex review
**before the push**. The range review doesn't cover it: that review approved the candidate, not this commit. Follow
"Direct Herdr Reviews" in AGENTS.md; the steps below add only the release-specific parts.

- Show the user the changes and ask before committing. Then stage `CHANGELOG.md`, `pyproject.toml`, `uv.lock`,
  `tests/test_release_docs.py`, and `docs/roadmap.md`, and commit with the message `Prepare release v<version>`.
  Don't push yet.
- Write the handoff `docs/internal/reviews/release-v<version>_review.md` in the main checkout. Include:
  - the base (`$candidate`, the commit the release branch started from) and the head, as full SHAs pasted from
    `git rev-parse` output, never typed or extended from a short SHA;
  - the tier;
  - the checks run in steps 3 to 6;
  - a link to the range review.
- Send the review request to `abl-reviewer` and poll for the verdict as AGENTS.md describes. Answer blocking
  findings with new commits, not amends.
- Push only once there is a verdict that approves the exact head SHA, and only with the user's go-ahead. If
  `origin/main` has moved past the candidate by then, the `check-branch-fresh` hook refuses the push: stop and
  ask the user, since the new commits are outside the reviewed range.
- Create a PR with title `Prepare release v<version>`. Its body summarizes the changelog entries and ends with
  `Review: docs/internal/reviews/release-v<version>_review.md, approved at <head SHA>`.
- Report the PR URL to the user.
- Remind the user: after CI passes and the PR is merged, run `/release-tag` to tag and publish.
