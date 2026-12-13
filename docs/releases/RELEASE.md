# Release playbook

The product under test is the wheel and source distribution from a specific commit. A successful source checkout, a tag or an existing package version alone cannot establish what was published. Keep the build identity, package hashes, installation results and image digests together.

Use the [qualification guide](RECOVERY.md) to locate each candidate check and interpret skipped jobs.

## Choose the run

| Trigger | Built version | External writes |
|---|---|---|
| Pull request or push to `main` | Committed `project.version` | CI artifacts only |
| Manual Release with defaults | Unique `X.Y.ZrcN` | CI artifacts only |
| Manual Release with `publish_testpypi=true` | Unique `X.Y.ZrcN` | TestPyPI only |
| Authorized push of `vX.Y.Z` | Exact `X.Y.Z` from `pyproject.toml` | TestPyPI, PyPI, GHCR and a matching GitHub Release after their gates |

A manual run uses the workflow run ID followed by a four-digit attempt number as `N`. The builder sets the version in both `pyproject.toml` and the project entry in `uv.lock` inside a temporary Git archive. It preserves dependency pins and the recorded cutoff for new uploads. Rerunning a manual build produces a new RC number. A final tag has its own accepted pair. That pair travels through TestPyPI and PyPI unchanged. No job renames an RC into a final version.

## Before a final tag

1. Review [the current support matrix](../INSTALLED_PRODUCT.md), the [changelog](../../CHANGELOG.md) and open [release work](https://github.com/EffortlessMetrics/slower-whisper/issues/620). Keep performance and hardware claims tied to recorded evidence.
2. Check both [PyPI](https://pypi.org/project/slower-whisper/#history) and [TestPyPI](https://test.pypi.org/project/slower-whisper/#history) before selecting a version. A Git tag list cannot establish index availability. A denied or unavailable index is inconclusive.
3. Update `project.version` and the lockfile together in a reviewed change. Both Python packages derive `__version__` from installed metadata. The release tag must match the committed version exactly.
4. Verify the `testpypi` and `pypi` GitHub environments, trusted publisher registrations for `release.yml` on their respective indexes, and GHCR write and attestation permissions. The ordinary qualification jobs need read access and artifact storage.
5. Require the local gate and hosted checks for the intended revision. For a dry run, select **Release** in Actions, choose the revision and leave **Publish the generated prerelease** unchecked. Use the explicit TestPyPI option for a public RC rehearsal when authorized. A dry run cannot establish external publishing access.
6. Only after release approval, push the specific matching release tag. Tag publication has external effects and can consume a previously unused version on both indexes. A routine merge to `main` performs no publication.

## What the workflow checks

- [Distribution build](../../scripts/build_distributions.py) creates one wheel and one sdist with package-local source and build identity. Twine checks both. Their independent manifest digest travels as a workflow output.
- [Source inventory](../../scripts/qualify_artifacts.py) requires every file named explicitly by an `include` line in [MANIFEST.in](../../MANIFEST.in). Keep these inputs in [Git exports](../../.gitattributes). A checkout build can contain files that `git archive` omits. The check verifies the packaged project name and version in both TOML files and compares both distributions against the staged runtime packages.
- [Installed acceptance](../../.github/workflows/artifact-installed-public-surface.yml) checks both files on Python 3.12 and 3.13 outside the checkout. It includes actual CPU inference, the migration subset, store queries, service lifecycle, HTTP output, provenance, VAD, bounded delivery, replay and reconnect. The reusable source CI consumes the same wheel for its wheel smoke.
- [Deployment acceptance](../DOCKER_DEPLOYMENT_GUIDE.md) checks every variant. Final tag runs preserve the tested image archives for two days. Each later push checks the loaded image ID, the accepted wheel and the registry manifest. GPU library loading is distinct from hardware inference.
- [Index verification](../../scripts/publication.py) rejects conflicting bytes and incomplete or yanked versions. An exact existing pair can be reverified. Only the two accepted distributions enter the upload directory. Public metadata and actual downloaded bytes must agree with the same manifest. Each published wheel and sdist is installed separately in fresh base and API environments on Python 3.12 and 3.13. Real CPU and controlled API tests run again.
- The GitHub Release carries the wheel, sdist, `input-receipt.json`, `images.json` and `SHA256SUMS`. The [final job](../../scripts/github_release.py) checks the tag target and downloads the complete draft. It compares every asset and the checksum file with the accepted originals before publishing. It then verifies publication status and downloads the published files again. The verified release record is retained separately as a workflow artifact.

## Recovery and inspection

Use the original workflow run and rerun failed jobs while accepted artifacts are available. A newly built archive under the same version may have a different digest. If an index contains different or partial files, stop and reconcile its public state before choosing a new version. Do not replace the original artifact, use a local build for a failed publish or ignore a digest mismatch. An external upload that succeeded before a later failure can remain public.

A retry can finish an interrupted upload that left a complete matching draft. The job verifies an already published release without editing it. If there are duplicate releases, incomplete assets, a moved tag or conflicting bytes, inspect the release before retrying. A successful download from an authenticated draft alone does not establish publication.

To inspect downloaded release files, compare `SHA256SUMS` against the verified workflow evidence first. Run the checksum command in the asset directory.

```bash
sha256sum --check --strict SHA256SUMS
```

Use the repository at the same revision to verify metadata, embedded build identity and package contents with the independent digest from the workflow.

```bash
python scripts/qualify_artifacts.py --dist "$ASSET_DIR" --commit "$SOURCE_COMMIT" \
  --verify "$MANIFEST_SHA256"
```

Check the `git_commit` and `build_id` of generated transcript receipts against the accepted identity. For images, use the registry repository and manifest digest in `images.json`. The Docker configuration digest in `image_id` identifies what was exercised before the transfer.
