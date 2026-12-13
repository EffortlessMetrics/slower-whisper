# Distribution checks

Use the [installed product instructions](../INSTALLED_PRODUCT.md#reproduce-the-checks)
to build and test a wheel and source archive from the same commit. Start with
a clean, committed revision and a current lock. The builder reads a Git archive.
Uncommitted edits and editable installs cannot establish what users receive.

## Inspect a qualification run

1. Open **Installed Public Surface** for the commit. The build job checks the
   lock and produces one wheel, one source archive and `input-receipt.json`.
   Record the manifest digest from the build output independently of the
   downloaded files.
2. Verify the digest and package contents using the [inspection command](RELEASE.md#recovery-and-inspection).
   Check package version, source revision and build identity. A manual release
   candidate has a generated RC version.
3. Check each installed group for both Python versions. The tests run outside
   the checkout, verify import locations and dependencies, and open installed
   package resources. Review JUnit reports and the profile results for both
   distributions. A successful import alone does not exercise first use.
4. Confirm that the container jobs installed the same wheel. Inspect the
   [deployment checks](../DOCKER_DEPLOYMENT_GUIDE.md) for image and runtime
   requirements.

Use the [qualification guide](RECOVERY.md) to review evidence across the
other workflows. For publication or an interrupted upload, use the
[release playbook](RELEASE.md). Keep the files and digests from the original
authorized Release run together. An ordinary PR build has no publication step.
