# Changelog

What changed in each release, and why. Newest first.

## 0.4.1 (2027-01-01, tag `v0.4.1`): the guide covers Deep Agents

**Before:** the guide didn't say that a deep agent's helper agents don't get the main agent's middleware. With `VSLToolMiddleware` on the main agent only, a tool call it would refuse can still run through the built-in `general-purpose` helper, which has the same tools.

**After:** a "With Deep Agents" section shows how to give the helpers the gate too. The code is unchanged.

**If you use `create_deep_agent`:** add the gate to each helper that has the tool.

## 0.4.0 (2026-12-24, tag `v0.4.0`): works with vsl-core 0.6

**Before:** vsl-langchain read an Invariant rule's result by truthiness, so a rule that returned the text `"false"` passed. It required vsl-core `>=0.4,<0.6`.

**After:** a rule must return a boolean, checked with vsl-core's own `require_bool`. NumPy's `True` and `False` count. Anything else raises `TypeError`, and the tool does not run. It requires vsl-core `>=0.6,<0.7`.

A PreNode's monitor must return a `GammaEstimate`; anything else is an error and the tool does not run.

**Upgrading:** a rule that returns `0`, `1`, `None` or text must return `True` or `False`. A Gamma threshold must be greater than 1.

## 0.3.2 (2026-12-23, tag `v0.3.2`): Apache License 2.0

**Before:** the MIT License.

**After:** the Apache License 2.0, which also gives users a licence to any patents contributors hold on their work. Nothing else changes: the code behaves as in 0.3.1.

Versions up to 0.3.1 stay under the MIT License.

## 0.3.1 (2026-12-13, tag `v0.3.1`): works with vsl-core 0.5

**Before:** vsl-langchain required vsl-core `>=0.4,<0.5`, so it could not be installed next to
vsl-core 0.5.0.

**After:** it requires `>=0.4,<0.6`. vsl-core 0.5.0 adds governance specs (`vsl_core.spec`) and
changes nothing this package uses; the test suite passes against both 0.4 and 0.5. No code
changes.

## 0.3.0 (2026-11-27, tag `v0.3.0`): sync agent runs, and next to AGT's middleware

**Before:** `VSLToolMiddleware` implemented only `awrap_tool_call`. An agent run with `invoke`
(not `ainvoke`) failed with LangChain's `NotImplementedError` as soon as it reached the middleware,
so it could not share an agent with a sync-only middleware such as Microsoft AGT's LangChain
`GovernanceMiddleware`, which in turn fails under `ainvoke`.

**After:** `VSLToolMiddleware` also implements `wrap_tool_call`. The same compiled gates run on one
private event loop thread, so a sync run works whether or not its thread has a running loop, and a
denial returns the same error `ToolMessage`. The README shows the middleware next to AGT's, and its
Status covers a full `create_agent` loop with a scripted model.

**Why:** agents run with `invoke` are common, and AGT's LangChain integration supports only that.

## 0.2.0 (2026-11-26, tag `v0.2.0`): vsl-core 0.4, no F2 claims

**Before:** vsl-langchain required vsl-core 0.3, and every gate in the README and tests passed an
`AssuranceBasis` declaring F1/F2, which nothing checked. The README described this as self-declared.

**After:** vsl-core is `super-semantics-vsl>=0.4,<0.5`. Gates are built from a name, description and
monitor or rule; the README and tests pass no `assurance_basis`. The README's F1/F2 section is now
"What a gate reports", and the ledger section shows `write_action()` and `enforcement()`, which
compute from the ledger whether the gate held before the tool ran. Code that still passes
`assurance_basis` keeps working, with a `FutureWarning` from vsl-core.

**Why:** vsl-core 0.4.0 no longer takes a declared F2 level; enforcement is computed, not claimed.

## 0.1.2 (2026-11-13, tag `v0.1.2`): published on PyPI

The first version on PyPI: `pip install vsl-langchain`, which installs vsl-core (`super-semantics-vsl`)
with it. The code is unchanged from 0.1.1.

**Before:** vsl-core came from a GitHub URL pinned to `v0.3.0`, which PyPI does not accept in a
published package, and an application that also installed vsl-core had to name the same URL.

**After:** vsl-core is a normal dependency, `super-semantics-vsl>=0.3,<0.4`, resolved from PyPI; the
README gives `pip install vsl-langchain`, its links point to GitHub, and the package lists its repository.
A pushed release tag publishes from GitHub Actions through PyPI Trusted Publishing
(`.github/workflows/publish.yml`), after the tests pass.

**Why:** installs from a registry, with versions an application can share with its own dependencies.

## 0.1.1 (2026-11-12, tag `v0.1.1`): vsl-core pinned to v0.3.0

**Before:** vsl-core was installed from `git+https://github.com/supersemantics/VSL-Core.git`
with no version, so an install took whatever vsl-core's `main` was that day. An application could
not pin vsl-core itself either: pip refuses two different URLs for one package, so pinning
`@v0.3.0` next to this adapter failed to install.

**After:** vsl-core is pinned to its release tag, `...VSL-Core.git@v0.3.0`. An application that
also installs vsl-core names the same URL, tag included.

**Why:** reproducible installs; tested against vsl-core 0.3.0.

**Also:** the docs no longer point to a separate hosted ledger package; they name the ledger stores this library's core ships with.

## 0.1.0

The first release.
