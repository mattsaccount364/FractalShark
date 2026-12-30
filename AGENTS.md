# Repository Guidelines

## Repository Map

FractalShark is a C++23/CUDA Mandelbrot renderer. Keep changes in the owning subsystem:

- `FractalSharkLib/`: fractal math, perturbation, reference orbits, palettes, PNG output, render orchestration.
- `FractalSharkGpuLib/`: CUDA kernels and GPU rendering helpers.
- `HpSharkFloatLib/`: high-precision GPU arithmetic.
- `FractalSharkPlatform/`: portable interfaces and shared platform services.
- `FractalShark/`, `FractalSharkWin32/`: Windows executable, native services and GUI.
- `FractalSharkLinux/`: Linux native services and GUI.
- `FractalSharkCli/`: CLI entry points.
- `FractalSharkTest/`, `HpSharkFloatTest/`, `HpSharkFloatTestLib/`: tests.
- `FractalSharkLean/`: standalone Lean proofs and proof checks.
- `Notes/`: LaTeX docs and plain-Markdown analysis notes (Reference2 perf studies).
- `tools/NcuAnalysis/`: NCU profile analysis toolkit; see `tools/NcuAnalysis/README.md`.
- `Pics/` and `FromImagina/`: sample images and inputs.

## Build And Validation

Common commands:

- Windows build: `C:\Progra~1\PowerShell\7\pwsh.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\build_windows.ps1 -Configuration Debug`.
- `Release\FractalSharkTest.exe`: main Windows CPU tests.
- `./build_linux.sh`: preferred Linux build; configures and builds Debug and Release with `--parallel`.
- `cmake --build build-debug --parallel`: incremental Linux Debug build. Use `build-release` for Release.
- `./build-release/FractalSharkTest/FractalSharkTest`: portable Linux tests.
- `lake build` from `FractalSharkLean/`: Lean library and proof checks.

Windows development targets Visual Studio 2026, CUDA Toolkit, MPIR, and bundled YASM tooling. Use
`.github/workflows/build.yml` as the CI setup reference. Do not pass `/nologo` to MSBuild because this
solution can interpret it as a directory path. Agent-run builds must use the wrapper above through
`C:\Windows\System32\cmd.exe` with login disabled and the installed PowerShell 7 executable. Pass
`-Configuration Release` for a Release build. When a full rebuild is required, use
`-Configuration Debug -FullRebuild` and `-Configuration Release -FullRebuild`. The wrapper uses parallel
MSBuild, disables node reuse and builds the solution without running tests.

Linux build output belongs in persistent `build-debug/` and `build-release/` directories. Do not remove
those artifacts after validation; leave binaries available for manual testing and incremental rebuilds.

FractalShark has parallel Visual Studio and CMake build systems. When adding/removing source files,
changing include paths, or changing compiler settings, update both systems when the project has a
`CMakeLists.txt`. Use full Windows Debug and Release rebuilds after toolchain, architecture, project
or shared build-setting changes, and whenever dependency coverage is uncertain. Source and header
changes (including `.cu`, `.cuh` and `.inc`) may use incremental builds with verified dependency tracking.
Check that expected CUDA consumers rebuild and skipped files are unaffected. Windows NVCC records
the headers it reads in each configuration's `*.cu.obj.d` files. Missing or invalid records force
the affected sources to recompile. After changing tracking, verify a no-op build, a UI-only change,
a transitive CUDA include change and missing or damaged records before relying on incremental builds.

## Required WSL Synchronization

The Windows working tree is authoritative, including uncommitted changes. Before every Linux validation,
force the persistent `~/FractalShark` WSL mirror to Windows `HEAD`, then overlay task-relevant staged,
unstaged, deleted, and untracked files. Preserve the mirror's untracked `build-debug/` and
`build-release/` directories. Do not develop, commit, push, or preserve tracked edits in the WSL mirror.
Isolated WSL worktree builds do not replace rebuilding the persistent runnable binaries.

Transfer unpublished host commits directly instead of pushing only for validation:

```powershell
$sha = git rev-parse HEAD
$bundle = Join-Path $env:TEMP "FractalShark-$sha.bundle"
$remoteBundle = "/tmp/FractalShark-$sha.bundle"
git diff --name-status HEAD --
Remove-Item -LiteralPath $bundle -ErrorAction SilentlyContinue
git bundle create $bundle HEAD
scp $bundle "matthew@localhost:$remoteBundle"
ssh matthew@localhost "set -e; trap 'rm -f $remoteBundle' EXIT; cd ~/FractalShark; git reset --hard; git fetch $remoteBundle HEAD; git checkout --detach -f $sha; git reset --hard $sha"
Remove-Item -LiteralPath $bundle
scp <local-file> matthew@localhost:~/FractalShark/<repo-relative-path>
ssh matthew@localhost "cd ~/FractalShark && rm -- <deleted-repo-relative-path>"
```

When validation depends on Git LFS assets, copy the materialized Windows files; pointer files are not
valid runtime assets. Before reporting Linux success, confirm matching Windows and WSL `HEAD` values,
compare overlaid text with its Windows counterpart, rebuild the persistent target, and verify the
runnable binary is newer than its sources. Report both `HEAD` values, overlaid files, the persistent
binary path, and commands run. Windows and Linux builds may run in parallel.

## Coding And File Hygiene

Use `.clang-format`: 4-space indentation, no tabs, 105-column limit, right-aligned pointers/references,
and `stdafx.h` first where used. Classes, methods, enums, and CMake targets use PascalCase. Member
variables use `m_PascalCase`; locals and parameters use `camelCase`. Avoid adding C++ default
function parameters to new or modified interfaces; pass required values explicitly through callers.

Use `FractalShark` for shared numerics, renderer and portable command and menu contracts. Use
`FractalShark::Cli`, `FractalShark::Log` and `FractalShark::Tests` for the corresponding subsystems.
`HpShark` owns high-precision GPU reference-orbit arithmetic and its infrastructure, including
`HpShark::NTT`, `HpShark::DirectConvolution` and `HpShark::Tests`. CUDA follows the owning subsystem.
Expose portable OS services through `FractalShark::Platform`. Keep native implementation details in
`FractalShark::Win32` or `FractalShark::Linux` and out of portable consumers. Keep OS entry points and
third-party-mandated APIs global. Do not use `using namespace` directives or using-declarations to
import names. Spell out the namespace path at each use site for names from other namespaces. Avoid
aliases whose only purpose is shortening a qualified name; keep type aliases that define intentional
domain or API types. Unqualified names remain valid inside their owning namespace.

Use `FractalSharkSeriousException` by default for explicit application exceptions. Use another
exception type only when a specific API or external contract requires it; do not catch and translate
exceptions solely to change their type.

Do not add catch/except handlers by default, including in scripts and CI. Use RAII or language-native
cleanup for resources, and propagate errors to an existing boundary. Add a narrow handler only where
the code can recover, preserve a defined error contract, or keep exceptions from escaping a thread,
callback, process, or protocol boundary. Avoid swallowing errors and catching solely to log and rethrow;
test the intended failure behavior when a handler is necessary.

Prefer typed C++ functions, templates, and explicit callsite arguments over preprocessor macros. Do not
add function-like logging macros or wrappers for `__FILE__`/`__LINE__` when a non-inline function can be
called directly; retain macros only when required by compiler, platform, or third-party contracts.

Agent-generated and substantially modified code must be well commented. Explain non-obvious
algorithms, data layouts, units, ownership, synchronization, and performance constraints. Replace
unexplained magic numbers with typed named constants and explain derived bounds. Comments must
describe intent and invariants, remain accurate, and avoid merely restating the code.

When modifying a function, rename legacy `snake_case` identifiers within that function, but do not run
whole-file naming sweeps. Use forward slashes in include paths. Use `std::unique_ptr` for ownership and
raw pointers for non-owning references; do not introduce `std::shared_ptr`. Define `NOMINMAX` and
`WIN32_LEAN_AND_MEAN` before including `<Windows.h>`. Wrap warning suppressions in
`#pragma warning(push)`/`pop`; never suppress warnings project-wide.

Route application diagnostics and errors through `FractalShark::Log::Write` for prebuilt messages or
`FractalShark::Log::LogLine` for streamed messages. Use `FractalShark::Log::WriteException` to report an
exception at an existing handling boundary. Do not write application diagnostics directly through
`std::cout`, `std::cerr`, or `printf`. Reserve `OutputDebugStringA` for existing heap or panic paths.

Never add local arrays to CUDA code. Always pass parameters one at a time so they can be allocated in
registers.

Do not introduce `#if 0` blocks. Remove obsolete code or preserve it through version control instead
of leaving disabled implementations in the source tree.

After modifying C++/CUDA files, run the formatting script from the repository root. Agent command
runners must use `C:\Windows\System32\cmd.exe` as the shell with login disabled, then invoke the
installed PowerShell 7 executable through its space-free path:

```batch
C:\Progra~1\PowerShell\7\pwsh.exe -NoProfile -ExecutionPolicy Bypass -File .\format_cpp_sources.ps1
```

The repository formatter is a required validation step. If it fails, report the
exact command and error, correct the working-directory or process-environment
problem, and rerun the script. Do not silently substitute a manual formatter or
bypass Git, PowerShell, or other safety checks and then report formatting as
successful; any such exception requires explicit user direction. Do not invoke the script through the
command runner's default `pwsh` resolution or the WindowsApps `pwsh.exe` shim: it can fail before the
script starts with `CreateProcessAsUserW failed: 5 (Access is denied.)`. Do not use Windows PowerShell
5.1 either; it can reject inherited `Path`/`PATH` environment entries.

## Testing

`FractalSharkTest` uses `FractalSharkTest/TestFramework.h`; add cases with `TEST(Name)` and `ASSERT_*`
macros. Register new test files in both CMake and Visual Studio project files when both build systems
cover the project. `HpSharkFloatTest` requires real CUDA hardware and is not expected to run on hosted
CI.

Debug builds are allowed. Run unit tests in Release by default on both Windows and Linux.
Do not run Debug unit tests, including filtered tests, without explicit user authorization.
A request for a Debug build alone does not authorize Debug tests. When explicitly requested,
allow at least 8 hours for the combined Debug build and unit tests.

Allow at least 30 minutes before timing out a full Release `FractalSharkTest`, especially during
parallel host validation. If a test times out, terminate it explicitly before retrying.

`FractalSharkTest` owns render regression tests. GPU cases require `--use-gpu`. Render fixtures must
call `Drain()` and use `CalcFractal(true)` followed by `SaveCurrentFractal`, waiting for PNG completion.
View10, View27, billion-element stress, and documented incomplete modes remain disabled.

NCU profile analysis scripts live under `tools/NcuAnalysis/`. Start from
`tools/NcuAnalysis/README.md`, which lists the full script set (source-CSV
export, stall composition, per-line attribution, pipe/issue/divergence,
memory/occupancy, metric discovery, and the library-line bar-sync resolvers),
the standard workflow, and the environment gotchas. Durable invariants: the
per-line join must reconcile to `unattributed: 0` before any line ranking is
trusted, and the scripts match NCU metric names by candidate regex — after an
NCU or GPU/architecture change, confirm the metric families exist with
`metric_probe.py` before trusting their output.

## Rendering And Lifetime Invariants

- Normal UI rendering uses the render-pool path, which renders into `workerIters` and publishes a
  successful final frame into `m_CurIters` when dimensions match. Anything that needs a guaranteed
  current CPU iteration buffer must call `Drain()` first; direct `CalcFractal(true)` remains required
  for workflows that bypass the pool, such as render regression tests and high-resolution saves.
- `RenderThreadPool`/`Fractal` provide `EnqueueCommand` (mutate and render), `EnqueueMutation` (mutate
  without rendering), and `EnqueueRender` (render only). UI code must not mutate `Fractal` state
  directly. AutoZoomer work items must be non-supersedable.
- Destroy every `mpf_t` and `HighPrecision` object allocated under `MPIRBoundedAllocator` or
  `MPIRBumpAllocator` before `ShutdownTls()`. Use nested scopes to guarantee destruction order.
- `FeatureFinder` NR backends interpret `startIter > 0` as checkpoint resume and `startIter == 0` as
  fresh initialization; preserve that distinction.
- Reference-orbit changes must account for the authoritative single-threaded MPIR backend, the
  multithreaded CPU backend, the GPU `HpSharkFloat`/NTT backend, reuse modes, waypoints, and
  Imagina-compatible max compression.

## Notes And Generated Files

Each generated cache format has exactly one current version. Define it once and use it in readers,
writers, cleanup, and tests. When the stored layout changes, bump that constant alone. Never keep
lists of old versions, compare version ranges, or add compatibility readers or migrations for caches.

Every version mismatch is obsolete. Confirm that the files belong to a generated cache before
discarding them on load, then regenerate on demand. Preserve unrelated files, user checkpoints,
and interchange formats. Test mismatches with a synthetic version. Keep Lean verification independent
of cache file versions.

Do not create or update investigation notes, ad hoc analysis Markdown, validation reports, or
similar documents unless the user explicitly requests them. Report findings and validation results
in the conversation instead. Leave existing investigation notes untouched unless requested.

Continue updating relevant `.tex` documentation when implementation changes warrant it. Describe
FractalShark's current algorithms, behavior, rationale, and known limitations. Do not append historical
debugging narratives, experiment diaries, or temporary investigation results. Document implemented
behavior rather than presenting proposed or test-only prototypes as production features.

Document each new or substantially changed Lean proof in the relevant `Notes/*.tex` section.
State the checked theorem, the implementation it models, the trusted assumptions, and the
scope of the guarantee. Keep shared arithmetic assumptions and Lean build instructions in
the manual's Formal Verification of Reference Orbits section.

In new or substantially revised LaTeX sections, motivate each subsection, recall the
algorithm and notation needed to follow it, and link back to prerequisite material with
\cref{} or \eqref{}. Define symbols and units where they enter the argument. Explain how
the key claims follow, using equations or examples where they clarify the reasoning, and
conclude with what the result establishes and where its assumptions limit the guarantee.
Add the corresponding explanation and proof-index entry when extending the Lean library.

The LaTeX master is `Notes/FractalShark.tex`. Always use `build.ps1` from the `Notes`
directory for Notes builds; do not run the LaTeX and bibliography passes manually. The script
performs the required passes and opens `Notes/FractalShark.pdf`. It also closes running Acrobat
processes before building, so save unrelated open documents first. Main and engineering
prose uses formal third-person American English; user documentation may be informal. Avoid
sensationalized language and bare `This` followed by a verb. Use pure TikZ figures,
`\caption[short]{long}`, `\cref{}` for cross-references, `\eqref{}` where appropriate, `\code{}` for
inline code, and `lstlisting` for blocks. Keep canonical notation from the master notation table and
spell the prose name as `LA~v2` (`LAv2` only in identifiers).

Do not commit local build directories, generated checkpoints, profiling reports, or ad hoc render
outputs unless they are intentional fixtures. Follow `SECURITY.md` for vulnerability reporting.

## Agent Guardrails

Temporary Python or other helper scripts are allowed for one-off work, but must be cleaned up after
the run, including failure or cancellation. Prefer the OS temporary directory; do not leave helpers
in the working tree, including ignored build directories.

If a helper's purpose has reusable value, prefer implementing it in the application or existing test
suites with normal build integration. Do not create or evolve a parallel test framework or a separate
script-based validation harness. Use the repository's existing test runner, fixtures, and build tools
for repeatable validation.

Do not run `git add` or `git commit`; leave changes unstaged for review. Do not modify source files in
plan-only workflows.
