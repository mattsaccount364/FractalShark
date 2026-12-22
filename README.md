# Introduction

## What is FractalShark?

FractalShark is a high-performance Mandelbrot set renderer focused on extreme zoom depths and GPU-accelerated numerical methods on NVIDIA hardware.

## Why FractalShark?

Because fractals and sharks are both cool, so why not? And it's relatively unique, so hopefully, it can be Google'd.

## What is the Mandelbrot Set?

The Mandelbrot set is defined as the set of complex numbers that do not diverge to infinity when iterated according to `Zₙ₊₁ = Zₙ² + c`, starting from `Z₀ = 0`. It's possible to visualize the set by assigning a color depending on the number of iterations necessary to determine whether the point was in the set. In FractalShark, points are left black to denote membership, and colored if they escape (diverge) to infinity after some number of iterations. Membership is necessarily approximate in practice: infinite iterations are required in the general case, but a sufficiently large fixed iteration limit is "good enough" for visualization.

## Why do we need another Mandelbrot Set renderer? Thousands of others already exist!

FractalShark includes several innovations relative to most other Mandelbrot renderers. These are primarily engineering and implementation experiments rather than new mathematical results.

### 1. GPU-accelerated reference orbit computation

FractalShark includes a working **GPU-accelerated reference orbit implementation**. To my knowledge, this implementation is unique in the context of accelerating Mandelbrot rendering. The renderer advances up to 1,024 high-precision iterations per cooperative CUDA launch. At moderate precision it can multiply directly in columns. At high precision it uses Number Theoretic Transforms (NTTs) with fused pointwise recurrence algebra. Both paths propagate signed carries and normalize on the GPU.

The number theoretic transform is a spectacular mechanism for exploiting GPU-level parallelism in the reference orbit calculation.  Its convolution structure is similar to that of the FFT, but it avoids tricky precision issues associated with floating point.  FractalShark's implementation is tailored specifically for the Mandelbrot recurrence, and exploits as much as possible from its structure.  The implementation does nevertheless provide a nice demonstration of using the NTT for high-precision multiplies in CUDA.

On my RTX 5090 and Ryzen 9 5950X, the crossover between the CPU and GPU depends on both precision and orbit length. I varied the precision at the center of View #14 and timed fresh orbits against the single-, three- and nine-thread CPU implementations. Over 4,096 iterations, repeated runs put the crossover around **450–550 active 32-bit limbs**. The nine-thread CPU usually won at 384–432 limbs, while GPU Direct Convolution was about **1.2–1.4× as fast** at 640–704 limbs. Over 16,384 iterations, the CPU was still competitive at 512 limbs. At View #21's native precision of 1,134 limbs, an earlier 8,192-iteration comparison put Direct about **2.4×** ahead.

For longer orbits at higher precision, I compared GPU NTT with the nine-thread, dynamic-precision MPIR Karatsuba implementation. Over 32,768 iterations at the center of View #14, NTT was about **2.8–3.4× as fast** at 3,072 limbs and **3.5–4.6×** at 4,096 across benchmark sessions. In an earlier run, NTT was about **11×** as fast at 8,192 limbs. In that same study the full View #30 reference orbit took **22.8 seconds on the GPU and 334 seconds on the CPU**, about **14.7×** over 669,772 iterations. View #30 uses 11,892 active limbs in a 16,384-limb buffer. Both paths agreed on all 669,773 normalized HDR orbit samples. These estimates include setup for each fresh orbit and depend on the hardware, precision and orbit length.

The implementation works and remains under active development, as does the rest of the project.  To try it, you'll need an RTX 2xxx series or newer, e.g. RTX 3xxx/4xxx/5xxx should all work with recent drivers.  Leave **Perturbation → Auto** selected to try GPU reference generation on supported renderers. With at least nine logical processors, Auto keeps using the nine-thread CPU path a little longer and tries the GPU from 14,336 estimated bits. With fewer processors or an unknown count, it tries the GPU from 12,288 bits. Auto weighs precision and iteration budget when choosing the GPU arithmetic. You can also force **GPU Direct Convolution** (up to 4,096 32-bit limbs) or **GPU NTT**. Try View #14 for direct convolution and View #30 for NTT. View #5 is a quick functional check with a forced backend.  (See FractalShark.pdf §§15 and 19 for details on reference orbit computation and GPU arithmetic.)

In my measurements, Ref2/v2 supersedes the older v1 multiply/add implementation and is substantially faster.  FractalShark now includes an example "minibrot" at ~1e650452 depth, found using this GPU-accelerated implementation.  The Internet is full of nonsense about "deepest ever" Mandelbrot rendering.  If you can identify a mini-mandelbrot at a depth deeper than this one, please post the coordinates somewhere, and I'd be happy to (a) include it in FractalShark as an example after confirming it's real, and (b) update this paragraph.

### 2. Multiple CUDA Mandelbrot rendering strategies

FractalShark includes numerous **distinct CUDA implementations** of Mandelbrot rendering. These demonstrate different architectural and algorithmic strategies for mapping the problem to GPUs.

Several of these approaches appear to be undocumented or unpublished elsewhere, based on attempts to find prior examples. They are included both for performance experimentation and as reference implementations for different CUDA design patterns.  (See FractalShark.pdf §§4 and 10–11 for pixel-to-parameter mapping and perturbation rendering.)

### 3. CUDA-based linear approximation implementations

FractalShark includes **two CUDA implementations of linear approximation**, a relatively recent technique for achieving high-performance deep-zoom rendering that builds on perturbation. With CUDA available, Auto uses perturbation alone from 10⁴ up to 10⁹ zoom, LA v3 from 10⁹, and HDR LA v3 from 10³⁴. LA v2 remains available for manual selection.

I have not found another public CUDA implementation of this technique. The CUDA implementation here is ported from **FractalZoomer**, and ultimately originated from work by **Claude** and **Zhuoran**. FractalShark adapts and extends these ideas within a CUDA-centric architecture.  (See FractalShark.pdf §§12–13 for approximation algorithms.)

### 4. Multithreaded high-performance CPU reference orbit calculation

FractalShark includes several **multithreaded CPU reference orbit implementations** designed to maximize performance on modern CPUs.

The standard MT3 path uses three computation threads total—two dedicated to squaring and one coordinating—and has empirically provided the best performance on an AMD 5950X. Reference orbit computation is the dominant bottleneck at extreme magnifications, making this optimization particularly important. Reuse modes can use four computation threads. In my measurements, once the zoom depth exceeds approximately 1e10000, the GPU-accelerated approach above is typically faster; at shallower depths, the CPU is more likely to win.

The new MT9 (9-thread) path uses a clever dynamic-precision strategy combined with a decomposed Karatsuba approach for getting a bit more per-iteration parallelism.  I learned of it via Fractadyne, but the idea apparently originated earlier.  The FractalShark notes provide more detail on the design.  It remains useful at high precision on CPU-only systems.

Additional CPU-based reference orbit optimizations are possible, but remain unexplored; a bespoke AVX-512 implementation may beat FractalShark in its current form. The GPU-accelerated approach above may win at higher zoom depths, depending on the workload and hardware.

This subsystem also includes a **custom memory allocator** supporting an optional *perturbed perturbation* mode, in which intermediate-resolution reference orbit values are cached and reused across successive zooms.  (See FractalShark.pdf §§14–16 for reference orbit computation details.)

### 5. Custom “2×32 + exponent” numeric type

FractalShark implements a custom **“2×32” floating-point type**, optionally combined with linear approximation and a *float + exponent* representation.

This type uses a pair of 32-bit floating-point values plus a shared exponent, providing an effective ~48-bit mantissa without using native 64-bit floating-point arithmetic. The result is substantially higher performance on consumer GPUs with only a modest loss of precision.

This implementation is **CUDA-only**; on CPUs, native 64-bit floating-point arithmetic is preferable.  (See FractalShark.pdf §§8–9 for HDR floating-point type details.)

### 6. Reference orbit compression and on-the-fly decompression

FractalShark supports **reference orbit compression**.

This idea was first implemented in Imagina for saving and loading reference orbits. FractalShark extends Zhuoran’s approach to **runtime per-pixel rendering**, decompressing reference orbit segments on demand during rendering.  In one high-period test case (period 600,000,000), this reduced memory usage by multiple gigabytes; the exact savings depend on the orbit and compression settings.  (See FractalShark.pdf §15 for compression details.)  FractalShark's reference orbit compression allows it to save/load Imagina-compatible save files, which include the compressed reference orbit and allow for a compact representation of a point of interest. The file format is described in Appendix B.8.

### 7. Feature Finder / periodic point detection

FractalShark includes a **Feature Finder** that locates periodic points (minibrots, fixed points, etc.) in the Mandelbrot set. Right-click on a point of interest and the Feature Finder will attempt to identify its period and refine its coordinates using Newton-Raphson iteration at high precision. It supports multiple evaluation modes — Direct, Perturbation Theory, and Linear Approximation — each with an optional grid-scanning variant that searches a neighborhood around the clicked point for the best candidate. The design is loosely inspired by similar functionality in Imagina.

Feature Finder defaults to **NR Inner Loop → Auto (CPU or GPU)**. It considers the period, precision, and available hardware. You can force CPU ST, CPU MT, GPU Direct Convolution, or GPU NTT. GPU Auto chooses the arithmetic for each refinement pass. Refinement keeps the candidate period and coordinate precision fixed through the main steps, rejects steps outside the search radius, and finishes with one guarded Newton correction. The interactive result is numerical. Separate tests check accuracy and least period.  (See FractalShark.pdf §23 for Feature Finder algorithms.)

The Feature Finder has also located an ultra-deep minibrot in View #34 at the documented depth of `1e650452`, currently the deepest built-in example in this repository. It was found using GPU-accelerated Newton-Raphson together with the CUDA-accelerated reference orbit implementation. This is an example of what is possible when high-precision reference-orbit computation is accelerated on the GPU. If you know of a deeper minibrot, please send me the coordinates.

### 8. GPU antialiasing and post-processing

GPU render algorithms perform **supersampled antialiasing on the GPU**: each pixel is rendered at higher resolution and downsampled to suppress the spatial aliasing that arises when intricate fractal detail falls below pixel scale. Iteration counts are mapped to colors via a **palette-based coloring system**, and per-frame iteration-count statistics are gathered via parallel GPU reduction. CPU render algorithms perform the corresponding color conversion and supersampled averaging on the host.  (See FractalShark.pdf §24 for post-iteration processing details.)

## CUDA? What are the system requirements?

- **AVX-2 CPU**: used by the Windows MPIR/AVX-2 reference-orbit build; Linux CMake builds use the system GMP library.
- **CUDA-capable NVIDIA GPU with compute capability 7.5 or newer** (GTX 16-series, RTX 2xxx-series, and newer) for official release builds and ordinary CUDA rendering, including direct, perturbation, and linear-approximation algorithms.
- **CUDA-capable NVIDIA RTX 2xxx series or newer** for the GPU-accelerated reference-orbit implementation.
- Many ordinary CUDA rendering kernels likely work on earlier NVIDIA GPUs when rebuilt with CUDA 12.x and a suitable architecture target, but these configurations are no longer officially supported or tested because CUDA 13 removed support for pre-7.5 targets.
- **Try updating your NVIDIA driver** if you get a "cuda error 35" when you run it.
- **Windows or Linux**. The Win32 and native Linux applications are fully supported and maintained at feature parity.

**Version 0.53 introduced native Linux support.** The Linux build includes the CPU-side numeric core, CUDA GPU rendering components, the command-line renderer, tests, and the `FractalSharkGuiLinux` Xlib/Dear ImGui graphical application. The Win32 and Linux front ends share the renderer, command catalog, and menu-state implementation.

## Where do I download it?

- Download official Windows and Linux binaries from the [GitHub Releases page](https://github.com/mattsaccount364/FractalShark/releases). The Windows ZIP contains the main application, CLI, tests, debug symbols, and documentation. Beginning with version 0.53, tagged releases also include a `FractalShark-Linux-<tag>.tar.gz` archive containing `FractalSharkCli`, `FractalSharkGuiLinux`, `HpSharkFloatTest`, and `FractalSharkTest`.

## More docs?

The `Notes/` directory contains a detailed technical document ([FractalShark.pdf](https://github.com/mattsaccount364/FractalShark/releases/latest/download/FractalShark.pdf)) covering algorithms, data structures, and implementation decisions. It is organized into four parts:

- **Part I — Rendering Algorithms**: pixel-to-parameter mapping, HDR floating-point types, perturbation theory, and linear/bilinear approximation.
- **Part II — Reference Orbit Computation**: CPU and GPU reference orbit backends, direct and NTT-based GPU arithmetic, and the Feature Finder. It also covers Lean proofs for reference orbits, the Feature Finder, and both LA v2 and LA v3.
- **Part III — Supporting Infrastructure**: the render pipeline (antialiasing, coloring, threading), and the memory system.
- **Part IV — Further Techniques**: design decisions and future directions.
- **Appendices**: a user guide, development notes, the OpenGL display pipeline, the Imagina-compatible orbit format, and cross-platform considerations.

The document is a work in progress — some sections are still being revised and improved. It builds on Windows with MiKTeX installed.

## What else do I need to know?

- FractalShark is an experimental research project, not a polished end-user application. Other implementations, like FractalZoomer, have much more polish, and Imagina will probably beat it on performance in the long term because Zhuoran is definitely better at coming up with optimized algorithms than I am.
- FractalShark only supports the Mandelbrot set, not other variants/derivatives.
- FractalShark's own source code is available under the GPLv3 license. Bundled third-party components may use their own licenses; for example, WPngImage is MIT-licensed.

## How do I use it?

- Download the release ZIP from the [GitHub Releases page](https://github.com/mattsaccount364/FractalShark/releases). It contains the main application, CLI and test executables, their PDB debug-symbol files, and `FractalShark.pdf`.
- Run it. If you get a blank screen or error message and believe you meet the system requirements then let me know and I'll speculate about the problem.
- Right-click to get a pop-up menu. Some of the options are buggy and will just crash/misbehave but most of the basic things should be fine.
- Left-click/drag to zoom in on a box. Alternatively, use hot keys: `z` to zoom in at mouse cursor, `shift+Z` to zoom out a bit, `b` to go back, `-` to decrease iterations, or `=` to increase iterations by 24×.
- To set the reference orbit precision in bits, choose `Perturbation → Override Reference Orbit Precision…`. Enter `0` to restore automatic precision.
- Look at the FractalShark.pdf distributed with newer releases. The user guide is Appendix A; look in the table of contents. The rest of it you can ignore unless you're motivated.

## Can I use CPU-only rendering and try it without an NVIDIA card?

The prebuilt application can fall back to CPU rendering when CUDA initialization fails, so an NVIDIA card is not required to run the CPU algorithms. Building FractalShark from source still requires the CUDA toolkit because the build includes CUDA targets. The CPU path is largely a debugging aid and not optimized.  If you're looking for the fastest CPU-only Mandelbrot renderer, FractalShark isn't it.  It does nevertheless include CPU-only perturbation, linear-approximation, reference orbit compression etc and as such may be a useful reference if you're interested.

## What features will FractalShark never have?

- Support for non-Mandelbrot fractals. Not worth the engineering complexity relative to the payoff.
- Support for AMD cards unless I buy one
- High-quality CPU support. Zhuoran's Imagina easily has that covered - he did a great job.

## What bugs does FractalShark have?

FractalShark is buggy and kludgy — expect crashes, dead code, and rough edges.

- The "autozoom" feature is experimental and may still fail on some locations.
- Load location/save location have weird nuances - future work. The "current position" will copy your location to the clipboard.
- Some CUDA kernels are busted.
- Long-running work supports cooperative cancellation: hold `Ctrl+Alt` for approximately three seconds to request an abort. Press `Escape` to clear the request. CUDA work may not stop immediately; use Task Manager only as a last resort.
- Too many to list - don't expect much.

On Windows, an unhandled crash attempts to write `core.dmp` in the process's current working directory; the file may not be created if dump writing fails. On Linux, the handler re-raises the fatal signal and the file name and location depend on the system's core-dump configuration. Feel free to create a new [issue](https://github.com/mattsaccount364/FractalShark/issues) on GitHub and upload any dump as an attachment, and I'll try to sort out what went wrong. The same goes for any other bug or wrong behavior.

## What other projects are used for inspiration?

Many.

- The perturbation inspiration is from Kalles Fraktaler. It certainly helped clarify some things. And Claude's blog was a great help. [Kalles Fraktaler](https://mathr.co.uk/kf/kf.html)

- [Deep Zoom Theory and Practice](https://mathr.co.uk/blog/2021-05-14_deep_zoom_theory_and_practice.html)

- [Deep Zoom Theory and Practice Again](https://mathr.co.uk/blog/2022-02-21_deep_zoom_theory_and_practice_again.html)

- The reference orbit periodicity detection implementation is from Imagina. [Imagina](https://github.com/5E-324/Imagina), as is the reference compression idea and save file format

- The MT9 algorithm is inspired by the implementation in Fractadyne: [FractalDyne](https://github.com/WindySnowOwl/fractadyne).  Rith, Fractadyne author, has provided substantial feedback now incorporated into FractalShark, particularly v0.541+.  Rith also ran head-to-head benchmarks between Fractadyne, FractalShark and others e.g. here: [Benchmarks](https://fractalforums.org/index.php?topic=5686.0;topicseen)

- The Float/Exp and linear/bilinear approximation implementations are from FractalZoomer. FractalZoomer is written in Java, but it was easy enough to port to C++ and "templatize." [FractalZoomer](https://sourceforge.net/projects/fractalzoomer/)

- FractalShark uses MPIR on Windows, system GMP on Linux, and WPngImage ([WPngImage](https://github.com/WarpRules/WPngImage)). I also found CUDA QuadDouble and DblDbl implementations somewhere and have example kernels demonstrating their use.

- FractalShark's reference orbit compression is novel code, but based on the approach Zhuoran described here: [Reference Compression](https://fractalforums.org/fractal-mathematics-and-new-theories/28/reference-compression/5142). Claude posted a simple easy-to-understand sample here, which FractalShark's implementation is loosely based on: [Fractal Bits](https://code.mathr.co.uk/fractal-bits/tree/HEAD:/mandelbrot-reference-compression)

- Niall Emmart's PhD: [Emmart](https://scholarworks.umass.edu/bitstreams/3cd92dff-0d11-4976-8556-2dc34d0abb27/download)

This implementation would probably not have happened without the work of these folks so thank you!  More comprehensive references are available in the FractalShark notes.  Some contributions of FractalShark's are likely novel:

- The GPU-accelerated reference orbit/feature finder designs and implementation (I'm most proud of this :)), design inspired by Emmart, but mostly novel

- Using compressed reference orbits at runtime and successful 27-billion iteration orbit demonstration

- The reuse-based perturbation modes

- Most of the CUDA engineering, though often not their algorithmic basis (see above)

- The ~1e650000 minibrot discovery in 2026, please let me know if you find a deeper one

## Closing

If you're bored and want to try yet another Mandelbrot set renderer, give it a go. You can download releases from the GitHub page. Your mileage may vary. If CUDA initialization fails at runtime, GPU rendering may be disabled and CPU algorithms used instead; source builds still require the CUDA toolkit. In terms of time investment, I'll probably only spend a couple of hours on weekends fussing with it so don't expect dramatic rewrites.

## History

- **2001**: The first version of FractalShark I did as a freshman in college. I added a basic network/distributed strategy to speed it up. It split the work across machines. This feature is now broken and won't be revived.
- **2008**: I did a distributed version that ran on the University of Wisconsin's "Condor" platform. That was pretty cool, and allowed for fast creation of zoom movies.
- **2017**: I resurrected it, and added high precision, but no perturbation or anything else. At that point, it was theoretically capable of rendering very deep images, but it was so slow as to be largely useless.
- **2023-Q2 2024-Q2**: I bought this new video card, and wanted to play with it, so ended up learning about CUDA and all these clever algorithmic approaches you all have found out to speed this up. So here we are.
- **2026-6**: Version 0.53 introduced native Linux support. FractalShark now has a novel GPU-accelerated reference orbit using NTT-based high-precision arithmetic, GPU-accelerated Newton-Raphson for the Feature Finder, and fully supported Windows and Linux applications maintained at feature parity.

## Build instructions

The most authoritative formal instructions are available via the github build.yml file, since FractalShark is now hooked up to github's CI/CD "Actions" mechanism. You can find this formal build script at .github/workflows/build.yml.  Look at build results to see if it's passing.  So far, only one person has ever pushed anything to this repository; thus, I consider myself free to break the main branch.  If anyone else actually wants to work on it, then I'll stop doing that :)

Here are some more hand-wavy instructions that basically describe the idea:

Source builds require Git LFS.  Some checked-in assets are LFS-backed, including the Linux splash PNGs under `Pics/` and the bundled Windows YASM archive under `tools/yasm.zip`.  If these files are still tiny `version https://git-lfs.github.com/spec/v1` pointer files, builds may fail or produce odd results.

1. Install Git LFS, then run `git lfs install` once for your user account.
2. `git clone https://github.com/mattsaccount364/FractalShark.git`
3. `cd FractalShark`
4. `git lfs pull`
5. `git clone https://github.com/BrianGladman/mpir.git`
6. Check out the MPIR revision used by CI: `git -C mpir checkout dc82b0475dea84d5338356e49176c40be03a5bdf`
7. Install the VC++ 2010 runtime required by the bundled `vsyasm`, then extract `tools\yasm.zip` under `C:\Program Files\vsyasm\*`.
8. From `mpir\msvc\vs22`, build the static Skylake AVX libraries:
   `msbuild.bat skylake_avx LIB x64 Debug`
   `msbuild.bat skylake_avx LIB x64 Release`
9. The distributed version of FractalShark uses the static `lib_mpir_skylake_avx` incarnation of MPIR. Install the NVIDIA CUDA Toolkit with Visual Studio Integration. CI and release builds use CUDA 13.5.0.
10. From the repository root, build the Visual Studio solution, for example:
    `msbuild FractalShark\FractalShark.sln /m /v:m /p:Configuration=Release /p:Platform=x64`
    Use `Configuration=Debug` for a Debug build.
11. The `FractalShark` project is the main application. `FractalTray` is a tray utility, `HpSharkFloatTest` is a GPU arithmetic test harness, and `FractalSaver` is a legacy Windows project retained in the solution but not included in the release package or Linux CMake build.

Local source builds default to `sm_120`. To target another GPU, pass `-DCMAKE_CUDA_ARCHITECTURES=86` while configuring CMake, or use `tools\build_windows.ps1 -CudaCodeGeneration 'compute_86,sm_86'` for a Windows build. GitHub release builds override the local default and include all officially supported architectures.

Windows selects the newest detected toolkit with matching Visual Studio build customizations. For a side-by-side installation, add `/p:CudaBuildCustomizationVersion=13.3` to the MSBuild command to select CUDA 13.3, or set `CudaBuildCustomizationVersion` in the environment before running the PowerShell build script. For a custom install path, set the corresponding versioned environment variable such as `CUDA_PATH_V13_3`. Toolkits older than 12.8 require a supported host compiler and an explicit GPU target such as `sm_86`.

For Linux:

Linux is a fully supported platform and uses the same renderer and portable command implementation as Windows.

1. Use an x86_64 Ubuntu or Ubuntu-compatible environment.
2. Install Git LFS, CMake 3.20 or newer, Clang, a GCC/G++ CUDA host compiler, `make`, `binutils` (for `objcopy`), the NVIDIA CUDA Toolkit, `libgmp-dev`, `libgl-dev`, `libglx-dev`, `libglu1-mesa-dev`, and `libx11-dev`. The CI build uses Clang 18, G++ 13, and CUDA 13.5.0.
   The GUI configure step fetches Dear ImGui v1.91.5 from GitHub, so network access is required unless the dependency is already available to CMake.
3. Run `git lfs pull` after cloning if Git LFS did not materialize the assets automatically.
4. Run `./build_linux.sh`. The script prefers `/usr/local/cuda-13.5/bin/nvcc` when installed. To select a different toolkit, run `CUDACXX=/usr/local/cuda-13.3/bin/nvcc ./build_linux.sh`, for example. When switching toolkits, remove `CMakeCache.txt` and `CMakeFiles/` from each existing build directory before rerunning the script so CMake detects the new compiler.
5. Build outputs go to `build-debug/` and `build-release/`.
6. Run the portable tests with `./build-debug/FractalSharkTest/FractalSharkTest`.
7. The Linux GUI binary is `build-release/FractalSharkGuiLinux/FractalSharkGuiLinux` after a Release build.

The test runner supports exact names and case-sensitive wildcards (`*` and `?`). Repeat
`--filter` to include multiple groups; `--exclude` takes precedence. With no arguments,
CPU cases run and GPU cases are skipped unless `--use-gpu` is supplied. Quote patterns so the
shell does not expand them:

```powershell
.\Debug\FractalSharkTest.exe --list-tests --filter "*LA*"
.\Debug\FractalSharkTest.exe --filter "LA*" --filter "HDRFloat*" --fail-fast
.\Debug\FractalSharkTest.exe --exclude "RenderGolden_*"
.\Release\FractalSharkTest.exe --use-gpu --filter "RenderGolden_*"
```

`--list-tests` lists selected names without running tests. Invalid arguments and empty selections
return exit code 2; test failures return 1. GPU opt-in requires working CUDA hardware and fails
if initialization fails. Builds require the CUDA toolkit and link the static CUDA runtime.

The former GUI `CrummyTest` suite now lives in `FractalSharkTest`. Its render matrix covers concrete
algorithms and AUTO selection, 32/64-bit iteration buffers, storage, reference backends and reuse,
compression levels 1–20, all six embedded Imagina fixtures, LA settings, precision steps, GPU coloring
and reductions, and all twelve GPU reference precision buckets for float, double, and double-float.
The `MTPeriodicity5` selection currently delegates to MT3; it has no separate kernel to cover.
The two legacy non-HDR deep reuse selections check range rejection before rendering with their HDR variants.
Additional deep float LA probes use a 50,000-iteration limit; intermediate reference reuse probes use
500,000 iterations and verify both pixel variation and actual reference reuse.
The render matrix uses 256×256 pixels in every build. Resize cases exercise their full original
dimension sequences. Deep View 14 to View 12 transitions calculate and reuse references directly.
Imagina comparisons render the built-in location before loading each fixture's saved settings.
`RenderCoverage_Inventory` checks that required registrations are present. View 10, View 27, the
billion-element vector stress test, unfinished `Gpu2x32PerturbedScaled`, and the documented broken
MTMed4 backend remain disabled with `INCOMPLETE` checksum placeholders. Disabled cases never execute
and are counted separately from passed tests.

Renders retain PNGs and orbit files beneath `validation-render-goldens/<platform>-<configuration>/`
in unique run directories; `--output-dir PATH` changes the root. `artifacts.tsv` maps render IDs to PNGs,
`checksums.tsv` records candidate CRC-64 values, and `provenance.txt` identifies the build and GPU.
PNG filenames identify each frame, such as `render-<id>.png`, `Original-<id>.png`,
`ReusedAfterZoom-<id>.png`, or `Frame0-<id>.png`. Multi-frame cases retain each rendered image.
Goldens hash decoded RGBA16 PNG bytes in big-endian channel order; reference bucket tests hash their
canonical reference text, and the shared orbit fixture hashes its serialized bytes.
Every platform and configuration checks the same Windows Release goldens. Missing goldens and
checksum mismatches fail ordinary runs, including differences caused by toolchain or CUDA math settings.
Platform/configuration names in output paths and manifests identify the producing build only.

The separate `FractalSharkCudaTest` executable uses the same options and exercises LA uploads, device lookups,
and raw iteration regression renders in full, LA-only, and compressed modes;
running it requires CUDA hardware. It is not part of the portable CPU test run.

LA runtime rows use the same compact layout on the CPU and GPU. For HDR-float with 32-bit indices,
rows occupy 60 bytes and stage descriptors occupy 16 bytes. Matching-type GPU uploads retain the
bulk copy with compile-time layout checks. Each row retains its own `LAThresholdC`, and each
stage caches its first row's threshold for early rejection. Only construction needs `MinMag`.
Native reference caches use format `0.548` for double and 2×32 samples, including HDR.
These orbits now round the binary64 significand to nearest, ties to even, before any 2×32 split.
Float and HDR float caches still use `0.547`. The loader discards confirmed obsolete entries for
the affected types. The Imagina interchange format is unchanged.

If the Linux splash screen is missing in a local source build, check `file Pics/FractalShark.png`.  It should report PNG image data; `ASCII text` means Git LFS assets were not materialized, so run `git lfs pull`.

Have fun, hopefully :)
