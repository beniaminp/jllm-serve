# Rules for working on the Rust port

Everyone (person or agent) who ports a work package follows these rules. The plan is
[docs/30](../docs/30-rust-rewrite.md); §30.9.4 lists the work packages, §30.9.7 the rules below in short.

## Scope of a work package

- Port the Java classes the package names (`../src/main/java/org/robomiri/jllm/...`). Read the Java first, all of
  it, and the matching chapter of `../docs`. Keep behaviour, file formats, config keys and wire formats exactly;
  change structure where Rust needs it (§30.4 of docs/30: the `Model` / `SlotState` split).
- Libraries are allowed for the math (docs/30 §30.5: `gemm`/`matrixmultiply`, `rustfft`, `half`, a generic SIMD
  crate). The quantized kernels, KV attention, sampler and constrained decoding stay hand-written. Other crates:
  the list in docs/30 §30.5. Add dependencies to the crate's own `Cargo.toml`.
- Reproduce the Java semantics of docs/30 §30.6 on purpose (wrapping integer math, signed bytes, Java's
  `SplittableRandom`, `LinkedHashMap` order in JSON, ...).
- Do not stop at stubs that pretend to work. A part left out is `unimplemented!("<what> — WP <id>")` or an error
  value, and is named in your report.

## Tests are the definition of done

- Each package's acceptance checks (the Java test programs named in §30.9.4) are re-expressed as `cargo test`
  cases with the same inputs and assertions. Read the Java test program to see what it asserts.
- Every hand-written kernel has a scalar reference and is tested against it.
- Golden data: `rust/fixtures/` holds small committed fixtures (< 1 MB each). Large downloads (model files,
  llama.cpp build) go in `rust/fixtures/cache/` (git-ignored); tests that need them skip with a message when the
  file is absent (`fixtures::require(...)` style), so `cargo test` passes on a fresh clone.
- Java 21 (`javac`/`java`, no JDK 26) is installed: a copy of a self-contained Java class (or a trimmed copy with
  the Vector API / FFM parts cut out) compiled in the scratchpad gives exact Java outputs for differential
  fixtures. Never modify `../src`; keep the harness out of the repo, commit only the generated fixtures.
- The oracle for numbers is, in order: Java classes compiled with Java 21 as above, the `gguf` Python package + the numpy
  reference forward pass in `rust/xtask/py/` (see `docs/00-oracles-and-fixtures.md`). There is no llama.cpp build.
- Before you finish: `cargo build --workspace`, `cargo test -p <your crates>` and `cargo clippy -p <your crates>`
  (fix warnings in your code) must pass. Do not break other crates.

## Code

- `unsafe` only in kernel modules, the thread pool, mmap wrappers, the KV block store and the Metal device layer,
  each block with a `// SAFETY:` comment. Other modules start with `#![forbid(unsafe_code)]` where practical.
- Comments say why, like the Java code does; keep the Java file name in each module's top doc comment
  (`//! Port of model/QTensor.java.`).
- Rust 1.97 is installed here (x86-64 with AVX2, AVX-512 VNNI, AVX-VNNI). NEON code must compile for aarch64
  (`cargo check --target aarch64-unknown-linux-gnu` if the target is installed) but cannot be run here.

## Documentation

- Each package (or group) gets a chapter in `rust/docs/NN-name.md`, written like `../docs`: 🧸 in plain words,
  📐 how it works (data layout, a worked example with real numbers), how it maps from the Java classes, what is
  different in Rust and why, how it is checked, what is not done. Link the Java chapter instead of repeating its
  math.

## Do not

- Do not run git commands that change history or the index (`commit`, `add`, `push`, `checkout`, `reset`,
  `stash`); the coordinator commits after each package.
- Do not edit `PORTING.md` or `docs/README.md`; put their new rows in your final report instead.
- Do not modify the Java code under `../src` or `../jllm-web`.

## Final report

End with: files created, the PORTING.md rows (`| ID | Contents | Status | Rust location | Checked against | Notes |`),
the docs/README.md row (`| NN | [Title](NN-name.md) | one line |`), test results (counts), and what is left
undone or uncertain.
