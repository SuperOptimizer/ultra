# ultra

Minimal C23 + CUDA C ink detector for the Vesuvius Challenge, built with microc `mcc` (always the
latest microc origin/main, no pin), statically on microc's own C library: no glibc anywhere. The compiler is expected at
`~/.local/mcc` (`make desk-install` in microc: mcc, `linux-x64/` with the third-party libraries, the CUDA runtime `mcudahw`
in `cuda/`, VERSION; docs/POD.md "Updating"). NVIDIA's driver libraries load through microc's glibc imitation layer.
The network contract is `NETSPEC.md`. One executable, `ultra <subcommand> [--key value ...]`.

    make                                               # microc's make; sources are globbed: src/*.c, src/*.cu
    build/ultra test [name] [--gpu N] [--require-gpu 1]  # all tests, or one; exit 1 on a failure, 3 when every test skipped,
                                                         # 4 (--require-gpu 1) when a GPU test had no card or none ran on one
    make check                                         # same as `ultra test`

Add a test: in any src/*.c or src/*.cu write `int test_foo(void)` (0 = pass; `ULTRA_C` before it in a .cu)
and register it below with `ULTRA_TEST(foo);`. No central table; the linker collects the entries.

Add a subcommand: write `int fn(int argc, char **argv)` (argv[0] is the name, then `--key value` pairs;
reject unknown flags) and register it with `ULTRA_CMD(name, fn, "help");`.

GPU code goes through `gpu.h`: `gpu_open(dev, arena_bytes)` makes one arena per host thread; `gpu_alloc`,
`gpu_mark`/`gpu_reset`, `gpu_up`/`gpu_down`, `gpu_sync()` (aborts with file:line), `gpu_t0`/`gpu_ms`, `gpu_close`.
A .cu function called from C must be `extern "C"`.
