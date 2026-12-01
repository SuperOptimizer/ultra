# ultra

Minimal C23 + CUDA C ink detector for the Vesuvius Challenge, built with microc `mcc` (always the
latest microc origin/main, no pin; expected at `~/.local/mcc`; CUDA runtime `mcudahw` in `~/.local/mcc/cudahw`).
The network contract is `NETSPEC.md`. One executable, `ultra <subcommand> [--key value ...]`.

    cmake -S . -B build -G Ninja && ninja -C build     # sources are globbed: src/*.c, src/*.cu
    build/ultra test [name]                            # all tests, or one; PASS/FAIL each, nonzero exit on failure
    ninja -C build check                               # same as `ultra test`

Add a test: in any src/*.c or src/*.cu write `int test_foo(void)` (0 = pass; `ULTRA_C` before it in a .cu)
and register it below with `ULTRA_TEST(foo);`. No central table; the linker collects the entries.

Add a subcommand: write `int fn(int argc, char **argv)` (argv[0] is the name, then `--key value` pairs;
reject unknown flags) and register it with `ULTRA_CMD(name, fn, "help");`.

GPU code goes through `gpu.h`: `gpu_open(dev, arena_bytes)` makes one arena per host thread; `gpu_alloc`,
`gpu_mark`/`gpu_reset`, `gpu_up`/`gpu_down`, `gpu_sync()` (aborts with file:line), `gpu_t0`/`gpu_ms`, `gpu_close`.
A .cu function called from C must be `extern "C"`.
