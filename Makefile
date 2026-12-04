# ultra: one binary, built by microc's mcc with microc's make. No configure step.
#   make            build/ultra
#   make check      build/ultra test (GPU tests: make check GPU=N, the card to use; none without it)
#   make MCC=/path/to/mcc B=/some/build/dir
MCC  ?= $(HOME)/.local/mcc/mcc
# mcudahw beside mcc: <mcc dir>/cuda (the hostfs image: /usr/mcc, /usr/cuda; the desk: ~/.local/mcc-<rev>, the image's /usr)
CUDA ?= $(dir $(MCC))cuda
# the C library: microc's own, linked static (no glibc anywhere: user, 2026-12-01). In a dynamic hostfs image,
# `make LIBC=` leaves the choice to the compiler's default. The third-party libraries are mcc's own (<mcc dir>/linux-x64/ext,
# which mcc searches by itself): no pkg-config, whose answers on a glibc system name glibc's headers.
LIBC ?= -static
B    ?= build
# no revision pin: ultra builds with the latest microc; a failure is fixed in microc (user, 2026-12-01)
ifeq ($(wildcard $(CUDA)/include/mcuda_device.h),)
ifneq ($(wildcard $(dir $(MCC))cudahw $(dir $(MCC))glibc),)
$(error $(MCC) is an old glibc-layout install (cudahw/, glibc/). ultra now builds static on microc's libc: use an install with the hostfs layout (mcc, cuda/, linux-x64/ext, VERSION beside it), e.g. ~/.local/mcc or the image's /usr/mcc)
endif
$(error no mcudahw at $(CUDA): MCC must be an install with the hostfs layout (mcc, cuda/, linux-x64/ext, VERSION))
endif
# what -march=native means on this machine, once per build
$(info $(MCC): $(shell $(MCC) -march=native -v 2>/dev/null | grep 'x86-64 extensions'))
# FPFLAGS: how host floating point is compiled, in one place: full fast math (user, 2026-12-01; NETSPEC 3). It needs a
# compiler that honours the sources' strict regions (FP_STRICT in src/fp.h; microc a7f342b or later): `ultra test fp`
# must PASS its strict part, not SKIP it. `make FPFLAGS=-fno-math-errno` is the IEEE build, for comparing. The host
# code of the .cu files takes the same flags; their device code has --cuda-fast-math.
FPFLAGS := -ffast-math
CFLAGS := $(LIBC) -std=c23 -O3 -march=native $(FPFLAGS) -g -pthread -D_GNU_SOURCE -MMD -Isrc \
          -DMCC_REV='"$(shell cat $(dir $(MCC))VERSION 2>/dev/null || echo unknown)"' -isystem $(CUDA)/include
CUFLAGS := $(LIBC) -O3 $(FPFLAGS) -D_GNU_SOURCE -MMD -Isrc -isystem $(CUDA)/include -include $(CUDA)/include/mcuda_device.h \
          --cuda-arch=1200a --cuda-fast-math
LIBS   := -L$(CUDA)/lib64 -lcudart -lcurl -lzstd -lblosc -lz -lm -lpthread
OBJ    := $(patsubst src/%.c,$(B)/%.o,$(wildcard src/*.c)) $(patsubst src/%.cu,$(B)/%.cu.o,$(wildcard src/*.cu))

$(B)/ultra: $(OBJ) $(B)/flags
	$(MCC) $(LIBC) -o $@ $(OBJ) $(LIBS)
$(B)/%.o: src/%.c $(B)/flags | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/%.cu.o: src/%.cu $(B)/flags | $(B)
	$(MCC) $(CUFLAGS) -c $< -o $@
$(B):
	mkdir -p $(B)
# the tree's commit in each run's manifest (mon.c): mon.o is rebuilt when `git describe --dirty` changes
ULTRA_GIT := $(shell git describe --always --dirty --abbrev=12 2>/dev/null || echo unknown)
$(shell mkdir -p $(B); echo '$(ULTRA_GIT)' | cmp -s - $(B)/gitrev || echo '$(ULTRA_GIT)' > $(B)/gitrev)
$(B)/mon.o: CFLAGS += -DULTRA_GIT='"$(ULTRA_GIT)"'
$(B)/mon.o: $(B)/gitrev
# the compiler (its path, size and time) and the flags: everything is rebuilt when they change (`make FPFLAGS=-march=...`
# into a build dir of a -march=native build kept that build's objects: AVX-512 code in an x86-64-v3 binary, SIGILL on Zen 2)
q := '
ULTRA_FLAGS := $(subst $(q),$(q)\$(q)$(q),$(MCC) $(shell stat -L -c '%s %Y' $(MCC) 2>/dev/null) | $(CFLAGS) | $(CUFLAGS) | $(LIBS))
$(shell echo '$(ULTRA_FLAGS)' | cmp -s - $(B)/flags || echo '$(ULTRA_FLAGS)' > $(B)/flags)

check: $(B)/ultra
	$(B)/ultra test $(if $(GPU),--gpu $(GPU))
clean:
	rm -rf $(B)
.PHONY: check clean
-include $(OBJ:.o=.d)
