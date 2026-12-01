# ultra: one binary, built by microc's mcc with microc's make. No configure step.
#   make            build/ultra
#   make check      build/ultra test
#   make MCC=/path/to/mcc B=/some/build/dir
MCC  ?= $(HOME)/.local/mcc/mcc
# mcudahw: <mcc dir>/cudahw on the desk (~/.local/mcc), <mcc dir>/cuda in microc's hostfs image (/usr/mcc, /usr/cuda)
CUDA ?= $(firstword $(wildcard $(dir $(MCC))cudahw $(dir $(MCC))cuda) $(dir $(MCC))cudahw)
# the C library: glibc (mcc -mglibc) where the mcc install has its glibc mode (the desk), mcc's own static one in the hostfs image
LIBC ?= $(if $(wildcard $(dir $(MCC))glibc),-mglibc,-static)
B    ?= build
# no revision pin: ultra builds with the latest microc; a failure is fixed in microc (user, 2026-12-01)
ifeq ($(wildcard $(CUDA)/include/mcuda_device.h),)
$(error no mcudahw at $(CUDA))
endif
DEPS   := libcurl libzstd blosc zlib
CFLAGS := $(LIBC) -std=c23 -O3 -march=native -g -pthread -fno-math-errno -D_GNU_SOURCE -MMD -Isrc \
          -DMCC_REV='"$(shell cat $(dir $(MCC))VERSION 2>/dev/null || echo unknown)"' \
          $(shell pkg-config --cflags $(DEPS)) -isystem $(CUDA)/include
CUFLAGS := $(LIBC) -O3 -D_GNU_SOURCE -MMD -Isrc -isystem $(CUDA)/include -include $(CUDA)/include/mcuda_device.h \
          --cuda-arch=1200a --cuda-fast-math
LIBS   := -L$(CUDA)/lib64 -lcudart -lstdc++ -ldl -lm -lpthread $(shell pkg-config --libs $(DEPS))
OBJ    := $(patsubst src/%.c,$(B)/%.o,$(wildcard src/*.c)) $(patsubst src/%.cu,$(B)/%.cu.o,$(wildcard src/*.cu))

$(B)/ultra: $(OBJ)
	$(MCC) $(LIBC) -o $@ $(OBJ) $(LIBS)
$(B)/%.o: src/%.c | $(B)
	$(MCC) $(CFLAGS) -c $< -o $@
$(B)/%.cu.o: src/%.cu | $(B)
	$(MCC) $(CUFLAGS) -c $< -o $@
$(B):
	mkdir -p $(B)
check: $(B)/ultra
	$(B)/ultra test
clean:
	rm -rf $(B)
.PHONY: check clean
-include $(OBJ:.o=.d)
