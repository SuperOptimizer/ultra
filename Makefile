CC ?= cc
CFLAGS ?= -std=gnu2x -O3 -march=native -fopenmp -Wall -Wextra

ultra: ultra.c
	$(CC) $(CFLAGS) -o $@ $< -lm

test: ultra
	./test.sh

clean:
	rm -f ultra

.PHONY: test clean
