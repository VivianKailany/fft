CC       = mpicc
CFLAGS  ?= -O3 -march=native -std=gnu11 -fopenmp -Wall -Wextra
LDLIBS  = -lm
BIN     = bin

all: $(BIN)/fft_hybrid $(BIN)/test_serial $(BIN)/pingpong

$(BIN):
	mkdir -p $(BIN)

$(BIN)/fft_hybrid: src/fft_hybrid.c src/fft.c src/fft.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/fft_hybrid.c src/fft.c $(LDLIBS)

$(BIN)/test_serial: src/test_serial.c src/fft.c src/fft.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/test_serial.c src/fft.c $(LDLIBS)

$(BIN)/pingpong: src/pingpong.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ src/pingpong.c $(LDLIBS)

test: all
	bash scripts/test.sh

clean:
	rm -rf $(BIN)
	rm -f results/*.csv

.PHONY: all test clean
