CC      ?= cc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wextra -Werror
CORE_DIR = ../components/pt_core
CORE     = $(CORE_DIR)/pt_crc.c $(CORE_DIR)/pt_hilbert.c $(CORE_DIR)/pt_engine.c \
           $(CORE_DIR)/pt_proto.c $(CORE_DIR)/pt_reflex.c $(CORE_DIR)/pt_journal.c $(CORE_DIR)/pt_persist.c
INC      = -I$(CORE_DIR)/include

all: build/locus_sim build/test_core build/test_journal build/test_persist

build:
	mkdir -p build

build/locus_sim: sim_main.c $(CORE) | build
	$(CC) $(CFLAGS) $(INC) -o $@ sim_main.c $(CORE) -lm

build/test_core: test_core.c $(CORE) | build
	$(CC) $(CFLAGS) $(INC) -o $@ test_core.c $(CORE) -lm

build/test_journal: test_journal.c $(CORE_DIR)/pt_journal.c $(CORE_DIR)/pt_crc.c | build
	$(CC) $(CFLAGS) $(INC) -o $@ test_journal.c $(CORE_DIR)/pt_journal.c $(CORE_DIR)/pt_crc.c

build/test_persist: test_persist.c $(CORE) | build
	$(CC) $(CFLAGS) $(INC) -o $@ test_persist.c $(CORE) -lm

test: all
	./build/test_core --no-bench
	./build/test_journal
	./build/test_persist
	python3 ../host/test_e2e.py
	python3 ../host/test_client_resync.py
	python3 ../host/test_client_pipeline.py
	python3 ../host/test_client_durable.py
	python3 ../host/test_persist_e2e.py
	python3 ../host/test_bridge.py
	python3 ../host/test_bridge_parts.py

bench: build/test_core
	./build/test_core

clean:
	rm -rf build

.PHONY: all test bench clean
