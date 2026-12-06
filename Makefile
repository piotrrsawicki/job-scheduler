CXX      ?= g++
BUILD    ?= release

TARGET    := jobscheduler
SRC_DIR   := src
BUILD_DIR := build/$(BUILD)

SRCS     := $(SRC_DIR)/main.cpp $(SRC_DIR)/solver.cpp $(SRC_DIR)/plantuml.cpp $(SRC_DIR)/gnuplot.cpp
HEADERS  := $(SRC_DIR)/solver.h $(SRC_DIR)/types.h
OBJS     := $(SRCS:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)
DEPS     := $(OBJS:.o=.d)

BASE_CXXFLAGS := -std=c++17 -Wall -Wextra -Wshadow
DEPFLAGS      := -MMD -MP

ifeq ($(BUILD),debug)
    OPT_CXXFLAGS := -O0 -g -fsanitize=address,undefined
else ifeq ($(BUILD),release)
    OPT_CXXFLAGS := -O3 -march=native -flto -DNDEBUG
else
    $(error Unknown BUILD='$(BUILD)'. Use BUILD=release or BUILD=debug)
endif

ALL_CXXFLAGS := $(BASE_CXXFLAGS) $(OPT_CXXFLAGS) $(CXXFLAGS)

# Default runtime parameters for convenience targets
INPUT    ?= examples/example.txt
WEIGHTS  ?= weights.txt
EPOCHS   ?= 2000
MAXSTEPS ?= 5000

.DEFAULT_GOAL := all

.PHONY: all clean distclean learn test charts format help

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(ALL_CXXFLAGS) $(LDFLAGS) $^ -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(ALL_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $@

-include $(DEPS)

learn: $(TARGET)
	./$(TARGET) --train --maxep $(EPOCHS) --maxsteps $(MAXSTEPS) --save $(WEIGHTS) --file $(INPUT)

test: $(TARGET)
	./$(TARGET) --test --load $(WEIGHTS) --maxep 1 --best --text --graph --file $(INPUT)

charts: $(TARGET)
	./$(TARGET) --test --load $(WEIGHTS) --maxep 1 \
		--export-puml schedule-puml.puml \
		--export-gnuplot schedule-gnuplot.gp \
		--file $(INPUT)
	@command -v plantuml >/dev/null 2>&1 && plantuml -tsvg schedule-puml.puml || true
	@command -v gnuplot  >/dev/null 2>&1 && gnuplot schedule-gnuplot.gp || true

format:
	clang-format -i $(SRCS) $(HEADERS)

clean:
	rm -rf build $(TARGET)

distclean: clean
	rm -f schedule-puml.puml schedule-puml.svg schedule-puml.png \
	      schedule-gnuplot.gp schedule-gnuplot.svg schedule-gnuplot.png

help:
	@echo "Targets:"
	@echo "  all        Build $(TARGET) (default; supports BUILD=release|debug)"
	@echo "  learn      Train network and save weights (EPOCHS=$(EPOCHS), INPUT=$(INPUT))"
	@echo "  test       Test trained network on $(INPUT) using $(WEIGHTS)"
	@echo "  charts     Export PlantUML & Gnuplot charts and render SVGs"
	@echo "  format     Format source files with clang-format"
	@echo "  clean      Remove build directory and binary"
	@echo "  distclean  Remove build artifacts and generated chart files"
	@echo ""
	@echo "Variables: CXX, BUILD=release|debug, INPUT, WEIGHTS, EPOCHS, MAXSTEPS"
