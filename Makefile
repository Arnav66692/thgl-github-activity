CXX = clang++
CXXFLAGS = -std=c++17 -O3 -Wall -Wextra -pedantic

work/baseline: baseline.cpp common.hpp
	mkdir -p work
	$(CXX) $(CXXFLAGS) baseline.cpp -o $@

work/replay: replay.cpp common.hpp history.hpp
	mkdir -p work
	$(CXX) $(CXXFLAGS) replay.cpp -o $@

work/score: replay.cpp common.hpp history.hpp scoring.hpp work/forest.inc
	$(CXX) $(CXXFLAGS) -DCOMPILED replay.cpp -o $@
