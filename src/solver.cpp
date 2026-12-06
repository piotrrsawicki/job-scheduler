// The MIT License (MIT)

// Copyright (c) 2026 Piotr Radosław Sawicki

// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:

// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.

// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// Implementation of Reinforcement Learning (Afterstate TD(lambda)) for
// resource-constrained task scheduling

#include <algorithm>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "solver.h"

// Constants for RL parameters and candidate move generation
constexpr double INTERMEDIATE_REWARD = 0.001;
constexpr double MIN_RANDOM_PROBABILITY = 0.05;
constexpr int MAX_PEER_SHIFTS_PER_TASK = 3;

// Global configuration instance (accessible from main.cpp via extern)
Config gConfig;

// Resource capacities: gResources[r] = capacity of resource r
std::vector<int> gResources;

// Tasks: gTasks[i] = {duration, startTime}
std::vector<task> gTasks;

// Direct precedence constraints [i][j] = 1 iff task i must be preceded by j
std::vector<std::vector<int>> gDirectTimeConstraints;

// Sparse DAG structures and bitset transitive closure built once per instance
std::vector<std::vector<size_t>> gDirectPreds;
std::vector<std::vector<size_t>> gDirectSuccs;
std::vector<std::vector<size_t>> gTransSuccs; // transitive successors in gTopoOrder
std::vector<std::vector<uint64_t>> gTransReach; // gTransReach[pred] bit i == 1 iff pred ->* i
std::vector<size_t> gTopoOrder;
std::vector<int> gCachedTailLength;

// Best valid schedule found during run() for graph export
std::vector<task> gBestSchedule;
double gBestScheduleCost = std::numeric_limits<double>::max();

// Resource demands: gResourceConstraints[r][task]
std::vector<std::vector<int>> gResourceConstraints;
// Non-zero resource demands per task: gTaskRes[task] = {(resIdx, demand), ...}
std::vector<std::vector<std::pair<size_t, int>>> gTaskRes;

// Cached initial metrics
int gCachedInitialMakespan = 1;
double gInitialResourceUsage = 0.0;
double gLastComputedCost = 0.0;

// Problem dimensions
size_t gNres = 0;
size_t gNtasks = 0;

// Per-epoch statistics
std::list<struct stat_element> gAverageCostPerEpoch;
std::list<struct stat_element> gFinalCostPerEpoch;
std::list<struct stat_element> gSSEperEpoch;
std::list<struct stat_element> gSolveTimeperEpoch;

// Neural network state (single-output afterstate value network V(s))
struct NeuralNetwork {
	static constexpr size_t NUM_OUTPUT_NEURONS = 1;
	static constexpr size_t NUM_INPUT_NEURONS = 12;
	static constexpr size_t NUM_HIDDEN_NEURONS = 30;
	static constexpr size_t MAX_UNITS = 50;
	static constexpr double BIAS = 1.0;

	static_assert(NUM_INPUT_NEURONS < MAX_UNITS, "NUM_INPUT_NEURONS must be < MAX_UNITS");
	static_assert(NUM_HIDDEN_NEURONS < MAX_UNITS, "NUM_HIDDEN_NEURONS must be < MAX_UNITS");
	static_assert(NUM_OUTPUT_NEURONS <= MAX_UNITS, "NUM_OUTPUT_NEURONS must be <= MAX_UNITS");

	double x[MAX_UNITS] = {};             // input vector
	double h[MAX_UNITS] = {};             // hidden layer output values
	double y[MAX_UNITS] = {};             // output layer (y[0] = V(s))
	double w[MAX_UNITS][MAX_UNITS] = {};  // hidden -> output layer weights
	double v[MAX_UNITS][MAX_UNITS] = {};  // input -> hidden layer weights

	double ew[MAX_UNITS][MAX_UNITS] = {}; // output layer eligibility trace
	double ev[MAX_UNITS][MAX_UNITS] = {}; // hidden layer eligibility trace
};

NeuralNetwork gNet;

// -----------------------------------------------------------------------------
// Portable C++17 bitset helpers
// -----------------------------------------------------------------------------

static inline int ctz64(uint64_t bits)
{
#if defined(__GNUC__) || defined(__clang__)
	return __builtin_ctzll(bits);
#else
	int count = 0;
	while ((bits & 1ULL) == 0ULL) {
		bits >>= 1;
		count++;
	}
	return count;
#endif
}

static inline int clz64(uint64_t bits)
{
#if defined(__GNUC__) || defined(__clang__)
	return __builtin_clzll(bits);
#else
	int count = 0;
	while ((bits & (1ULL << 63)) == 0ULL) {
		bits <<= 1;
		count++;
	}
	return count;
#endif
}

static inline int popcount64(uint64_t bits)
{
#if defined(__GNUC__) || defined(__clang__)
	return __builtin_popcountll(bits);
#else
	int count = 0;
	while (bits != 0ULL) {
		bits &= (bits - 1ULL);
		count++;
	}
	return count;
#endif
}

static inline int find_first_set_bit(const std::vector<uint64_t> &bitset, int span)
{
	const size_t words = (static_cast<size_t>(span) + 63) / 64;
	for (size_t word_idx = 0; word_idx < words; word_idx++) {
		if (bitset[word_idx] != 0ULL) {
			return static_cast<int>(word_idx * 64) + ctz64(bitset[word_idx]);
		}
	}
	return -1;
}

static inline int find_last_set_bit(const std::vector<uint64_t> &bitset, int span)
{
	const size_t words = (static_cast<size_t>(span) + 63) / 64;
	for (size_t idx = words; idx > 0; idx--) {
		size_t word_idx = idx - 1;
		if (bitset[word_idx] != 0ULL) {
			return static_cast<int>(word_idx * 64) + (63 - clz64(bitset[word_idx]));
		}
	}
	return -1;
}

static inline int count_set_bits_before(const std::vector<uint64_t> &bitset, int pos)
{
	if (pos <= 0)
		return 0;
	const size_t full_words = static_cast<size_t>(pos) >> 6;
	const int rem_bits = pos & 63;
	int count = 0;
	for (size_t word_idx = 0; word_idx < full_words; word_idx++) {
		count += popcount64(bitset[word_idx]);
	}
	if (rem_bits > 0) {
		const uint64_t mask = (1ULL << rem_bits) - 1ULL;
		count += popcount64(bitset[full_words] & mask);
	}
	return count;
}

// -----------------------------------------------------------------------------
// Reusable incremental schedule profile
// -----------------------------------------------------------------------------

struct ScheduleProfile {
	int endTime = 0; // Active span [0, endTime)
	double sumCap = 0.0;
	std::vector<double> invCap;

	// Per-tick arrays (sized to >= endTime; entries >= endTime stay zeroed at rest)
	std::vector<int> usage;        // [endTime * Nres]
	std::vector<int> activeCount;  // [endTime]
	std::vector<uint64_t> violBitset;
	std::vector<uint64_t> idleBitset;

	// Incremental running sums across [0, endTime)
	double sumFreeCap = 0.0;
	double sumFreeFrac = 0.0;
	double sumFreeFracSq = 0.0;
	double totalUsage = 0.0;
	double sumExcessFrac = 0.0;
	int sumViolResPairs = 0;
	int numberOfViolated = 0;
	int idleTicks = 0;

	// Scratch buffers for O(N*R + T*R) full rebuild
	std::vector<int> activeDiff;
	std::vector<int> usageDiff;
	std::vector<int> curUsage;
};

struct AfterstateEval {
	bool isTerminal = false;
	double cost = 0.0;
	double value = 0.0; // exact -cost if terminal, else -INTERMEDIATE_REWARD + gamma * V(s')
};

// -----------------------------------------------------------------------------
// Display & I/O helpers
// -----------------------------------------------------------------------------

void show_tasks(void)
{
	if (gConfig.showText) {
		std::cout << "Tasks parameters:" << std::endl;
		for (size_t i = 0; i < gNtasks; i++)
			std::cout << "   No." << i << " start: " << gTasks[i].startTime << " duration: " << gTasks[i].duration << std::endl;
	}

	if (gConfig.showGraphics) {
		std::cout << "Graphics representation of schedule" << std::endl;
		for (size_t i = 0; i < gNtasks; i++) {
			for (int j = 0; j < gTasks[i].startTime; j++)
				std::cout << " ";

			for (int j = 0; j < gTasks[i].duration; j++)
				std::cout << "#";

			std::cout << std::endl;
		}
	}
}

static bool read_next_data_line(std::ifstream &in_file, std::string &line)
{
	while (std::getline(in_file, line)) {
		const size_t comment_pos = line.find('#');
		if (comment_pos != std::string::npos) {
			line.erase(comment_pos);
		}
		for (char ch : line) {
			if (!std::isspace(static_cast<unsigned char>(ch))) {
				return true;
			}
		}
	}
	return false;
}

static bool parse_strict_int(const std::string &token, int &out_val)
{
	errno = 0;
	char *end_ptr = nullptr;
	long val = std::strtol(token.c_str(), &end_ptr, 10);
	if (errno != 0 || end_ptr == token.c_str() || *end_ptr != '\0' || val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) {
		return false;
	}
	out_val = static_cast<int>(val);
	return true;
}

void load_from_file(const char *filename)
{
	std::ifstream in_file(filename, std::ios::in);
	if (!in_file) {
		std::cerr << "Input file not found!" << std::endl;
		exit(1);
	}

	std::string line;
	if (!read_next_data_line(in_file, line)) {
		std::cerr << "Error: Empty input file!" << std::endl;
		exit(1);
	}

	{
		std::istringstream header_ss(line);
		std::string tok_tasks, tok_res, extra;
		int n_tasks_val = 0, n_res_val = 0;
		if (!(header_ss >> tok_tasks >> tok_res) || (header_ss >> extra) || !parse_strict_int(tok_tasks, n_tasks_val) ||
			!parse_strict_int(tok_res, n_res_val) || n_tasks_val <= 0 || n_res_val <= 0) {
			std::cerr << "Error: Invalid task or resource count in input file!" << std::endl;
			exit(1);
		}
		gNtasks = static_cast<size_t>(n_tasks_val);
		gNres = static_cast<size_t>(n_res_val);
	}

	gResources.resize(gNres);
	gTasks.resize(gNtasks);

	gDirectTimeConstraints.assign(gNtasks, std::vector<int>(gNtasks, 0));
	gResourceConstraints.assign(gNres, std::vector<int>(gNtasks, 0));

	for (size_t k = 0; k < gNtasks; k++) {
		if (!read_next_data_line(in_file, line)) {
			std::cerr << "Error: Unexpected EOF while reading task " << k << std::endl;
			exit(1);
		}

		std::istringstream iss(line);
		std::string token;
		int duration = 0;

		if (!(iss >> token) || !parse_strict_int(token, duration) || duration < 0) {
			std::cerr << "Error: Invalid duration for task " << k << std::endl;
			exit(1);
		}
		gTasks[k].duration = duration;
		gTasks[k].startTime = -1;

		while (iss >> token) {
			int pred = -1;
			if (!parse_strict_int(token, pred) || pred < 0 || static_cast<size_t>(pred) >= gNtasks) {
				std::cerr << "Error: Invalid predecessor '" << token << "' for task " << k << std::endl;
				exit(1);
			}
			if (static_cast<size_t>(pred) == k) {
				std::cerr << "Error: Self-dependency detected for task " << k << std::endl;
				exit(1);
			}
			gDirectTimeConstraints[k][static_cast<size_t>(pred)] = 1;
		}
	}

	for (size_t k = 0; k < gNres; k++) {
		if (!read_next_data_line(in_file, line)) {
			std::cerr << "Error: Unexpected EOF while reading resource " << k << std::endl;
			exit(1);
		}

		std::istringstream iss(line);
		std::string token;
		int cap = 0;
		if (!(iss >> token) || !parse_strict_int(token, cap) || cap <= 0) {
			std::cerr << "Error: Invalid capacity for resource " << k << std::endl;
			exit(1);
		}
		gResources[k] = cap;

		for (size_t l = 0; l < gNtasks; l++) {
			int dem = 0;
			if (!(iss >> token) || !parse_strict_int(token, dem) || dem < 0) {
				std::cerr << "Error: Invalid resource demand at (" << k << ", " << l << ")" << std::endl;
				exit(1);
			}
			if (dem > gResources[k]) {
				std::cerr << "Error: Task " << l << " requires more of resource " << k << " (" << dem << ") than available capacity (" << gResources[k]
					  << ")!" << std::endl;
				exit(1);
			}
			gResourceConstraints[k][l] = dem;
		}

		if (iss >> token) {
			std::cerr << "Error: Unexpected extra token '" << token << "' on resource " << k << " line" << std::endl;
			exit(1);
		}
	}

	in_file.close();

	// Invalidate DAG and caches until time_constr_schedule runs
	gDirectPreds.clear();
	gDirectSuccs.clear();
	gTransSuccs.clear();
	gTransReach.clear();
	gTopoOrder.clear();
	gCachedTailLength.clear();
	gTaskRes.clear();
	gBestSchedule.clear();
	gBestScheduleCost = std::numeric_limits<double>::max();
}

void finalize(void)
{
}

static void show_direct_constraints(void)
{
	std::cout << "Time constraints" << std::endl;
	for (size_t i = 0; i < gNtasks; i++) {
		for (size_t j = 0; j < gNtasks; j++)
			std::cout << gDirectTimeConstraints[i][j];
		std::cout << std::endl;
	}
}

void show_constraints(void)
{
	if (gTransReach.size() != gNtasks) {
		show_direct_constraints();
		return;
	}
	std::cout << "Time constraints" << std::endl;
	for (size_t i = 0; i < gNtasks; i++) {
		const size_t word_idx = i >> 6;
		const uint64_t bit = 1ULL << (i & 63);
		for (size_t j = 0; j < gNtasks; j++) {
			std::cout << (((gTransReach[j][word_idx] & bit) != 0ULL) ? 1 : 0);
		}
		std::cout << std::endl;
	}
}

// -----------------------------------------------------------------------------
// Sparse DAG construction, O(E * N/64) bitset transitive closure, and caches
// -----------------------------------------------------------------------------

static void build_dag_and_caches(void)
{
	gDirectPreds.assign(gNtasks, {});
	gDirectSuccs.assign(gNtasks, {});
	std::vector<int> indeg(gNtasks, 0);

	for (size_t i = 0; i < gNtasks; i++) {
		for (size_t j = 0; j < gNtasks; j++) {
			if (gDirectTimeConstraints[i][j] == 1) {
				gDirectPreds[i].push_back(j);
				gDirectSuccs[j].push_back(i);
				indeg[i]++;
			}
		}
	}

	// Kahn's topological sort + cycle detection in O(N + E)
	gTopoOrder.clear();
	gTopoOrder.reserve(gNtasks);
	std::vector<size_t> queue;
	queue.reserve(gNtasks);
	for (size_t i = 0; i < gNtasks; i++) {
		if (indeg[i] == 0)
			queue.push_back(i);
	}

	for (size_t head = 0; head < queue.size(); head++) {
		size_t u = queue[head];
		gTopoOrder.push_back(u);
		for (size_t succ : gDirectSuccs[u]) {
			if (--indeg[succ] == 0)
				queue.push_back(succ);
		}
	}

	if (gTopoOrder.size() != gNtasks) {
		std::cerr << "Error: Cycle detected in time constraints!" << std::endl;
		exit(1);
	}

	// Bitset transitive closure in reverse topoOrder: O(E * N/64)
	const size_t words = (gNtasks + 63) / 64;
	gTransReach.assign(gNtasks, std::vector<uint64_t>(words, 0ULL));
	for (auto it = gTopoOrder.rbegin(); it != gTopoOrder.rend(); ++it) {
		size_t u = *it;
		for (size_t succ : gDirectSuccs[u]) {
			gTransReach[u][succ >> 6] |= (1ULL << (succ & 63));
			for (size_t word_idx = 0; word_idx < words; word_idx++) {
				gTransReach[u][word_idx] |= gTransReach[succ][word_idx];
			}
		}
	}

	// Store transitive successors of each task u ALREADY sorted in topoOrder
	gTransSuccs.assign(gNtasks, {});
	for (size_t u = 0; u < gNtasks; u++) {
		for (size_t cand : gTopoOrder) {
			if (((gTransReach[u][cand >> 6] >> (cand & 63)) & 1ULL) != 0ULL) {
				gTransSuccs[u].push_back(cand);
			}
		}
	}

	// Critical tail length (longest precedence path strictly after task u)
	gCachedTailLength.assign(gNtasks, 0);
	for (auto it = gTopoOrder.rbegin(); it != gTopoOrder.rend(); ++it) {
		size_t u = *it;
		int max_tail = 0;
		for (size_t succ : gDirectSuccs[u]) {
			max_tail = std::max(max_tail, gTasks[succ].duration + gCachedTailLength[succ]);
		}
		gCachedTailLength[u] = max_tail;
	}

	// Non-zero resource demands per task
	gTaskRes.assign(gNtasks, {});
	for (size_t i = 0; i < gNtasks; i++) {
		for (size_t r = 0; r < gNres; r++) {
			int dem = gResourceConstraints[r][i];
			if (dem > 0) {
				gTaskRes[i].push_back({ r, dem });
			}
		}
	}
}

static int compute_makespan(void)
{
	int end_time = 0;
	for (size_t i = 0; i < gNtasks; i++) {
		int task_end = gTasks[i].startTime + gTasks[i].duration;
		if (task_end > end_time)
			end_time = task_end;
	}
	return end_time;
}

static void schedule_all_earliest(void)
{
	if (gTopoOrder.size() != gNtasks) {
		build_dag_and_caches();
	}

	for (size_t task_idx : gTopoOrder) {
		int earliest_start = 0;
		for (size_t pred : gDirectPreds[task_idx]) {
			int pred_end = gTasks[pred].startTime + gTasks[pred].duration;
			if (pred_end > earliest_start)
				earliest_start = pred_end;
		}
		gTasks[task_idx].startTime = earliest_start;
	}
}

void time_constr_schedule(void)
{
	if (gConfig.verbose) {
		show_direct_constraints();
	}

	build_dag_and_caches();

	if (gConfig.verbose) {
		show_constraints();
	}

	schedule_all_earliest();
	gCachedInitialMakespan = std::max(1, compute_makespan());

	if (gConfig.verbose) {
		show_tasks();
	}
}

void copy_schedule(const std::vector<task> &from, std::vector<task> &to)
{
	to = from;
}

// -----------------------------------------------------------------------------
// Incremental ScheduleProfile maintenance & exact state feature extraction
// -----------------------------------------------------------------------------

static inline void remove_tick_from_sums(ScheduleProfile &prof, int t)
{
	const size_t row = static_cast<size_t>(t) * gNres;
	const size_t word_idx = static_cast<size_t>(t) >> 6;
	const uint64_t bit = 1ULL << (t & 63);

	if (prof.activeCount[t] == 0) {
		prof.idleTicks--;
		prof.idleBitset[word_idx] &= ~bit;
		prof.sumFreeCap -= prof.sumCap;
		prof.sumFreeFrac -= static_cast<double>(gNres);
		prof.sumFreeFracSq -= static_cast<double>(gNres);
		prof.totalUsage -= static_cast<double>(gNres);
		return;
	}

	bool is_viol = false;
	for (size_t r = 0; r < gNres; r++) {
		const double used = static_cast<double>(prof.usage[row + r]);
		const double cap = static_cast<double>(gResources[r]);
		const double inv_cap = prof.invCap[r];
		const double ratio = used * inv_cap;

		if (used < cap) {
			const double free_at = cap - used;
			const double free_frac = free_at * inv_cap;
			prof.sumFreeCap -= free_at;
			prof.sumFreeFrac -= free_frac;
			prof.sumFreeFracSq -= free_frac * free_frac;
		}
		if (used > cap) {
			prof.totalUsage -= ratio;
			prof.sumExcessFrac -= (ratio - 1.0);
			prof.sumViolResPairs--;
			is_viol = true;
		} else {
			prof.totalUsage -= 1.0;
		}
	}

	if (is_viol) {
		prof.numberOfViolated--;
		prof.violBitset[word_idx] &= ~bit;
	}
}

static inline void add_tick_to_sums(ScheduleProfile &prof, int t)
{
	const size_t row = static_cast<size_t>(t) * gNres;
	const size_t word_idx = static_cast<size_t>(t) >> 6;
	const uint64_t bit = 1ULL << (t & 63);

	if (prof.activeCount[t] == 0) {
		prof.idleTicks++;
		prof.idleBitset[word_idx] |= bit;
		prof.sumFreeCap += prof.sumCap;
		prof.sumFreeFrac += static_cast<double>(gNres);
		prof.sumFreeFracSq += static_cast<double>(gNres);
		prof.totalUsage += static_cast<double>(gNres);
		return;
	}

	bool is_viol = false;
	for (size_t r = 0; r < gNres; r++) {
		const double used = static_cast<double>(prof.usage[row + r]);
		const double cap = static_cast<double>(gResources[r]);
		const double inv_cap = prof.invCap[r];
		const double ratio = used * inv_cap;

		if (used < cap) {
			const double free_at = cap - used;
			const double free_frac = free_at * inv_cap;
			prof.sumFreeCap += free_at;
			prof.sumFreeFrac += free_frac;
			prof.sumFreeFracSq += free_frac * free_frac;
		}
		if (used > cap) {
			prof.totalUsage += ratio;
			prof.sumExcessFrac += (ratio - 1.0);
			prof.sumViolResPairs++;
			is_viol = true;
		} else {
			prof.totalUsage += 1.0;
		}
	}

	if (is_viol) {
		prof.numberOfViolated++;
		prof.violBitset[word_idx] |= bit;
	}
}

static void ensure_profile_span(ScheduleProfile &prof, int new_span)
{
	if (new_span <= prof.endTime)
		return;

	const size_t new_size = static_cast<size_t>(new_span);
	const size_t new_words = (new_size + 63) / 64;

	if (prof.activeCount.size() < new_size) {
		prof.activeCount.resize(new_size, 0);
		prof.usage.resize(new_size * gNres, 0);
	}
	if (prof.violBitset.size() < new_words) {
		prof.violBitset.resize(new_words, 0ULL);
		prof.idleBitset.resize(new_words, 0ULL);
	}

	// Newly exposed ticks [prof.endTime, newSpan) start with activeCount == 0 (idle)
	for (int t = prof.endTime; t < new_span; t++) {
		prof.idleBitset[static_cast<size_t>(t) >> 6] |= (1ULL << (t & 63));
	}

	const int added = new_span - prof.endTime;
	prof.idleTicks += added;
	prof.sumFreeCap += static_cast<double>(added) * prof.sumCap;
	prof.sumFreeFrac += static_cast<double>(added) * static_cast<double>(gNres);
	prof.sumFreeFracSq += static_cast<double>(added) * static_cast<double>(gNres);
	prof.totalUsage += static_cast<double>(added) * static_cast<double>(gNres);
	prof.endTime = new_span;
}

// Build ScheduleProfile from scratch in O(N*R + T*R) using difference arrays.
// Returns true iff the schedule has zero resource violations.
static bool build_schedule_profile(ScheduleProfile &prof)
{
	prof.invCap.resize(gNres);
	prof.sumCap = 0.0;
	for (size_t r = 0; r < gNres; r++) {
		prof.sumCap += static_cast<double>(gResources[r]);
		prof.invCap[r] = 1.0 / static_cast<double>(gResources[r]);
	}

	const int end_time = compute_makespan();
	prof.endTime = end_time;
	prof.sumFreeCap = 0.0;
	prof.sumFreeFrac = 0.0;
	prof.sumFreeFracSq = 0.0;
	prof.totalUsage = 0.0;
	prof.sumExcessFrac = 0.0;
	prof.sumViolResPairs = 0;
	prof.numberOfViolated = 0;
	prof.idleTicks = 0;

	if (end_time <= 0 || gNres == 0) {
		prof.activeCount.clear();
		prof.usage.clear();
		prof.violBitset.clear();
		prof.idleBitset.clear();
		return true;
	}

	const size_t span_size = static_cast<size_t>(end_time);
	const size_t words = (span_size + 63) / 64;

	prof.activeCount.assign(span_size, 0);
	prof.usage.assign(span_size * gNres, 0);
	prof.violBitset.assign(words, 0ULL);
	prof.idleBitset.assign(words, 0ULL);

	prof.activeDiff.assign(span_size + 1, 0);
	prof.usageDiff.assign((span_size + 1) * gNres, 0);

	for (size_t k = 0; k < gNtasks; k++) {
		if (gTasks[k].duration <= 0)
			continue;
		int s = std::max(0, gTasks[k].startTime);
		int f = std::min(end_time, gTasks[k].startTime + gTasks[k].duration);
		if (s >= f)
			continue;
		prof.activeDiff[s] += 1;
		prof.activeDiff[f] -= 1;
		const size_t s_row = static_cast<size_t>(s) * gNres;
		const size_t f_row = static_cast<size_t>(f) * gNres;
		for (const auto &rd : gTaskRes[k]) {
			prof.usageDiff[s_row + rd.first] += rd.second;
			prof.usageDiff[f_row + rd.first] -= rd.second;
		}
	}

	prof.curUsage.assign(gNres, 0);
	int cur_active = 0;

	for (int t = 0; t < end_time; t++) {
		cur_active += prof.activeDiff[t];
		prof.activeCount[t] = cur_active;
		const size_t row = static_cast<size_t>(t) * gNres;
		for (size_t r = 0; r < gNres; r++) {
			prof.curUsage[r] += prof.usageDiff[row + r];
			prof.usage[row + r] = prof.curUsage[r];
		}
		add_tick_to_sums(prof, t);
	}

	return prof.numberOfViolated == 0;
}

// Extract exact post-delete_slack state features into gNet.x[0..NUM_INPUT_NEURONS-1]
// in O(gNres + span/64) and return the normalized schedule cost.
static double extract_state_features(const ScheduleProfile &prof)
{
	const int eff_end_time = prof.endTime - prof.idleTicks;
	if (eff_end_time <= 0 || gNres == 0) {
		for (size_t i = 0; i < NeuralNetwork::NUM_INPUT_NEURONS; i++)
			gNet.x[i] = 0.0;
		gNet.x[NeuralNetwork::NUM_INPUT_NEURONS] = NeuralNetwork::BIAS;
		return 0.0;
	}

	const double eff_end_d = static_cast<double>(eff_end_time);
	const double idle_d = static_cast<double>(prof.idleTicks);
	const double nres_d = static_cast<double>(gNres);

	const double eff_free_cap = std::max(0.0, prof.sumFreeCap - idle_d * prof.sumCap);
	const double eff_sum_frac = std::max(0.0, prof.sumFreeFrac - idle_d * nres_d);
	const double eff_sum_frac_sq = std::max(0.0, prof.sumFreeFracSq - idle_d * nres_d);
	const double eff_total_usage = std::max(0.0, prof.totalUsage - idle_d * nres_d);
	const double eff_excess = std::max(0.0, prof.sumExcessFrac);

	const double samples = nres_d * eff_end_d;
	const double free_mean = eff_sum_frac / samples;
	const double free_var = std::max(0.0, (eff_sum_frac_sq / samples) - (free_mean * free_mean));
	const double free_total = (prof.sumCap > 0.0) ? (eff_free_cap / (prof.sumCap * eff_end_d)) : 0.0;

	const double cost = (gInitialResourceUsage > 0.0) ? (eff_total_usage / gInitialResourceUsage) : 0.0;

	int first_viol = -1;
	int eff_first_viol = -1;
	int eff_last_viol = -1;
	double first_viol_severity = 0.0;

	if (prof.numberOfViolated > 0) {
		first_viol = find_first_set_bit(prof.violBitset, prof.endTime);
		const int last_viol = find_last_set_bit(prof.violBitset, prof.endTime);
		eff_first_viol = first_viol - count_set_bits_before(prof.idleBitset, first_viol);
		eff_last_viol = last_viol - count_set_bits_before(prof.idleBitset, last_viol);

		const size_t viol_row = static_cast<size_t>(first_viol) * gNres;
		double row_excess = 0.0;
		for (size_t r = 0; r < gNres; r++) {
			const double ratio = static_cast<double>(prof.usage[viol_row + r]) * prof.invCap[r];
			if (ratio > 1.0)
				row_excess += (ratio - 1.0);
		}
		row_excess /= nres_d;
		first_viol_severity = row_excess / (1.0 + row_excess);
	}

	const double norm_first_viol = (eff_first_viol == -1) ? 0.0 : static_cast<double>(eff_end_time - eff_first_viol) / eff_end_d;
	const double makespan_expansion = std::clamp(static_cast<double>(eff_end_time - gCachedInitialMakespan) / eff_end_d, 0.0, 1.0);
	const double viol_spread = (eff_first_viol == -1) ? 0.0 : static_cast<double>(eff_last_viol - eff_first_viol + 1) / eff_end_d;
	const double mean_excess_on_viol = (prof.sumViolResPairs > 0) ? (eff_excess / (eff_excess + static_cast<double>(prof.sumViolResPairs))) : 0.0;
	const double viol_res_frac = static_cast<double>(prof.sumViolResPairs) / samples;
	const double total_excess_norm = (gInitialResourceUsage > 0.0) ? (eff_excess / (eff_excess + gInitialResourceUsage)) : 0.0;

	// State feature vector gNet.x[0..11]
	gNet.x[0] = free_mean;
	gNet.x[1] = free_var;
	gNet.x[2] = free_total;
	gNet.x[3] = static_cast<double>(prof.numberOfViolated) / eff_end_d;
	gNet.x[4] = norm_first_viol;
	gNet.x[5] = cost;
	gNet.x[6] = makespan_expansion;
	gNet.x[7] = viol_spread;
	gNet.x[8] = mean_excess_on_viol;
	gNet.x[9] = viol_res_frac;
	gNet.x[10] = total_excess_norm;
	gNet.x[11] = first_viol_severity;
	gNet.x[NeuralNetwork::NUM_INPUT_NEURONS] = NeuralNetwork::BIAS;

	return cost;
}

// -----------------------------------------------------------------------------
// Fast move_task O(|S| * d_in) and delete_slack O(N + T)
// -----------------------------------------------------------------------------

void move_task(int task_id, int step)
{
	if (task_id < 0 || static_cast<size_t>(task_id) >= gNtasks) {
		std::cerr << "Error: move_task taskID out of range: " << task_id << std::endl;
		exit(1);
	}

	const size_t idx = static_cast<size_t>(task_id);
	int min_start = 0;
	for (size_t pred : gDirectPreds[idx]) {
		int pred_end = gTasks[pred].startTime + gTasks[pred].duration;
		if (pred_end > min_start)
			min_start = pred_end;
	}

	gTasks[idx].startTime = std::max(min_start, gTasks[idx].startTime + step);

	// transSuccs[idx] is already sorted in topological order
	for (size_t succ : gTransSuccs[idx]) {
		int earliest = 0;
		for (size_t pred : gDirectPreds[succ]) {
			int pred_end = gTasks[pred].startTime + gTasks[pred].duration;
			if (pred_end > earliest)
				earliest = pred_end;
		}
		gTasks[succ].startTime = earliest;
	}
}

void delete_slack(void)
{
	const int end_time = compute_makespan();
	if (end_time <= 0)
		return;

	static std::vector<int> diff;
	static std::vector<int> shift_left;
	diff.assign(static_cast<size_t>(end_time) + 1, 0);

	for (size_t i = 0; i < gNtasks; i++) {
		if (gTasks[i].duration <= 0)
			continue;
		int s = std::max(0, gTasks[i].startTime);
		int f = std::min(end_time, gTasks[i].startTime + gTasks[i].duration);
		if (s < f) {
			diff[s]++;
			diff[f]--;
		}
	}

	shift_left.resize(static_cast<size_t>(end_time) + 1);
	int active = 0;
	int idle_accum = 0;
	for (int t = 0; t < end_time; t++) {
		shift_left[t] = idle_accum;
		active += diff[t];
		if (active == 0)
			idle_accum++;
	}
	shift_left[end_time] = idle_accum;

	if (idle_accum == 0)
		return;

	for (size_t i = 0; i < gNtasks; i++) {
		int s = std::max(0, gTasks[i].startTime);
		gTasks[i].startTime -= shift_left[std::min(s, end_time)];
	}
}

// -----------------------------------------------------------------------------
// Expanded candidate move generator
// -----------------------------------------------------------------------------

static std::vector<CandidateMove> find_candidate_moves(const ScheduleProfile &prof)
{
	std::vector<CandidateMove> moves;
	if (prof.numberOfViolated == 0 || prof.endTime <= 0 || gNres == 0)
		return moves;

	const int end_time = prof.endTime;
	const int viol_time = find_first_set_bit(prof.violBitset, end_time);
	if (viol_time == -1)
		return moves;

	// Collect all active tasks at violTime that consume an overloaded resource
	const size_t viol_row = static_cast<size_t>(viol_time) * gNres;
	std::vector<size_t> viol_tasks;
	for (size_t task_idx = 0; task_idx < gNtasks; task_idx++) {
		if (gTasks[task_idx].startTime <= viol_time && gTasks[task_idx].startTime + gTasks[task_idx].duration > viol_time) {
			for (const auto &rd : gTaskRes[task_idx]) {
				if (prof.usage[viol_row + rd.first] > gResources[rd.first]) {
					viol_tasks.push_back(task_idx);
					break;
				}
			}
		}
	}

	if (viol_tasks.empty())
		return moves;

	// Pre-sort peer finish times for shift-past-peer candidate generation
	std::vector<std::pair<int, size_t>> peer_ends;
	peer_ends.reserve(viol_tasks.size());
	for (size_t peer : viol_tasks) {
		peer_ends.push_back({ gTasks[peer].startTime + gTasks[peer].duration, peer });
	}
	std::sort(peer_ends.begin(), peer_ends.end());

	static std::vector<int> other_usage;
	static std::vector<uint8_t> uses_res;
	uses_res.resize(gNres);

	std::vector<int> shifts;
	shifts.reserve(8);

	for (size_t v_idx : viol_tasks) {
		const int start_time = gTasks[v_idx].startTime;
		const int dur = gTasks[v_idx].duration;

		std::fill(uses_res.begin(), uses_res.end(), 0);
		for (const auto &rd : gTaskRes[v_idx]) {
			uses_res[rd.first] = 1;
		}

		// Build otherUsage excluding vIdx and its transitive successors,
		// updating only resources that vIdx actually requires.
		other_usage.assign(prof.usage.begin(), prof.usage.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(end_time) * gNres));

		auto subtract_task = [&](size_t tid) {
			if (gTasks[tid].duration <= 0)
				return;
			int s = std::max(0, gTasks[tid].startTime);
			int f = std::min(end_time, gTasks[tid].startTime + gTasks[tid].duration);
			for (const auto &rd : gTaskRes[tid]) {
				if (!uses_res[rd.first])
					continue;
				for (int t = s; t < f; t++) {
					other_usage[static_cast<size_t>(t) * gNres + rd.first] -= rd.second;
				}
			}
		};

		subtract_task(v_idx);
		for (size_t succ : gTransSuccs[v_idx]) {
			subtract_task(succ);
		}

		auto can_place_at_time = [&](int t_time) -> bool {
			if (t_time < 0)
				return false;
			if (t_time >= end_time)
				return true;
			const size_t row = static_cast<size_t>(t_time) * gNres;
			for (const auto &rd : gTaskRes[v_idx]) {
				if (other_usage[row + rd.first] + rd.second > gResources[rd.first]) {
					return false;
				}
			}
			return true;
		};

		int min_start = 0;
		for (size_t pred : gDirectPreds[v_idx]) {
			int pred_end = gTasks[pred].startTime + gTasks[pred].duration;
			if (pred_end > min_start)
				min_start = pred_end;
		}

		shifts.clear();
		auto add_shift = [&](int sh) {
			if (sh == 0)
				return;
			if (start_time + sh < min_start)
				return;
			if (std::find(shifts.begin(), shifts.end(), sh) == shifts.end()) {
				shifts.push_back(sh);
			}
		};

		// 1. Earliest feasible backward slot
		for (int t = start_time - 1; t >= min_start;) {
			int failed_time = -1;
			for (int t_time = t; t_time < t + dur; t_time++) {
				if (!can_place_at_time(t_time)) {
					failed_time = t_time;
					break;
				}
			}
			if (failed_time == -1) {
				add_shift(t - start_time);
				break;
			}
			t = failed_time - dur;
		}

		// 2. Earliest feasible forward slot
		int first_forward_start = -1;
		for (int t = start_time + 1; t <= end_time;) {
			int failed_time = -1;
			for (int t_time = t + dur - 1; t_time >= t; t_time--) {
				if (!can_place_at_time(t_time)) {
					failed_time = t_time;
					break;
				}
			}
			if (failed_time == -1) {
				first_forward_start = t;
				add_shift(t - start_time);
				break;
			}
			t = failed_time + 1;
		}

		// 3. Second distinct feasible forward gap (skip past the open region of the first gap)
		if (first_forward_start != -1 && first_forward_start < end_time) {
			int barrier = -1;
			for (int t_time = first_forward_start + dur; t_time < end_time; t_time++) {
				if (!can_place_at_time(t_time)) {
					barrier = t_time;
					break;
				}
			}
			if (barrier != -1) {
				for (int t = barrier + 1; t <= end_time;) {
					int failed_time = -1;
					for (int t_time = t + dur - 1; t_time >= t; t_time--) {
						if (!can_place_at_time(t_time)) {
							failed_time = t_time;
							break;
						}
					}
					if (failed_time == -1) {
						add_shift(t - start_time);
						break;
					}
					t = failed_time + 1;
				}
			}
		}

		// 4. Shift past conflicting peers (closest distinct finish times)
		int peer_added = 0;
		int last_peer_end = -1;
		for (const auto &pe : peer_ends) {
			if (pe.second == v_idx)
				continue;
			const int p_end = pe.first;
			if (p_end <= start_time || p_end >= end_time || p_end == last_peer_end)
				continue;
			last_peer_end = p_end;
			add_shift(p_end - start_time);
			if (++peer_added >= MAX_PEER_SHIFTS_PER_TASK)
				break;
		}

		for (int sh : shifts) {
			moves.push_back({ static_cast<int>(v_idx), sh, min_start });
		}
	}

	if (gConfig.verbose) {
		std::cout << "Candidate Moves (violTime=" << viol_time << ", count=" << moves.size() << ")" << std::endl;
		for (const auto &mv : moves) {
			std::cout << " task=" << mv.taskID << " shift=" << mv.shift << " start=" << gTasks[mv.taskID].startTime << std::endl;
		}
	}

	return moves;
}

// -----------------------------------------------------------------------------
// Neural network & TD(lambda) primitives
// -----------------------------------------------------------------------------

static std::mt19937 &random_engine(void)
{
	// Fixed seed (1) preserves deterministic behavior.
	thread_local std::mt19937 gen(1);
	return gen;
}

double random_double(double start, double end)
{
	std::uniform_real_distribution<double> dis(start, end);
	return dis(random_engine());
}

static size_t random_index(size_t count)
{
	std::uniform_int_distribution<size_t> dis(0, count - 1);
	return dis(random_engine());
}

static void reset_eligibility_traces(void)
{
	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		for (size_t k = 0; k < NeuralNetwork::NUM_OUTPUT_NEURONS; k++) {
			gNet.ew[j][k] = 0.0;
		}
	}
	for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
		for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
			gNet.ev[i][j] = 0.0;
		}
	}
}

void init_network(void)
{
	gNet.x[NeuralNetwork::NUM_INPUT_NEURONS] = NeuralNetwork::BIAS;
	gNet.h[NeuralNetwork::NUM_HIDDEN_NEURONS] = NeuralNetwork::BIAS;

	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		for (size_t k = 0; k < NeuralNetwork::NUM_OUTPUT_NEURONS; k++) {
			gNet.w[j][k] = random_double(-0.2, 0.2);
		}
	}

	for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
		for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
			gNet.v[i][j] = random_double(-0.2, 0.2);
		}
	}

	reset_eligibility_traces();
}

void save_network(const char *file_name)
{
	std::ofstream out_file(file_name, std::ios::out);
	if (!out_file) {
		std::cerr << "Error! Could not open file for writing: " << file_name << std::endl;
		exit(1);
	}

	out_file << NeuralNetwork::NUM_INPUT_NEURONS << " " << NeuralNetwork::NUM_HIDDEN_NEURONS << " " << NeuralNetwork::NUM_OUTPUT_NEURONS << "\n";
	out_file << std::setprecision(std::numeric_limits<double>::max_digits10);

	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		for (size_t k = 0; k < NeuralNetwork::NUM_OUTPUT_NEURONS; k++) {
			out_file << gNet.w[j][k] << "\n";
		}
	}

	for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
		for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
			out_file << gNet.v[i][j] << "\n";
		}
	}

	if (!out_file) {
		std::cerr << "Error! Failed while writing network weights to: " << file_name << std::endl;
		exit(1);
	}

	out_file.close();
}

void load_network(const char *file_name)
{
	std::ifstream in_file(file_name, std::ios::in);
	if (!in_file) {
		std::cerr << "Error! Could not open file for reading: " << file_name << std::endl;
		exit(1);
	}

	size_t loaded_input = 0;
	size_t loaded_hidden = 0;
	size_t loaded_output = 0;

	if (!(in_file >> loaded_input >> loaded_hidden >> loaded_output) || loaded_input != NeuralNetwork::NUM_INPUT_NEURONS ||
		loaded_hidden != NeuralNetwork::NUM_HIDDEN_NEURONS || loaded_output != NeuralNetwork::NUM_OUTPUT_NEURONS) {
		std::cerr << "Error! Loaded network dimensions mismatch (expected " << NeuralNetwork::NUM_INPUT_NEURONS << " " << NeuralNetwork::NUM_HIDDEN_NEURONS
			  << " " << NeuralNetwork::NUM_OUTPUT_NEURONS << ")!" << std::endl;
		exit(1);
	}

	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		for (size_t k = 0; k < NeuralNetwork::NUM_OUTPUT_NEURONS; k++) {
			if (!(in_file >> gNet.w[j][k])) {
				std::cerr << "Error! Unexpected EOF reading output weights." << std::endl;
				exit(1);
			}
		}
	}

	for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
		for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
			if (!(in_file >> gNet.v[i][j])) {
				std::cerr << "Error! Unexpected EOF reading hidden weights." << std::endl;
				exit(1);
			}
		}
	}

	in_file.close();

	gNet.x[NeuralNetwork::NUM_INPUT_NEURONS] = NeuralNetwork::BIAS;
	gNet.h[NeuralNetwork::NUM_HIDDEN_NEURONS] = NeuralNetwork::BIAS;
	reset_eligibility_traces();
}

void response(void)
{
	gNet.h[NeuralNetwork::NUM_HIDDEN_NEURONS] = NeuralNetwork::BIAS;
	gNet.x[NeuralNetwork::NUM_INPUT_NEURONS] = NeuralNetwork::BIAS;

	for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		double sum = 0.0;
		for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
			sum += gNet.x[i] * gNet.v[i][j];
		}
		gNet.h[j] = 1.0 / (1.0 + std::exp(-sum));
	}

	double out_sum = 0.0;
	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		out_sum += gNet.h[j] * gNet.w[j][0];
	}
	gNet.y[0] = out_sum; // Linear output for state value V(s)
}

static void temporal_difference_learning(double td_error)
{
	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		gNet.w[j][0] += gConfig.beta * td_error * gNet.ew[j][0];
	}

	for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
		for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
			gNet.v[i][j] += gConfig.alpha * td_error * gNet.ev[i][j];
		}
	}
}

static void update_eligibility_traces(void)
{
	const double decay = gConfig.gamma * gConfig.lambda;

	for (size_t j = 0; j <= NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		gNet.ew[j][0] = decay * gNet.ew[j][0] + gNet.h[j];
	}

	for (size_t j = 0; j < NeuralNetwork::NUM_HIDDEN_NEURONS; j++) {
		const double d_hidden = gNet.w[j][0] * gNet.h[j] * (1.0 - gNet.h[j]);
		for (size_t i = 0; i <= NeuralNetwork::NUM_INPUT_NEURONS; i++) {
			gNet.ev[i][j] = decay * gNet.ev[i][j] + d_hidden * gNet.x[i];
		}
	}
}

// -----------------------------------------------------------------------------
// Incremental afterstate evaluator V(s') with exact post-delete_slack metrics
// -----------------------------------------------------------------------------

static inline void apply_interval_delta(ScheduleProfile &prof, size_t tid, int s, int f, int sign)
{
	for (int t = s; t < f; t++) {
		remove_tick_from_sums(prof, t);
		prof.activeCount[t] += sign;
		const size_t row = static_cast<size_t>(t) * gNres;
		for (const auto &rd : gTaskRes[tid]) {
			prof.usage[row + rd.first] += sign * rd.second;
		}
		add_tick_to_sums(prof, t);
	}
}

// Incrementally shift task tid from [fromS, fromS+dur) to [toS, toS+dur),
// skipping any overlapping interval so small shifts of long tasks are O(|shift|).
static inline void apply_task_shift_delta(ScheduleProfile &prof, size_t tid, int from_s, int to_s)
{
	const int dur = gTasks[tid].duration;
	if (dur <= 0 || from_s == to_s)
		return;

	const int from_f = from_s + dur;
	const int to_f = to_s + dur;

	if (from_f <= to_s || to_f <= from_s) {
		// Disjoint intervals
		apply_interval_delta(prof, tid, from_s, from_f, -1);
		apply_interval_delta(prof, tid, to_s, to_f, +1);
	} else if (to_s > from_s) {
		// Shifted forward with overlap
		apply_interval_delta(prof, tid, from_s, to_s, -1);
		apply_interval_delta(prof, tid, from_f, to_f, +1);
	} else {
		// Shifted backward with overlap
		apply_interval_delta(prof, tid, to_f, from_f, -1);
		apply_interval_delta(prof, tid, to_s, from_s, +1);
	}
}

static AfterstateEval evaluate_afterstate(ScheduleProfile &prof, const CandidateMove &mv)
{
	static std::vector<std::pair<size_t, int>> saved_starts;
	saved_starts.clear();

	const size_t idx = static_cast<size_t>(mv.taskID);
	const int new_start = std::max(mv.minStart, gTasks[idx].startTime + mv.shift);
	if (new_start != gTasks[idx].startTime) {
		saved_starts.push_back({ idx, gTasks[idx].startTime });
		gTasks[idx].startTime = new_start;
	}

	for (size_t succ : gTransSuccs[idx]) {
		int earliest = 0;
		for (size_t pred : gDirectPreds[succ]) {
			int pred_end = gTasks[pred].startTime + gTasks[pred].duration;
			if (pred_end > earliest)
				earliest = pred_end;
		}
		if (earliest != gTasks[succ].startTime) {
			saved_starts.push_back({ succ, gTasks[succ].startTime });
			gTasks[succ].startTime = earliest;
		}
	}

	// Snapshot scalar accumulators before mutating prof
	const int orig_span = prof.endTime;
	const double snap_sum_free_cap = prof.sumFreeCap;
	const double snap_sum_free_frac = prof.sumFreeFrac;
	const double snap_sum_free_frac_sq = prof.sumFreeFracSq;
	const double snap_total_usage = prof.totalUsage;
	const double snap_sum_excess_frac = prof.sumExcessFrac;
	const int snap_sum_viol_res_pairs = prof.sumViolResPairs;
	const int snap_number_of_violated = prof.numberOfViolated;
	const int snap_idle_ticks = prof.idleTicks;

	int span = orig_span;
	for (const auto &entry : saved_starts) {
		int new_end = gTasks[entry.first].startTime + gTasks[entry.first].duration;
		if (new_end > span)
			span = new_end;
	}
	ensure_profile_span(prof, span);

	for (const auto &entry : saved_starts) {
		apply_task_shift_delta(prof, entry.first, entry.second, gTasks[entry.first].startTime);
	}

	AfterstateEval eval;
	eval.isTerminal = (prof.numberOfViolated == 0);
	eval.cost = extract_state_features(prof);
	if (eval.isTerminal) {
		eval.value = -eval.cost; // Exact terminal return
	} else {
		response();
		eval.value = -INTERMEDIATE_REWARD + gConfig.gamma * gNet.y[0];
	}

	// Undo all incremental deltas in reverse order & restore exact snapshots
	for (auto it = saved_starts.rbegin(); it != saved_starts.rend(); ++it) {
		const size_t tid = it->first;
		const int old_s = it->second;
		apply_task_shift_delta(prof, tid, gTasks[tid].startTime, old_s);
		gTasks[tid].startTime = old_s;
	}

	// Clear temporary idle bits exposed above origSpan so the rest invariant holds
	for (int t = orig_span; t < span; t++) {
		prof.idleBitset[static_cast<size_t>(t) >> 6] &= ~(1ULL << (t & 63));
	}

	prof.endTime = orig_span;
	prof.sumFreeCap = snap_sum_free_cap;
	prof.sumFreeFrac = snap_sum_free_frac;
	prof.sumFreeFracSq = snap_sum_free_frac_sq;
	prof.totalUsage = snap_total_usage;
	prof.sumExcessFrac = snap_sum_excess_frac;
	prof.sumViolResPairs = snap_sum_viol_res_pairs;
	prof.numberOfViolated = snap_number_of_violated;
	prof.idleTicks = snap_idle_ticks;

	return eval;
}

// -----------------------------------------------------------------------------
// Main Afterstate TD(lambda) training and testing loop
// -----------------------------------------------------------------------------

int run(void)
{
	const bool is_learning = gConfig.learnMode;
	double current_beta1 = is_learning ? gConfig.beta1 : 0.0;

	if (gConfig.showInfoBeforeRun)
		show_constraints();

	std::vector<task> initial_schedule;
	copy_schedule(gTasks, initial_schedule);

	gBestSchedule.clear();
	gBestScheduleCost = std::numeric_limits<double>::max();

	if (gConfig.collectStatistics) {
		gAverageCostPerEpoch.clear();
		gFinalCostPerEpoch.clear();
		gSSEperEpoch.clear();
		gSolveTimeperEpoch.clear();
	}

	// Compute initial baseline usage once for all epochs
	ScheduleProfile prof;
	bool initial_is_terminal = build_schedule_profile(prof);
	gInitialResourceUsage = std::max(0.0, prof.totalUsage - static_cast<double>(prof.idleTicks) * static_cast<double>(gNres));

	std::vector<AfterstateEval> move_evals;

	for (int epoch = 0; epoch < gConfig.maxEpisodes; epoch++) {
		double sum_cost = 0.0;
		double sse = 0.0;
		int steps_executed = 0;

		reset_eligibility_traces();
		copy_schedule(initial_schedule, gTasks);

		bool is_terminal_state = build_schedule_profile(prof);
		gLastComputedCost = extract_state_features(prof);

		if (is_terminal_state || initial_is_terminal) {
			if (gLastComputedCost < gBestScheduleCost) {
				gBestScheduleCost = gLastComputedCost;
				gBestSchedule = gTasks;
			}
			if (gConfig.collectStatistics) {
				struct stat_element elem;
				elem.index = epoch;
				elem.value = gLastComputedCost;
				gAverageCostPerEpoch.push_back(elem);
				gFinalCostPerEpoch.push_back(elem);
				elem.value = 0.0;
				gSSEperEpoch.push_back(elem);
				gSolveTimeperEpoch.push_back(elem);
			}
			if (gConfig.showAfterBest) {
				std::cout << "Epoch: " << epoch << " Initial schedule already valid! Final Schedule Cost (Lower is better)=" << gLastComputedCost
					  << std::endl;
				show_tasks();
			}
			continue;
		}

		for (int step = 1; step <= gConfig.maxTimeSteps; step++) {
			auto moves = find_candidate_moves(prof);
			if (moves.empty()) {
				break;
			}

			steps_executed = step;

			// 1. Evaluate all candidate afterstates ONCE per step
			move_evals.resize(moves.size());
			size_t best_idx = 0;
			double best_val = std::numeric_limits<double>::lowest();
			for (size_t i = 0; i < moves.size(); i++) {
				move_evals[i] = evaluate_afterstate(prof, moves[i]);
				if (move_evals[i].value > best_val) {
					best_val = move_evals[i].value;
					best_idx = i;
				}
			}

			// 2. Evaluate V(s_t) on current state & compute off-policy TD error toward V*(s_t)
			extract_state_features(prof);
			response();
			const double cur_v = gNet.y[0];
			const double td_error = best_val - cur_v;

			if (is_learning) {
				update_eligibility_traces();
				const double clipped_td_error = std::clamp(td_error, -1.0, 1.0);
				temporal_difference_learning(clipped_td_error);

				if (current_beta1 > MIN_RANDOM_PROBABILITY) {
					current_beta1 = std::max(MIN_RANDOM_PROBABILITY, current_beta1 - gConfig.delta1);
				}
			}

			// 3. Select action (epsilon-greedy); Watkins's trace cutoff on exploration
			size_t chosen_idx = best_idx;
			if (is_learning && (random_double(0.0, 1.0) < current_beta1)) {
				chosen_idx = random_index(moves.size());
				if (chosen_idx != best_idx) {
					reset_eligibility_traces();
				}
			}

			const CandidateMove &chosen_move = moves[chosen_idx];
			const AfterstateEval &expected_eval = move_evals[chosen_idx];

			// 4. Commit chosen move and compact schedule
			move_task(chosen_move.taskID, chosen_move.shift);
			delete_slack();

			is_terminal_state = build_schedule_profile(prof);
			const double current_cost = extract_state_features(prof);
			gLastComputedCost = current_cost;

			// Debug-mode verification that incremental afterstate matches full rebuild
			assert(expected_eval.isTerminal == is_terminal_state);
			assert(std::abs(expected_eval.cost - current_cost) < 1e-9);
			(void)expected_eval;

			if (gConfig.collectStatistics) {
				sum_cost += current_cost;
				sse += td_error * td_error;
			}

			if (gConfig.showAfterAction) {
				std::cout << "Time step: " << step << " Task " << chosen_move.taskID << " shifted " << (chosen_move.shift < 0 ? "Backward" : "Forward") << " by "
					  << chosen_move.shift << std::endl;
				show_tasks();
			}

			if (is_terminal_state) {
				if (current_cost < gBestScheduleCost) {
					gBestScheduleCost = current_cost;
					gBestSchedule = gTasks;
				}
				if (gConfig.showAfterBest) {
					std::cout << "Epoch: " << epoch << " Final schedule in " << step << " steps! Final Schedule Cost (Lower is better)=" << current_cost
						  << std::endl;
					show_tasks();
				}
				break;
			}
		}

		if (gConfig.collectStatistics) {
			struct stat_element elem;
			elem.index = epoch;
			elem.value = (steps_executed > 0) ? (sum_cost / static_cast<double>(steps_executed)) : gLastComputedCost;
			gAverageCostPerEpoch.push_back(elem);

			elem.value = gLastComputedCost;
			gFinalCostPerEpoch.push_back(elem);

			elem.value = sse;
			gSSEperEpoch.push_back(elem);

			elem.value = static_cast<double>(steps_executed);
			gSolveTimeperEpoch.push_back(elem);
		}
	}

	if (gConfig.collectStatistics) {
		std::cout << "Statistics!" << std::endl << "Average Step Schedule Cost (Lower is better)" << std::endl;

		for (const auto &stat : gAverageCostPerEpoch)
			std::cout << stat.value << std::endl;

		std::cout << std::endl << "Final Schedule Cost per Epoch (Lower is better)" << std::endl;
		for (const auto &stat : gFinalCostPerEpoch)
			std::cout << stat.value << std::endl;

		std::cout << std::endl << "SSE per Epoch" << std::endl;
		for (const auto &stat : gSSEperEpoch)
			std::cout << stat.value << std::endl;

		std::cout << std::endl << "Solve time per epoch" << std::endl;
		for (const auto &stat : gSolveTimeperEpoch)
			std::cout << stat.value << std::endl;
	}

	return 0;
}

int compute_schedule_makespan(const std::vector<task> &sched)
{
	int end_time = 0;
	for (size_t i = 0; i < sched.size(); i++) {
		int task_end = sched[i].startTime + sched[i].duration;
		if (task_end > end_time)
			end_time = task_end;
	}
	return end_time;
}

ScheduleSnapshot get_best_schedule_snapshot(void)
{
	const auto &sched = !gBestSchedule.empty() ? gBestSchedule : gTasks;
	double cost = !gBestSchedule.empty() ? gBestScheduleCost : gLastComputedCost;
	return ScheduleSnapshot{ sched, gDirectTimeConstraints, gResources, gResourceConstraints, cost };
}
