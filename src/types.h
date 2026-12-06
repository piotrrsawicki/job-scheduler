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

//  Header file containing data type definitions

#ifndef TYPES_H
#define TYPES_H

#include <string>
#include <vector>

// Configuration parameters for scheduling and reinforcement learning
struct Config {
  // Schedule display options
  bool showText = false;
  bool showGraphics = false;
  bool showAfterAction = false;
  bool showAfterBest = false;
  bool showInfoBeforeRun = false;
  bool collectStatistics = false;
  bool verbose = false;

  // Work mode (default: learning and testing)
  bool learnMode = true;
  bool testMode = true;

  // Episode and step limits
  int maxEpisodes = 2000;
  int maxTimeSteps = 5000;

  // Neural network & TD(lambda) hyperparameters
  double alpha = 0.01;    // Hidden layer learning rate
  double beta = 0.01;     // Output layer learning rate
  double gamma = 1.0;     // Discount factor
  double lambda = 0.86;   // Eligibility trace decay
  double beta1 = 1.0;     // Initial random action probability
  double delta1 = 0.0004; // Beta1 decrement step

  // Optional schedule graph export paths
  std::string exportPlantUMLFile;
  std::string exportGnuplotFile;
};

// A task consists of a duration and a start time
struct task {
  int duration;
  int startTime;
};

//  Candidate SHIFT move for a single task.
//  shift < 0 moves backward, shift > 0 moves forward.
struct CandidateMove {
  int taskID;   // task the move applies to
  int shift;    // shift delta in time units
  int minStart; // earliest predecessor-feasible start time
};

// Structure useful during error calculation
struct stat_element {
  int index;
  double value;
};

// Read-only snapshot of a schedule and problem constraints for graph export
struct ScheduleSnapshot {
  const std::vector<task> &schedule;
  const std::vector<std::vector<int>> &directTimeConstraints;
  const std::vector<int> &resources;
  const std::vector<std::vector<int>> &resourceConstraints;
  double cost;
};

#endif
