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

#ifndef SOLVER_H
#define SOLVER_H

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "types.h"

extern Config gConfig;

void finalize(void);
void load_from_file(const char *);
int run(void);
void time_constr_schedule(void);
void show_tasks(void);

void load_network(const char *);
void save_network(const char *);
void init_network(void);

ScheduleSnapshot get_best_schedule_snapshot(void);
int compute_schedule_makespan(const std::vector<task> &sched);

void export_plantuml(const char *);
void export_gnuplot(const char *);

#endif
