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

#include <cerrno>
#include <cstdlib>
#include <getopt.h>

#include "solver.h"

static void help(const char *program_name = "jobscheduler") {
  const Config defaults;
  std::cout
      << "Usage: " << program_name << " [options] -f <input_file>\n"
      << "Reinforcement-learning (TD(lambda)) resource-constrained task "
         "scheduler.\n"
      << "Long options accept either single-dash (-option) or double-dash "
         "(--option) syntax.\n\n"
      << "Input / Model I/O:\n"
      << "  -f, --file <file>       Input scheduling problem file (required)\n"
      << "  --load <file>           Load neural network weights from file\n"
      << "  --save <file>           Save neural network weights to file after "
         "run\n"
      << "  --export-puml <file>    Export best/final schedule as PlantUML "
         "Gantt (.puml)\n"
      << "  --export-gnuplot <file> Export best/final schedule as Gnuplot "
         "script (.gp)\n\n"
      << "Execution Modes:\n"
      << "  --train                 Training mode (updates weights with "
         "exploration)\n"
      << "  --test                  Testing mode (deterministic greedy policy, "
         "no weight updates)\n"
      << "                          Default: training enabled\n\n"
      << "Algorithm Parameters:\n"
      << "  --maxep <int>           Number of episodes/epochs (default: "
      << defaults.maxEpisodes << ")\n"
      << "  --maxsteps <int>        Maximum steps per episode (default: "
      << defaults.maxTimeSteps << ")\n"
      << "  --alpha <float>         Hidden layer learning rate (default: "
      << defaults.alpha << ")\n"
      << "  --beta <float>          Output layer learning rate (default: "
      << defaults.beta << ")\n"
      << "  --gamma <float>         Discount factor (default: "
      << defaults.gamma << ")\n"
      << "  --lambda <float>        Eligibility trace decay (default: "
      << defaults.lambda << ")\n"
      << "  --beta1 <float>         Initial random action probability "
         "(default: "
      << defaults.beta1 << ")\n"
      << "  --delta1 <float>        Per-step beta1 decay decrement (default: "
      << defaults.delta1 << ")\n\n"
      << "Output & Display Options:\n"
      << "  --text                  Show schedule as task start/duration "
         "table\n"
      << "  --graph                 Show ASCII Gantt chart of schedule\n"
      << "  --action                Display schedule after each shift action\n"
      << "  --best                  Display final schedule when an episode "
         "finishes\n"
      << "  --info                  Display time-constraint matrix before "
         "running\n"
      << "  --stats                 Display per-epoch cost, SSE, and step "
         "statistics\n"
      << "  -v, --verbose           Enable verbose diagnostic output "
         "(constraints & violation lists)\n"
      << "  -h, --help              Show this help message and exit\n\n"
      << "Examples:\n"
      << "  Train and save weights:\n"
      << "    " << program_name
      << " --train --maxep 2000 --save weights.txt -f examples/example.txt\n"
      << "  Test trained weights and export charts:\n"
      << "    " << program_name
      << " --test --load weights.txt --maxep 1 --best --export-puml "
         "schedule.puml --export-gnuplot schedule.gp -f examples/example.txt\n";
}

static int parse_int(const char *str, const char *opt_name) {
  errno = 0;
  char *end = nullptr;
  long val = std::strtol(str, &end, 10);
  if (errno != 0 || end == str || *end != '\0') {
    std::cerr << "Error: Invalid integer value '" << str << "' for option "
              << opt_name << std::endl;
    exit(1);
  }
  return static_cast<int>(val);
}

static double parse_double(const char *str, const char *opt_name) {
  errno = 0;
  char *end = nullptr;
  double val = std::strtod(str, &end);
  if (errno != 0 || end == str || *end != '\0') {
    std::cerr << "Error: Invalid numeric value '" << str << "' for option "
              << opt_name << std::endl;
    exit(1);
  }
  return val;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    help(argv[0]);
    return 0;
  }

  enum OptionId {
    OPT_TEXT = 256,
    OPT_GRAPH,
    OPT_ACTION,
    OPT_BEST,
    OPT_INFO,
    OPT_STATS,
    OPT_TRAIN,
    OPT_TEST,
    OPT_ALPHA,
    OPT_BETA,
    OPT_GAMMA,
    OPT_LAMBDA,
    OPT_BETA1,
    OPT_DELTA1,
    OPT_MAXEP,
    OPT_MAXSTEPS,
    OPT_LOAD,
    OPT_SAVE,
    OPT_EXPORT_PUML,
    OPT_EXPORT_GNUPLOT,
  };

  static const struct option long_options[] = {
      {"file", required_argument, nullptr, 'f'},
      {"help", no_argument, nullptr, 'h'},
      {"verbose", no_argument, nullptr, 'v'},
      {"text", no_argument, nullptr, OPT_TEXT},
      {"graph", no_argument, nullptr, OPT_GRAPH},
      {"action", no_argument, nullptr, OPT_ACTION},
      {"best", no_argument, nullptr, OPT_BEST},
      {"info", no_argument, nullptr, OPT_INFO},
      {"stats", no_argument, nullptr, OPT_STATS},
      {"train", no_argument, nullptr, OPT_TRAIN},
      {"test", no_argument, nullptr, OPT_TEST},
      {"alpha", required_argument, nullptr, OPT_ALPHA},
      {"beta", required_argument, nullptr, OPT_BETA},
      {"gamma", required_argument, nullptr, OPT_GAMMA},
      {"lambda", required_argument, nullptr, OPT_LAMBDA},
      {"beta1", required_argument, nullptr, OPT_BETA1},
      {"delta1", required_argument, nullptr, OPT_DELTA1},
      {"maxep", required_argument, nullptr, OPT_MAXEP},
      {"maxsteps", required_argument, nullptr, OPT_MAXSTEPS},
      {"load", required_argument, nullptr, OPT_LOAD},
      {"save", required_argument, nullptr, OPT_SAVE},
      {"export-puml", required_argument, nullptr, OPT_EXPORT_PUML},
      {"export-gnuplot", required_argument, nullptr, OPT_EXPORT_GNUPLOT},
      {nullptr, 0, nullptr, 0},
  };

  gConfig = Config{};

  const char *input_file = nullptr;
  const char *load_file = nullptr;
  const char *save_file = nullptr;

  int opt;
  while ((opt = getopt_long_only(argc, argv, "f:hv", long_options, nullptr)) !=
         -1) {
    switch (opt) {
    case 'f':
      input_file = optarg;
      break;
    case 'h':
      help(argv[0]);
      return 0;
    case 'v':
      gConfig.verbose = true;
      break;
    case OPT_TEXT:
      gConfig.showText = true;
      break;
    case OPT_GRAPH:
      gConfig.showGraphics = true;
      break;
    case OPT_ACTION:
      gConfig.showAfterAction = true;
      break;
    case OPT_BEST:
      gConfig.showAfterBest = true;
      break;
    case OPT_INFO:
      gConfig.showInfoBeforeRun = true;
      break;
    case OPT_STATS:
      gConfig.collectStatistics = true;
      break;
    case OPT_TRAIN:
      gConfig.learnMode = true;
      gConfig.testMode = false;
      break;
    case OPT_TEST:
      gConfig.learnMode = false;
      gConfig.testMode = true;
      break;
    case OPT_ALPHA:
      gConfig.alpha = parse_double(optarg, "--alpha");
      break;
    case OPT_BETA:
      gConfig.beta = parse_double(optarg, "--beta");
      break;
    case OPT_GAMMA:
      gConfig.gamma = parse_double(optarg, "--gamma");
      break;
    case OPT_LAMBDA:
      gConfig.lambda = parse_double(optarg, "--lambda");
      break;
    case OPT_BETA1:
      gConfig.beta1 = parse_double(optarg, "--beta1");
      break;
    case OPT_DELTA1:
      gConfig.delta1 = parse_double(optarg, "--delta1");
      break;
    case OPT_MAXEP:
      gConfig.maxEpisodes = parse_int(optarg, "--maxep");
      break;
    case OPT_MAXSTEPS:
      gConfig.maxTimeSteps = parse_int(optarg, "--maxsteps");
      break;
    case OPT_LOAD:
      load_file = optarg;
      break;
    case OPT_SAVE:
      save_file = optarg;
      break;
    case OPT_EXPORT_PUML:
      gConfig.exportPlantUMLFile = optarg;
      break;
    case OPT_EXPORT_GNUPLOT:
      gConfig.exportGnuplotFile = optarg;
      break;
    default:
      std::cerr << "Use '" << argv[0] << " --help' for usage information."
                << std::endl;
      return 1;
    }
  }

  if (optind < argc) {
    std::cerr << "Error: Unexpected argument: " << argv[optind] << std::endl;
    std::cerr << "Use '" << argv[0] << " --help' for usage information."
              << std::endl;
    return 1;
  }

  if (input_file == nullptr) {
    std::cerr << "Error: Missing required input file (-f / --file)."
              << std::endl;
    help(argv[0]);
    return 1;
  }

  load_from_file(input_file);

  if (load_file != nullptr) {
    load_network(load_file);
  } else {
    init_network();
  }

  time_constr_schedule();
  run();

  if (save_file != nullptr) {
    save_network(save_file);
  }

  if (!gConfig.exportPlantUMLFile.empty()) {
    export_plantuml(gConfig.exportPlantUMLFile.c_str());
  }

  if (!gConfig.exportGnuplotFile.empty()) {
    export_gnuplot(gConfig.exportGnuplotFile.c_str());
  }

  finalize();
  return 0;
}
