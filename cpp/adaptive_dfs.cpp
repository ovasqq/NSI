#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;
using Count = std::uint64_t;
using Vertices = std::vector<int>;
using Domain = std::shared_ptr<const Vertices>;
using Domains = std::vector<Domain>;
using Features = std::array<double, 6>;

struct Graph {
    std::vector<Vertices> adj;
    Vertices labels;
    std::vector<bool> loops;
};

bool adjacent(const Vertices& neighbors, int vertex) {
    return std::binary_search(neighbors.begin(), neighbors.end(), vertex);
}

Graph read_graph(const std::string& path, const std::string& format) {
    std::ifstream input(path);
    int n;
    if (!(input >> n) || n <= 0) throw std::runtime_error("Invalid graph header in " + path);
    Graph graph{std::vector<Vertices>(n), Vertices(n, 0), std::vector<bool>(n, false)};
    auto edge = [&](int u, int v) {
        if (u < 0 || u >= n || v < 0 || v >= n) {
            throw std::runtime_error("Vertex out of range in " + path);
        }
        if (u == v) graph.loops[u] = true;
        else graph.adj[u].push_back(v);
    };
    if (format == "lad") {
        for (int u = 0; u < n; ++u) {
            int degree;
            if (!(input >> degree) || degree < 0 || degree > n) {
                throw std::runtime_error("Invalid adjacency row in " + path);
            }
            for (int i = 0; i < degree; ++i) {
                int v;
                if (!(input >> v)) throw std::runtime_error("Truncated adjacency row in " + path);
                edge(u, v);
            }
        }
    } else {
        Count m;
        if (!(input >> m)) throw std::runtime_error("Invalid edge count in " + path);
        for (int& label : graph.labels) {
            if (!(input >> label)) throw std::runtime_error("Missing vertex label in " + path);
        }
        for (Count i = 0; i < m; ++i) {
            int u, v;
            if (!(input >> u >> v)) throw std::runtime_error("Missing edge in " + path);
            edge(u, v);
            if (u != v) edge(v, u);
        }
    }
    std::string extra;
    if (input >> extra) throw std::runtime_error("Unexpected trailing data in " + path);
    for (auto& neighbors : graph.adj) {
        std::sort(neighbors.begin(), neighbors.end());
        if (std::adjacent_find(neighbors.begin(), neighbors.end()) != neighbors.end()) {
            throw std::runtime_error("Duplicate edge in " + path);
        }
    }
    if (format == "lad") {
        for (int u = 0; u < n; ++u) {
            for (int v : graph.adj[u]) {
                if (!adjacent(graph.adj[v], u)) throw std::runtime_error("Directed edge in " + path);
            }
        }
    }
    return graph;
}

Domains initial_domains(const Graph& query, const Graph& target) {
    using Counts = std::unordered_map<int, int>;
    std::unordered_map<int, Vertices> vertices_by_label;
    for (int v = 0; v < static_cast<int>(target.adj.size()); ++v) {
        vertices_by_label[target.labels[v]].push_back(v);
    }
    std::vector<Counts> target_counts;
    if (vertices_by_label.size() > 1) {
        target_counts.resize(target.adj.size());
        for (std::size_t v = 0; v < target.adj.size(); ++v) {
            for (int w : target.adj[v]) ++target_counts[v][target.labels[w]];
        }
    }
    Domains domains;
    for (std::size_t u = 0; u < query.adj.size(); ++u) {
        Counts needed;
        if (!target_counts.empty()) {
            for (int w : query.adj[u]) ++needed[query.labels[w]];
        }
        Vertices candidates;
        for (int v : vertices_by_label[query.labels[u]]) {
            if (target.adj[v].size() < query.adj[u].size() || (query.loops[u] && !target.loops[v])) {
                continue;
            }
            if (std::all_of(needed.begin(), needed.end(), [&](const auto& item) {
                auto it = target_counts[v].find(item.first);
                return it != target_counts[v].end() && it->second >= item.second;
            })) candidates.push_back(v);
        }
        if (candidates.empty()) return {};
        domains.push_back(std::make_shared<const Vertices>(std::move(candidates)));
    }
    return domains;
}

std::size_t intersection_size(const Vertices& a, const Vertices& b) {
    if (a.size() > b.size()) return intersection_size(b, a);
    if (a.size() < b.size() / 8) {
        return std::count_if(a.begin(), a.end(), [&](int v) { return adjacent(b, v); });
    }
    std::size_t count = 0;
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i < *j) ++i;
        else if (*j < *i) ++j;
        else { ++count; ++i; ++j; }
    }
    return count;
}

bool intersects(const Vertices& a, const Vertices& b) {
    if (a.size() > b.size()) return intersects(b, a);
    if (a.size() < b.size() / 8) {
        return std::any_of(a.begin(), a.end(), [&](int v) { return adjacent(b, v); });
    }
    auto i = a.begin();
    auto j = b.begin();
    while (i != a.end() && j != b.end()) {
        if (*i < *j) ++i;
        else if (*j < *i) ++j;
        else return true;
    }
    return false;
}

struct Frame {
    Domains domains;
    Vertices candidates;
    std::size_t cursor = 0;
    int vertex = 0;
    int incoming = -1;
    Count entry_steps = 0;
    Count entry_returns = 0;
    bool observed = false;
};

enum class Outcome { sat, unsat, timeout, step_limit };
enum class Policy { base, heuristic, learned, collect, portfolio, dual };
enum class Check { hall, arcs_cpu, arcs_worker, local_cpu };

struct Options {
    std::string query, target, model, samples, local_model;
    std::string format = "lad";
    Policy policy = Policy::base;
    Check check = Check::hall;
    Count arc_rounds = 8;
    double seconds = 1.0;
    Count steps = std::numeric_limits<Count>::max();
    Count delay = 32;
    Count max_probes = 32;
    Count matching_budget = 250000;
    Count replay_steps = 2048;
    double replay_seconds = .02;
    double threshold_ms = 0;
};

struct Result {
    Outcome outcome = Outcome::unsat;
    Count steps = 0, probes = 0, checks = 0, cuts = 0, matching_aborts = 0;
    Count local_calls = 0, local_cuts = 0;
    double check_seconds = 0, decision_seconds = 0;
    Vertices embedding;
};

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct LinearModel {
    double bias = 0;
    Features weights{};

    explicit LinearModel(const std::string& path, Check check) {
        if (path.empty()) return;
        std::ifstream input(path);
        std::string version;
        const auto* expected = check == Check::hall ? "nsi-hall-gate-v1" : "nsi-arc-gate-v1";
        if (!(input >> version >> bias) || version != expected || !std::isfinite(bias)) {
            throw std::runtime_error("Invalid model " + path);
        }
        for (double& value : weights) {
            if (!(input >> value) || !std::isfinite(value)) throw std::runtime_error("Invalid model weight");
        }
        if (input >> version) throw std::runtime_error("Unexpected model data");
    }

    double gain(const Features& features) const {
        return std::inner_product(weights.begin(), weights.end(), features.begin(), bias);
    }
};

class Search {
public:
    Search(const Graph& query, const Graph& target, const Options& options)
        : query(query), target(target), options(options),
          model(options.policy == Policy::learned || options.policy == Policy::dual ? options.model : "", options.check),
          local_model(options.policy == Policy::dual ? options.local_model : "", Check::local_cpu) {
        if (options.policy == Policy::collect) {
            samples.open(options.samples);
            if (!samples) throw std::runtime_error("Cannot open samples file");
        }
    }

    Result solve(Clock::time_point deadline) {
        Domains domains = initial_domains(query, target);
        if (Clock::now() >= deadline) {
            Result result;
            result.outcome = Outcome::timeout;
            return result;
        }
        if (domains.empty()) return {};
        return run(make_frame(std::move(domains), -1, 0, 0), deadline, options.steps, true);
    }

private:
    const Graph& query;
    const Graph& target;
    const Options& options;
    LinearModel model, local_model;
    std::ofstream samples;

    Frame make_frame(Domains domains, int incoming, Count steps, Count returns) const {
        std::tuple<std::size_t, int, int> best{std::numeric_limits<std::size_t>::max(), 0, 0};
        Vertices neighbors;
        for (int u = 0; u < static_cast<int>(domains.size()); ++u) {
            if (!domains[u]) continue;
            Vertices residual;
            for (int w : query.adj[u]) if (domains[w]) residual.push_back(w);
            const auto key = std::tuple{domains[u]->size(), -static_cast<int>(residual.size()), u};
            if (key < best) {
                best = key;
                neighbors = std::move(residual);
            }
        }
        int u = std::get<2>(best);
        Vertices candidates = *domains[u];
        if (candidates.size() > 1 && !neighbors.empty()) {
            using Rank = std::tuple<std::int64_t, std::int64_t, int>;
            std::vector<Rank> priorities;
            priorities.reserve(candidates.size());
            for (int v : candidates) {
                std::size_t minimum = std::numeric_limits<std::size_t>::max(), sum = 0;
                for (int w : neighbors) {
                    const auto support = intersection_size(*domains[w], target.adj[v]);
                    minimum = std::min(minimum, support);
                    sum += support;
                }
                priorities.emplace_back(-static_cast<std::int64_t>(minimum),
                                        -static_cast<std::int64_t>(sum), v);
            }
            std::sort(priorities.begin(), priorities.end());
            for (std::size_t i = 0; i < candidates.size(); ++i) candidates[i] = std::get<2>(priorities[i]);
        }
        return {std::move(domains), std::move(candidates), 0, u, incoming, steps, returns};
    }

    Domains extend(const Frame& frame, int image) const {
        Domains child = frame.domains;
        child[frame.vertex].reset();
        const auto& neighbors = target.adj[image];
        for (int u = 0; u < static_cast<int>(child.size()); ++u) {
            if (!child[u]) continue;
            const auto& old = *child[u];
            Vertices next;
            if (adjacent(query.adj[frame.vertex], u)) {
                std::set_intersection(old.begin(), old.end(), neighbors.begin(), neighbors.end(),
                                      std::back_inserter(next));
            } else {
                auto used = std::lower_bound(old.begin(), old.end(), image);
                if (used == old.end() || *used != image) continue;
                next.reserve(old.size() - 1);
                next.insert(next.end(), old.begin(), used);
                next.insert(next.end(), std::next(used), old.end());
            }
            if (next.empty()) return {};
            child[u] = std::make_shared<const Vertices>(std::move(next));
        }
        return child;
    }

    Features features(const Frame& frame, Count steps, Count returns, std::size_t depth) const {
        const double residual = query.adj.size() - depth;
        double total = 0, narrow = 0;
        for (const auto& domain : frame.domains) {
            if (!domain) continue;
            total += domain->size();
            narrow += domain->size() <= 4;
        }
        return {std::log1p(steps - frame.entry_steps), std::log1p(returns - frame.entry_returns),
                residual / query.adj.size(), std::log1p(frame.candidates.size()),
                std::log1p(total / residual), narrow / residual};
    }

    enum class Verdict { covered, contradiction, unknown };

    Verdict hall(const Frame& frame, Clock::time_point deadline) const {
        // Matching on the entire frame's domains remains a necessary condition after any cursor advance.
        Vertices order;
        for (int u = 0; u < static_cast<int>(frame.domains.size()); ++u) {
            if (frame.domains[u]) order.push_back(u);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return frame.domains[a]->size() < frame.domains[b]->size();
        });
        std::unordered_map<int, std::pair<int, std::size_t>> visited;
        Count edges = 0;
        bool stopped = false;
        auto augment = [&](auto&& self, int u, std::size_t stamp) -> bool {
            for (int v : *frame.domains[u]) {
                if (++edges > options.matching_budget ||
                    ((edges & 255) == 1 && Clock::now() >= deadline)) {
                    stopped = true;
                    return false;
                }
                auto it = visited.try_emplace(v, -1, 0).first;
                if (it->second.second == stamp) continue;
                it->second.second = stamp;
                int owner = it->second.first;
                if (owner == -1 || self(self, owner, stamp)) {
                    visited.at(v).first = u;
                    return true;
                }
                if (stopped) return false;
            }
            return false;
        };
        for (std::size_t i = 0; i < order.size(); ++i) {
            if (!augment(augment, order[i], i+1)) {
                return stopped ? Verdict::unknown : Verdict::contradiction;
            }
        }
        return Verdict::covered;
    }

    Verdict arcs_cpu(const Frame& frame, Clock::time_point deadline) const {
        auto domains = frame.domains;
        for (Count round = 0; round < options.arc_rounds; ++round) {
            auto next = domains;
            bool changed = false;
            for (std::size_t u = 0; u < domains.size(); ++u) {
                if (!domains[u]) continue;
                Vertices kept;
                for (int v : *domains[u]) {
                    if (Clock::now() >= deadline) return Verdict::unknown;
                    bool supported = std::all_of(query.adj[u].begin(), query.adj[u].end(), [&](int w) {
                        return !domains[w] || intersects(*domains[w], target.adj[v]);
                    });
                    if (supported) kept.push_back(v);
                }
                if (kept.empty()) return Verdict::contradiction;
                if (kept.size() != domains[u]->size()) {
                    next[u] = std::make_shared<const Vertices>(std::move(kept));
                    changed = true;
                }
            }
            if (!changed) return Verdict::covered;
            domains = std::move(next);
        }
        return Verdict::covered;
    }

    Verdict local_cpu(const Frame& frame, Clock::time_point deadline) const {
        Domains domains = frame.domains;
        Vertices order;
        for (int u = 0; u < static_cast<int>(domains.size()); ++u) {
            if (domains[u]) order.push_back(u);
        }
        auto narrow = [&](int a, int b) {
            return std::tuple{frame.domains[a]->size(), a} < std::tuple{frame.domains[b]->size(), b};
        };
        auto count = std::min<std::size_t>(4, order.size());
        std::partial_sort(order.begin(), order.begin() + count, order.end(), narrow);
        for (std::size_t i = 0; i < count; ++i) {
            int u = order[i];
            int v = -1;
            for (int w : query.adj[u]) {
                if (domains[w] && w != u && (v < 0 || narrow(w, v))) v = w;
            }
            if (v < 0) continue;
            Vertices kept;
            for (int image : *domains[u]) {
                if (Clock::now() >= deadline) return Verdict::unknown;
                if (intersects(*domains[v], target.adj[image])) kept.push_back(image);
            }
            if (kept.empty()) return Verdict::contradiction;
            if (kept.size() != domains[u]->size()) {
                domains[u] = std::make_shared<const Vertices>(std::move(kept));
            }
        }
        return Verdict::covered;
    }

    Verdict arcs_worker(const Frame& frame) const {
        // The supervisor owns the process deadline and the persistent device context.
        std::cout << "arc [";
        for (std::size_t u = 0; u < frame.domains.size(); ++u) {
            if (u) std::cout << ',';
            std::cout << '[';
            if (frame.domains[u]) {
                bool first = true;
                for (int v : *frame.domains[u]) {
                    if (!first) std::cout << ',';
                    first = false;
                    std::cout << v;
                }
            }
            std::cout << ']';
        }
        std::cout << "]\n" << std::flush;
        int reply;
        if (!(std::cin >> reply)) throw std::runtime_error("Arc worker closed the connection");
        if (reply == 1) return Verdict::contradiction;
        if (reply == 0) return Verdict::covered;
        if (reply == -1) return Verdict::unknown;
        throw std::runtime_error("Invalid arc worker reply");
    }

    void record(const Frame& frame, const Features& values, Verdict verdict, double cost,
                Clock::time_point deadline) {
        // Only a proven cut can save local search work. A bounded replay provides a lower bound.
        double gain = -cost;
        bool lower_bound = false;
        if (verdict == Verdict::contradiction) {
            auto start = Clock::now();
            auto slice = std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(options.replay_seconds));
            auto result = run(frame, std::min(deadline, start + slice), options.replay_steps, false);
            if (result.outcome == Outcome::sat) throw std::logic_error("A proof check rejected an embedding");
            gain += seconds_since(start);
            lower_bound = result.outcome != Outcome::unsat;
            if (lower_bound && gain <= 0) return;
        }
        samples << "{\"x\":[";
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i) samples << ',';
            samples << values[i];
        }
        samples << "],\"gain_ms\":" << gain * 1000
                << ",\"proof\":" << (verdict == Verdict::contradiction ? "true" : "false")
                << ",\"lower_bound\":" << (lower_bound ? "true" : "false") << "}\n" << std::flush;
    }

    Result run(Frame initial, Clock::time_point deadline, Count limit, bool allow_checks) {
        Result result;
        Count returns = 0;
        std::vector<Frame> stack;
        const auto active = std::count_if(initial.domains.begin(), initial.domains.end(),
                                          [](const Domain& domain) { return bool(domain); });
        const std::size_t initial_depth = query.adj.size() - active;
        stack.push_back(std::move(initial));
        Vertices mapping(query.adj.size(), -1);
        auto pop = [&]() {
            int incoming = stack.back().incoming;
            stack.pop_back();
            if (incoming != -1) {
                mapping[incoming] = -1;
                ++returns;
            }
        };
        while (!stack.empty()) {
            auto& frame = stack.back();
            if (frame.cursor == frame.candidates.size()) {
                pop();
                continue;
            }
            if (Clock::now() >= deadline) {
                result.outcome = Outcome::timeout;
                break;
            }
            if (result.steps >= limit) {
                result.outcome = Outcome::step_limit;
                break;
            }
            const auto depth = initial_depth + stack.size() - 1;
            if (allow_checks && options.policy != Policy::base && !frame.observed &&
                result.probes < options.max_probes && depth + 1 < query.adj.size() &&
                result.steps - frame.entry_steps >= options.delay &&
                (!options.delay || returns > frame.entry_returns)) {
                auto start = Clock::now();
                frame.observed = true;
                ++result.probes;
                Features values{};
                if (options.policy != Policy::heuristic) values = features(frame, result.steps, returns, depth);
                Check action = options.check;
                bool check = true;
                if (options.policy == Policy::learned || options.policy == Policy::dual) {
                    double gain = model.gain(values);
                    if (options.policy == Policy::dual) {
                        double local = local_model.gain(values);
                        if (local > gain) {
                            gain = local;
                            action = Check::local_cpu;
                        }
                    }
                    check = gain > options.threshold_ms;
                } else if (options.policy == Policy::portfolio &&
                           std::any_of(frame.domains.begin(), frame.domains.end(), [](const Domain& domain) {
                               return domain && domain->size() <= 4;
                           })) {
                    action = Check::local_cpu;
                }
                result.decision_seconds += seconds_since(start);
                if (check) {
                    start = Clock::now();
                    Verdict verdict = Verdict::unknown;
                    switch (action) {
                    case Check::local_cpu: verdict = local_cpu(frame, deadline); break;
                    case Check::hall: verdict = hall(frame, deadline); break;
                    case Check::arcs_cpu: verdict = arcs_cpu(frame, deadline); break;
                    case Check::arcs_worker: verdict = arcs_worker(frame); break;
                    }
                    const double cost = seconds_since(start);
                    result.check_seconds += cost;
                    ++result.checks;
                    if (action == Check::local_cpu) {
                        ++result.local_calls;
                        result.local_cuts += verdict == Verdict::contradiction;
                    }
                    if (verdict == Verdict::unknown) ++result.matching_aborts;
                    if (options.policy == Policy::collect) record(frame, values, verdict, cost, deadline);
                    else if (verdict == Verdict::contradiction) {
                        ++result.cuts;
                        pop();
                        continue;
                    }
                }
            }
            if (Clock::now() >= deadline) {
                result.outcome = Outcome::timeout;
                break;
            }
            int image = frame.candidates[frame.cursor++];
            ++result.steps;
            if (depth + 1 == query.adj.size()) {
                result.outcome = Outcome::sat;
                mapping[frame.vertex] = image;
                result.embedding = std::move(mapping);
                break;
            }
            Domains child = extend(frame, image);
            if (!child.empty()) {
                mapping[frame.vertex] = image;
                stack.push_back(make_frame(std::move(child), frame.vertex, result.steps, returns));
            }
        }
        return result;
    }
};

Count integer(const std::string& value) {
    std::size_t end = 0;
    if (value.empty() || value.front() == '-') throw std::runtime_error("Expected unsigned integer");
    Count parsed = std::stoull(value, &end);
    if (end != value.size()) throw std::runtime_error("Expected unsigned integer");
    return parsed;
}

double number(const std::string& value) {
    std::size_t end = 0;
    const double parsed = std::stod(value, &end);
    if (end != value.size() || !std::isfinite(parsed)) throw std::runtime_error("Expected finite number");
    return parsed;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i+1 == argc) throw std::runtime_error("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--query") options.query = value;
        else if (key == "--target") options.target = value;
        else if (key == "--format") options.format = value;
        else if (key == "--model") options.model = value;
        else if (key == "--local-model") options.local_model = value;
        else if (key == "--samples") options.samples = value;
        else if (key == "--seconds") options.seconds = number(value);
        else if (key == "--steps") options.steps = integer(value);
        else if (key == "--delay") options.delay = integer(value);
        else if (key == "--max-probes") options.max_probes = integer(value);
        else if (key == "--matching-budget") options.matching_budget = integer(value);
        else if (key == "--replay-steps") options.replay_steps = integer(value);
        else if (key == "--replay-seconds") options.replay_seconds = number(value);
        else if (key == "--threshold-ms") options.threshold_ms = number(value);
        else if (key == "--arc-rounds") options.arc_rounds = integer(value);
        else if (key == "--check") {
            if (value == "hall") options.check = Check::hall;
            else if (value == "arcs-cpu") options.check = Check::arcs_cpu;
            else if (value == "arcs-worker") options.check = Check::arcs_worker;
            else if (value == "local-cpu") options.check = Check::local_cpu;
            else throw std::runtime_error("Unknown check " + value);
        }
        else if (key == "--policy") {
            if (value == "base") options.policy = Policy::base;
            else if (value == "heuristic") options.policy = Policy::heuristic;
            else if (value == "learned") options.policy = Policy::learned;
            else if (value == "collect") options.policy = Policy::collect;
            else if (value == "portfolio") options.policy = Policy::portfolio;
            else if (value == "dual") options.policy = Policy::dual;
            else throw std::runtime_error("Unknown policy " + value);
        } else throw std::runtime_error("Unknown option " + key);
    }
    if (options.query.empty() || options.target.empty()) throw std::runtime_error("Provide --query and --target");
    if (options.format != "lad" && options.format != "edges") throw std::runtime_error("Use lad or edges format");
    if (options.arc_rounds == 0) throw std::runtime_error("Arc rounds must be positive");
    if (options.seconds <= 0 || options.replay_seconds <= 0) throw std::runtime_error("Time limits must be positive");
    if ((options.policy == Policy::learned || options.policy == Policy::dual) && options.model.empty())
        throw std::runtime_error("Provide --model");
    if (options.policy == Policy::dual && options.local_model.empty())
        throw std::runtime_error("Provide --local-model");
    if (options.policy == Policy::collect && options.samples.empty()) throw std::runtime_error("Provide --samples");
    return options;
}

void verify(const Graph& query, const Graph& target, const Vertices& images) {
    std::vector<bool> used(target.adj.size(), false);
    for (std::size_t u = 0; u < query.adj.size(); ++u) {
        const int v = images.at(u);
        if (v < 0 || v >= static_cast<int>(target.adj.size()) || used[v] ||
            query.labels[u] != target.labels[v] || (query.loops[u] && !target.loops[v])) {
            throw std::logic_error("Invalid embedding");
        }
        used[v] = true;
        for (int w : query.adj[u]) {
            if (!adjacent(target.adj[v], images[w])) throw std::logic_error("Missing mapped edge");
        }
    }
}

const char* outcome_name(Outcome outcome) {
    switch (outcome) {
    case Outcome::sat: return "sat";
    case Outcome::unsat: return "unsat";
    case Outcome::timeout: return "timeout";
    case Outcome::step_limit: return "step_limit";
    }
    throw std::logic_error("Unknown outcome");
}

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const auto start = Clock::now();
        const auto deadline = start + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(options.seconds));
        const auto query = read_graph(options.query, options.format);
        const auto target = read_graph(options.target, options.format);
        auto result = Search(query, target, options).solve(deadline);
        if (result.outcome == Outcome::sat) verify(query, target, result.embedding);
        std::cout << "{\"outcome\":\"" << outcome_name(result.outcome)
                  << "\",\"seconds\":" << seconds_since(start) << ",\"steps\":" << result.steps
                  << ",\"probes\":" << result.probes << ",\"checks\":" << result.checks
                  << ",\"cuts\":" << result.cuts << ",\"matching_aborts\":" << result.matching_aborts
                  << ",\"local_calls\":" << result.local_calls << ",\"local_cuts\":" << result.local_cuts
                  << ",\"check_seconds\":" << result.check_seconds
                  << ",\"decision_seconds\":" << result.decision_seconds << ",\"embedding\":";
        if (result.embedding.empty()) std::cout << "null";
        else {
            std::cout << '[';
            for (std::size_t i = 0; i < result.embedding.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << result.embedding[i];
            }
            std::cout << ']';
        }
        std::cout << "}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
