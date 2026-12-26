// Integer min-cost circulation for ordered potential recovery.
// A feasible potential is maintained throughout. Only zero reduced-cost
// residual edges can exchange mass. A multi-source price update makes
// additional edges available after all shortest free paths are exhausted.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Cap = std::int64_t;
using Int = std::int32_t;
constexpr Int Unseen = (1 << 30);
constexpr int Free = -3, Lost = -2, Terminal = -1;
constexpr Cap Safe = (Cap(1) << 58);
struct Arc {
  Cap cap;
  int target, rev, cost;
};
struct Point {
  Cap amount = 0;
  int start = 0, stop = 0, price = 0;
  int parent = Free, sign = 0, scan = 0, next = -1, dist = 0;
  int stamp = -1;
  bool waiting = false;
};
struct Search {
  int n, head = -1, tail = -1, serial = 0;
  std::vector<Point> points;
  std::vector<Arc> arcs;
  std::vector<int> lost;
  std::int64_t routings = 0, adoptions = 0, inspections = 0, updates = 0;
  explicit Search(int size) : n(size), points(size) {}
  void count(int u, int v) {
    if (u < 0 || u >= n || v < 0 || v >= n || u == v)
      throw std::range_error("indices");
    points[u].stop++;
    points[v].stop++;
  }
  void allocate() {
    int total = 0;
    for (auto &v : points) {
      v.start = total;
      total += v.stop;
      v.stop = v.start;
    }
    arcs.resize(total);
  }
  int link(int u, int v, int cost, Cap forward, Cap back) {
    Point &a = points[u];
    Point &b = points[v];
    const int i = a.stop++, j = b.stop++;
    const int slack = cost + a.price - b.price;
    const Cap flow = slack < 0 ? forward : slack > 0 ? -back : 0;
    arcs[i] = {forward - flow, v, j, cost};
    arcs[j] = {back + flow, u, i, -cost};
    a.amount -= flow;
    b.amount += flow;
    return i;
  }
  void activate(int k) {
    auto &v = points[k];
    if (v.waiting)
      return;
    v.waiting = true;
    v.next = -1;
    if (tail == -1)
      head = k;
    else
      points[tail].next = k;
    tail = k;
  }
  bool open(int from, int e, int sign) const {
    const auto &a = arcs[e];
    return (sign == 1 ? a.cap : arcs[a.rev].cap) > 0 &&
           points[from].price + a.cost == points[a.target].price;
  }
  int travel(int e, int side) const { return side == 1 ? e : arcs[e].rev; }
  void mark(int x) {
    points[x].parent = Lost;
    lost.push_back(x);
  }
  int distance(int k) {
    int u = k, t = 0;
    while (true) {
      auto &v = points[u];
      if (v.parent == Lost || v.parent == Free)
        return Unseen;
      if (v.stamp == serial) {
        t += v.dist;
        break;
      }
      if (v.parent == Terminal) {
        v.stamp = serial;
        v.dist = 0;
        break;
      }
      u = arcs[v.parent].target;
      t++;
      if (t >= n)
        throw std::runtime_error("parent cycle");
    }
    const int len = t;
    u = k;
    while (points[u].stamp != serial) {
      points[u].stamp = serial;
      points[u].dist = t--;
      u = arcs[points[u].parent].target;
    }
    return len;
  }
  void adopt() {
    if (++serial == Unseen) {
      for (auto &p : points)
        p.stamp = -1;
      serial = 0;
    }
    for (std::size_t t = 0; t < lost.size(); t++) {
      const int k = lost[t];
      auto &v = points[k];
      int parent = Free, len = Unseen;
      adoptions++;
      int side = v.sign;
      for (int e = v.start; e < v.stop; e++) {
        const int j = arcs[e].target;
        if (points[j].sign != side || !open(k, e, -side))
          continue;
        const int d = distance(j);
        if (d < len) {
          len = d;
          parent = e;
          if (!d)
            break;
        }
      }
      v.parent = parent;
      if (parent != Free) {
        v.dist = len + 1;
        v.stamp = serial;
        continue;
      }
      v.sign = 0;
      for (int e = v.start; e < v.stop; e++) {
        const int j = arcs[e].target;
        auto &u = points[j];
        if (u.sign != side)
          continue;
        if (u.parent == arcs[e].rev)
          mark(j);
        if (open(k, e, -side)) {
          u.scan = u.start;
          activate(j);
        }
      }
    }
    lost.clear();
  }
  void transfer(int bridge, int l, int r) {
    auto &mid = arcs[bridge];
    Cap delta = mid.cap;
    for (int side : {1, -1}) {
      int x = side > 0 ? l : r;
      for (;;) {
        const auto &t = points[x];
        if (t.parent == Terminal) {
          delta = std::min(delta, side * t.amount);
          break;
        }
        if (t.parent < 0)
          throw std::runtime_error("parent");
        delta = std::min(delta, arcs[travel(t.parent, -side)].cap);
        x = arcs[t.parent].target;
      }
    }
    if (delta <= 0)
      throw std::runtime_error("invalid path");
    routings++;
    mid.cap -= delta;
    arcs[mid.rev].cap += delta;
    for (int side : {1, -1}) {
      int x = side > 0 ? l : r;
      for (;;) {
        auto &t = points[x];
        if (t.parent == Terminal) {
          t.amount -= side * delta;
          if (!t.amount)
            mark(x);
          break;
        }
        int p = t.parent;
        auto &edge = arcs[travel(p, -side)];
        edge.cap -= delta;
        arcs[edge.rev].cap += delta;
        if (edge.cap == 0)
          mark(x);
        x = arcs[p].target;
      }
    }
    adopt();
  }
  void freeflow() {
    head = tail = -1;
    serial = 0;
    for (int i = 0; i < n; i++) {
      auto &v = points[i];
      v.stamp = -1;
      v.waiting = false;
      v.scan = v.start;
      v.dist = 0;
      v.sign = (v.amount > 0) - (v.amount < 0);
      v.parent = v.sign == 0 ? Free : Terminal;
      if (v.sign)
        activate(i);
    }
    while (head != -1) {
      int i = head;
      auto &v = points[i];
      head = v.next;
      if (head == -1)
        tail = -1;
      v.waiting = false;
      int side = v.sign;
      if (!side)
        continue;
      for (int e = v.scan; e < v.stop; e++) {
        inspections++;
        if (!open(i, e, side))
          continue;
        int j = arcs[e].target;
        auto &u = points[j];
        if (u.sign == 0) {
          u.sign = side;
          u.parent = arcs[e].rev;
          u.scan = u.start;
          activate(j);
        } else if (u.sign != side) {
          v.scan = e;
          activate(i);
          if (side > 0)
            transfer(e, i, j);
          else
            transfer(arcs[e].rev, j, i);
          break;
        }
      }
    }
  }
  std::vector<int> distances(int mode) const {
    // zero = from all supplies, plus one = from gauge, minus one = to gauge
    constexpr int MaxBucket = 80;
    using Key = std::pair<int, int>;
    std::priority_queue<Key, std::vector<Key>, std::greater<Key>> tailQueue;
    std::vector<int> d(n, Unseen);
    std::vector<std::vector<int>> buckets(MaxBucket);
    for (int i = 0; i < n; i++)
      if (mode ? i == n - 1 : points[i].amount > 0) {
        d[i] = 0;
        buckets[0].push_back(i);
      }
    int b = 0;
    for (;;) {
      int k, c;
      while (b < MaxBucket && buckets[b].empty())
        b++;
      if (b < MaxBucket) {
        k = buckets[b].back();
        buckets[b].pop_back();
        c = b;
      } else {
        if (tailQueue.empty())
          break;
        k = tailQueue.top().second;
        c = tailQueue.top().first;
        tailQueue.pop();
      }
      if (c != d[k])
        continue;
      const auto &v = points[k];
      for (int e = v.start; e < v.stop; e++) {
        auto &arc = arcs[e];
        if ((mode < 0 ? arcs[arc.rev].cap : arc.cap) <= 0)
          continue;
        int j = arc.target;
        int slack = arc.cost + v.price - points[j].price;
        if (mode < 0)
          slack = -slack;
        if (slack < 0)
          throw std::runtime_error("negative slack");
        int val = c + slack;
        if (val >= d[j])
          continue;
        d[j] = val;
        if (val < MaxBucket)
          buckets[val].push_back(j);
        else
          tailQueue.push({val, j});
      }
    }
    if (std::find(d.begin(), d.end(), Unseen) != d.end())
      throw std::runtime_error("unreachable");
    return d;
  }
  bool step() {
    Cap excess = 0;
    for (const auto &v : points)
      excess += std::max(Cap(0), v.amount);
    if (excess == 0)
      return false;
    auto d = distances(0);
    int bound = 0;
    for (int i = 0; i < n; i++)
      if (points[i].amount < 0)
        bound = std::max(bound, d[i]);
    if (bound == 0)
      throw std::runtime_error("unfinished flow");
    const int offset = std::min(d[n - 1], bound);
    for (int i = 0; i < n; i++)
      points[i].price += std::min(d[i], bound) - offset;
    return true;
  }
  void solve(Int *solution, Int *lower, Int *upper, Cap *counters) {
    do {
      freeflow();
      if (++updates > 200000)
        throw std::runtime_error("iteration limit");
    } while (step());
    auto positive = distances(1);
    auto negative = distances(-1);
    for (int i = 0; i < n; i++) {
      if (points[i].amount)
        throw std::runtime_error("flow imbalance");
      solution[i] = points[i].price;
      lower[i] = solution[i] - negative[i];
      upper[i] = solution[i] + positive[i];
    }
    counters[0] = updates;
    counters[1] = routings;
    counters[2] = adoptions;
    counters[3] = inspections;
  }
};
} // namespace
#if defined(_WIN32)
#define SP_API __declspec(dllexport)
#else
#define SP_API __attribute__((visibility("default")))
#endif
extern "C" SP_API int sp_prices(int n, int m, const Int *from, const Int *to,
                                const Int *cost, const Cap *forward,
                                const Cap *backward, const Int *start,
                                Int *answer, Int *lower, Int *upper,
                                Cap *result, Cap *counters) {
  if (n < 2 || n > 100000000 || m < 0 || m > 900000000 || !from || !to ||
      !cost || !forward || !backward || !start || !answer || !lower || !upper ||
      !result || !counters)
    return 1;
  try {
    Search s(n);
    for (int i = 0; i < n; i++) {
      if (std::abs(Cap(start[i])) > (1 << 24))
        return 2;
      s.points[i].price = start[i];
    }
    if (start[n - 1])
      return 2;
    for (int e = 0; e < m; e++) {
      if (std::abs(Cap(cost[e])) > (1 << 24) || forward[e] < 0 ||
          backward[e] < 0 || forward[e] > Safe || backward[e] > Safe)
        return 3;
      s.count(from[e], to[e]);
    }
    s.allocate();
    Cap sent = 0;
    for (int e = 0; e < m; e++) {
      int j = s.link(from[e], to[e], cost[e], forward[e], backward[e]);
      Cap f = forward[e] - s.arcs[j].cap;
      sent += std::abs(f);
      if (sent > Safe)
        return 4;
      result[e] = j;
    }
    s.solve(answer, lower, upper, counters);
    for (int e = 0; e < m; e++)
      result[e] = forward[e] - s.arcs[result[e]].cap;
    return 0;
  } catch (std::bad_alloc &) {
    return 5;
  } catch (std::range_error &) {
    return 6;
  } catch (std::exception &) {
    return 7;
  }
}
