/* pin_gate.cpp -- see pin_gate.h. */
#include "device/pin_gate.h"

#include "rad_internal.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

std::string trim(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace((unsigned char)s[b])) ++b;
    while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
    return s.substr(b, e - b);
}

bool read_file(const std::string& path, std::string* out) {
    std::ifstream f(path);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    if (!f.good() && !f.eof()) return false;
    *out = ss.str();
    return true;
}

std::string limit_name(int64_t memlock_soft) {
    return memlock_soft == -2 ? std::string("unlimited")
           : memlock_soft < 0 ? std::string("unknown")
                              : humanb(memlock_soft);
}

}  /* namespace */

std::string pin_swap_message(int64_t pinned_bytes, int64_t unlocked_bytes,
                             int64_t memlock_soft) {
    const std::string pinned =
        pinned_bytes > unlocked_bytes
            ? fmt("%s of the %s of host memory", humanb(unlocked_bytes).c_str(),
                  humanb(pinned_bytes).c_str())
            : fmt("%s of the pinned host memory", humanb(unlocked_bytes).c_str());
    return fmt("RLIMIT_MEMLOCK is %s: %s the cards map is not locked against swap. "
               "If this process can still swap, reclaim may swap it out, and every swap-out "
               "evicts every queue of this process on every card until the pages are read back "
               "in; raise the limit (systemd LimitMEMLOCK=infinity, docker --ulimit memlock=-1, "
               "ulimit -l unlimited), or set RADIANCE_ALLOW_SWAPPABLE_PIN=1 to serve anyway",
               limit_name(memlock_soft).c_str(), pinned.c_str());
}

PinSwapGateDecision pin_swap_gate(int64_t pinned_bytes, int64_t unlocked_bytes, bool swap_active,
                                  bool allow_override, int64_t memlock_soft) {
    const std::string why = pin_swap_message(pinned_bytes, std::max<int64_t>(unlocked_bytes, 0),
                                             memlock_soft);
    PinSwapGateDecision d;
    if (!swap_active) {
        d.allow = true;
        d.message = fmt("pin swap gate: allowed, this process cannot be swapped out; %s", why.c_str());
        return d;
    }
    if (unlocked_bytes < kPinSwapGateMinUnlocked) {
        d.allow = true;
        d.message = fmt("pin swap gate: allowed, less than %s of pinned memory is unlocked; %s",
                        humanb(kPinSwapGateMinUnlocked).c_str(), why.c_str());
        return d;
    }
    if (allow_override) {
        d.allow = true;
        d.message = fmt("pin swap gate: allowed by RADIANCE_ALLOW_SWAPPABLE_PIN=1; %s", why.c_str());
        return d;
    }
    d.allow = false;
    d.message = fmt("pin swap gate: refusing to serve, this configuration can deadlock the cards; "
                    "%s", why.c_str());
    return d;
}

bool pin_swap_dump_wanted(int64_t evicted_grew_ms, int64_t unlocked_bytes) {
    return evicted_grew_ms > 0 && unlocked_bytes > 0;
}

std::string pin_swap_dump_line(int64_t unlocked_bytes, int64_t memlock_soft) {
    return fmt("pin swap gate: the driver's eviction is growing while %s of card-mapped host "
               "memory is still swappable: %s",
               humanb(std::max<int64_t>(unlocked_bytes, 0)).c_str(),
               pin_swap_message(unlocked_bytes, unlocked_bytes, memlock_soft).c_str());
}

int64_t pin_swap_memlock_soft() {
    struct rlimit rl {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return -1;
    if (rl.rlim_cur == RLIM_INFINITY) return -2;
    return (int64_t)rl.rlim_cur;
}

std::string parse_cgroup_v2_path(const std::string& proc_self_cgroup) {
    size_t at = 0;
    while (at <= proc_self_cgroup.size()) {
        size_t nl = proc_self_cgroup.find('\n', at);
        if (nl == std::string::npos) nl = proc_self_cgroup.size();
        std::string line = proc_self_cgroup.substr(at, nl - at);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() >= 3 && line.compare(0, 3, "0::") == 0)
            return line.substr(3);
        if (nl == proc_self_cgroup.size()) break;
        at = nl + 1;
    }
    return {};
}

std::string cgroup_swap_max_path(const std::string& cgroup_root,
                                 const std::string& cgroup_v2_path) {
    if (cgroup_v2_path.empty()) return {};
    if (cgroup_v2_path.back() == '/')
        return cgroup_root + cgroup_v2_path + "memory.swap.max";
    return cgroup_root + cgroup_v2_path + "/memory.swap.max";
}

SwapMaxAction plan_swap_max(const std::string& current_value, bool exists, bool writable) {
    if (!exists) return SwapMaxAction::no_swap_max;
    const std::string v = trim(current_value);
    if (v.empty()) return SwapMaxAction::unreadable;
    if (v == "0") return SwapMaxAction::already_zero;
    if (!writable) return SwapMaxAction::unwritable;
    return SwapMaxAction::write_zero;
}

std::string process_swap_max(const std::string& cgroup_root,
                             const std::string& proc_self_cgroup_path) {
    std::string text;
    if (!read_file(proc_self_cgroup_path, &text)) return {};
    const std::string path = cgroup_swap_max_path(cgroup_root, parse_cgroup_v2_path(text));
    if (path.empty()) return {};
    std::string value;
    if (!read_file(path, &value)) return {};
    return trim(value);
}

std::string process_swap_max() {
    return process_swap_max("/sys/fs/cgroup", "/proc/self/cgroup");
}

bool process_can_swap(const std::string& swap_max_value, int64_t host_swap_bytes) {
    if (host_swap_bytes == 0) return false;
    return trim(swap_max_value) != "0";
}

int64_t host_swap_total_bytes() {
    std::ifstream f("/proc/meminfo");
    if (!f) return -1;
    std::string key;
    long long value = 0;
    std::string unit;
    while (f >> key >> value) {
        std::getline(f, unit);
        if (key == "SwapTotal:") return (int64_t)value * 1024;
    }
    return -1;
}

SwapGuardOutcome engage_swap_guard(int64_t unlocked_bytes, const std::string& cgroup_root,
                                   const std::string& proc_self_cgroup_path) {
    SwapGuardOutcome o;
    std::string text;
    if (!read_file(proc_self_cgroup_path, &text)) {
        o.action = SwapMaxAction::no_cgroup_v2;
        o.message = fmt("device: %s of card-mapped host memory is not locked against swap, but "
                        "%s cannot be read, so memory.swap.max is left alone",
                        humanb(std::max<int64_t>(unlocked_bytes, 0)).c_str(),
                        proc_self_cgroup_path.c_str());
        return o;
    }
    const std::string v2 = parse_cgroup_v2_path(text);
    if (v2.empty()) {
        o.action = SwapMaxAction::no_cgroup_v2;
        o.message = fmt("device: %s of card-mapped host memory is not locked against swap, but "
                        "this process is not in a cgroup v2 hierarchy (no 0:: line in %s); "
                        "memory.swap.max is left alone",
                        humanb(std::max<int64_t>(unlocked_bytes, 0)).c_str(),
                        proc_self_cgroup_path.c_str());
        return o;
    }
    o.path = cgroup_swap_max_path(cgroup_root, v2);
    struct stat st {};
    const bool exists = ::stat(o.path.c_str(), &st) == 0;
    std::string current;
    if (exists && !read_file(o.path, &current)) current.clear();
    if (exists) o.previous = trim(current);
    const bool writable = exists && ::access(o.path.c_str(), W_OK) == 0;
    o.action = plan_swap_max(current, exists, writable);
    const std::string unlocked = humanb(std::max<int64_t>(unlocked_bytes, 0));

    switch (o.action) {
    case SwapMaxAction::no_cgroup_v2:
        break;  /* handled above */
    case SwapMaxAction::no_swap_max:
        o.message = fmt("device: %s of card-mapped host memory is not locked against swap, but "
                        "%s does not exist (the memory controller is not delegated here, or this "
                        "is cgroup v1); memory.swap.max is left alone",
                        unlocked.c_str(), o.path.c_str());
        break;
    case SwapMaxAction::unreadable:
        o.message = fmt("device: %s of card-mapped host memory is not locked against swap, but "
                        "%s cannot be read; memory.swap.max is left alone",
                        unlocked.c_str(), o.path.c_str());
        break;
    case SwapMaxAction::already_zero:
        o.swap_blocked = true;
        o.message = fmt("device: %s of card-mapped host memory is not locked against swap; %s is "
                        "already 0, so this process cannot swap and nothing was written",
                        unlocked.c_str(), o.path.c_str());
        break;
    case SwapMaxAction::unwritable:
        o.message = fmt("device: %s of card-mapped host memory is not locked against swap, but "
                        "%s (currently '%s') is not writable from this process; memory.swap.max "
                        "is left alone",
                        unlocked.c_str(), o.path.c_str(), o.previous.c_str());
        break;
    case SwapMaxAction::write_zero: {
        std::ofstream f(o.path, std::ios::out | std::ios::trunc);
        if (f) {
            f << "0\n";
            f.flush();
        }
        if (f.good()) {
            o.swap_blocked = true;
            o.message = fmt("device: %s of card-mapped host memory is not locked against swap; "
                            "wrote 0 to %s (was '%s'), so this process cannot swap and the cards' "
                            "MMU notifier cannot be fired by reclaim",
                            unlocked.c_str(), o.path.c_str(), o.previous.c_str());
        } else {
            o.action = SwapMaxAction::unwritable;
            o.message = fmt("device: %s of card-mapped host memory is not locked against swap, but "
                            "writing 0 to %s (currently '%s') failed; memory.swap.max is left "
                            "alone",
                            unlocked.c_str(), o.path.c_str(), o.previous.c_str());
        }
        break;
    }
    }
    return o;
}

SwapGuardOutcome engage_swap_guard(int64_t unlocked_bytes) {
    return engage_swap_guard(unlocked_bytes, "/sys/fs/cgroup", "/proc/self/cgroup");
}

}  /* namespace rad */