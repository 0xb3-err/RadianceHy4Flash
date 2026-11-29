/* pin_gate_test.cpp -- issue #272 follow-up without a card: the startup gate over pinned host
 * memory left swappable, its one message, the stall dump's line, and the cgroup v2 swap guard.
 *
 * The guard is exercised on a temporary tree through its explicit root and /proc/self/cgroup
 * arguments; nothing here reads or writes /sys/fs/cgroup. */
#include "rad_test.h"

#include "device/pin_gate.h"
#include "rad_internal.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

using namespace rad;

namespace {

struct TmpTree {
    std::string root;
    TmpTree() {
        std::string t = radtest::tmp_path("pin.XXXXXX");
        root = mkdtemp(t.data()) ? t : "";
    }
    void put(const std::string& rel, const std::string& text) const {
        std::filesystem::create_directories(std::filesystem::path(root + rel).parent_path());
        std::ofstream(root + rel) << text;
    }
};

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool has(const std::string& s, const char* what) {
    return s.find(what) != std::string::npos;
}

constexpr int64_t MiB = (int64_t)1 << 20, GiB = (int64_t)1 << 30;

}  /* namespace */

TEST(gate_allows_without_swap_below_one_gib_or_with_the_override) {
    const int64_t limit = 8 * MiB;
    CHECK(pin_swap_gate(70 * GiB, 0, true, false, limit).allow);
    CHECK(pin_swap_gate(70 * GiB, GiB - 1, true, false, limit).allow);
    CHECK(pin_swap_gate(70 * GiB, 70 * GiB, false, false, limit).allow);
    CHECK(pin_swap_gate(70 * GiB, 70 * GiB, true, true, limit).allow);
    CHECK(pin_swap_gate(0, 0, true, false, limit).allow);
}

TEST(gate_denies_at_one_gib_and_the_message_names_limit_and_remedies) {
    const PinSwapGateDecision d = pin_swap_gate(70 * GiB, 70 * GiB, true, false, 8 * MiB);
    CHECK(!d.allow);
    CHECK(has(d.message, "RLIMIT_MEMLOCK"));
    CHECK(has(d.message, "8.00 MiB"));
    CHECK(has(d.message, "70.00 GiB"));
    CHECK(has(d.message, "systemd LimitMEMLOCK=infinity"));
    CHECK(has(d.message, "docker --ulimit memlock=-1"));
    CHECK(has(d.message, "ulimit -l unlimited"));
    CHECK(has(d.message, "RADIANCE_ALLOW_SWAPPABLE_PIN=1"));

    const PinSwapGateDecision unlimited = pin_swap_gate(70 * GiB, 70 * GiB, true, false, -2);
    CHECK(has(unlimited.message, "unlimited"));
}

TEST(dump_line_is_composed_only_when_eviction_grew_and_memory_is_unlocked) {
    CHECK(pin_swap_dump_wanted(1, 1));
    CHECK(!pin_swap_dump_wanted(0, 1));
    CHECK(!pin_swap_dump_wanted(1, 0));
    CHECK(!pin_swap_dump_wanted(-1, 1));

    const std::string line = pin_swap_dump_line(70 * GiB, 8 * MiB);
    CHECK(has(line, "growing"));
    CHECK(has(line, "RLIMIT_MEMLOCK"));
    CHECK(has(line, "70.00 GiB"));
    CHECK(has(line, "systemd LimitMEMLOCK=infinity"));
    CHECK_EQ(line, pin_swap_dump_line(70 * GiB, 8 * MiB));
}

TEST(cgroup_v2_path_is_the_zero_line_only) {
    CHECK_EQ(parse_cgroup_v2_path(
                 "12:memory:/legacy\n"
                 "0::/user.slice/user-1000.slice/session.scope\n"),
             std::string("/user.slice/user-1000.slice/session.scope"));
    CHECK_EQ(parse_cgroup_v2_path("12:memory:/legacy\n1:name=systemd:/x\n"), std::string());
    CHECK_EQ(parse_cgroup_v2_path(""), std::string());
    CHECK_EQ(parse_cgroup_v2_path("0::/\n"), std::string("/"));
    CHECK_EQ(cgroup_swap_max_path("/sys/fs/cgroup", "/a/b"),
             std::string("/sys/fs/cgroup/a/b/memory.swap.max"));
    CHECK_EQ(cgroup_swap_max_path("/sys/fs/cgroup", "/"),
             std::string("/sys/fs/cgroup/memory.swap.max"));
    CHECK_EQ(cgroup_swap_max_path("/sys/fs/cgroup", ""), std::string());
}

TEST(swap_max_plan_skips_zero_and_noops_when_unwritable_or_absent) {
    CHECK(plan_swap_max("0\n", true, true) == SwapMaxAction::already_zero);
    CHECK(plan_swap_max("0\n", true, false) == SwapMaxAction::already_zero);
    CHECK(plan_swap_max("max\n", true, true) == SwapMaxAction::write_zero);
    CHECK(plan_swap_max("1024\n", true, true) == SwapMaxAction::write_zero);
    CHECK(plan_swap_max("max\n", true, false) == SwapMaxAction::unwritable);
    CHECK(plan_swap_max("", false, true) == SwapMaxAction::no_swap_max);
    CHECK(plan_swap_max("", true, true) == SwapMaxAction::unreadable);
}

TEST(swap_guard_writes_zero_once_and_is_a_noop_on_v1) {
    TmpTree t;
    REQUIRE(!t.root.empty());
    t.put("/cgroup/test.scope/memory.swap.max", "max\n");
    t.put("/proc/self/cgroup", "12:memory:/legacy\n0::/test.scope\n");
    const std::string proc = t.root + "/proc/self/cgroup";
    const std::string root = t.root + "/cgroup";

    const SwapGuardOutcome a = engage_swap_guard(70 * GiB, root, proc);
    CHECK(a.action == SwapMaxAction::write_zero);
    CHECK(a.swap_blocked);
    CHECK_EQ(a.path, std::string(root + "/test.scope/memory.swap.max"));
    CHECK_EQ(a.previous, std::string("max"));
    CHECK(has(a.message, "70.00 GiB"));
    CHECK(has(a.message, "wrote 0"));
    CHECK(has(a.message, "was 'max'"));
    CHECK_EQ(slurp(a.path), std::string("0\n"));

    const SwapGuardOutcome b = engage_swap_guard(70 * GiB, root, proc);
    CHECK(b.action == SwapMaxAction::already_zero);
    CHECK(b.swap_blocked);
    CHECK(has(b.message, "already 0"));
    CHECK(has(b.message, "nothing was written"));

    t.put("/proc/self/cgroup_v1", "12:memory:/legacy\n1:name=systemd:/x\n");
    const SwapGuardOutcome c =
        engage_swap_guard(70 * GiB, root, t.root + "/proc/self/cgroup_v1");
    CHECK(c.action == SwapMaxAction::no_cgroup_v2);
    CHECK(!c.swap_blocked);
    CHECK(c.path.empty());
    CHECK(has(c.message, "not in a cgroup v2"));

    t.put("/proc/self/cgroup_missing", "0::/missing.scope\n");
    const SwapGuardOutcome d =
        engage_swap_guard(70 * GiB, root, t.root + "/proc/self/cgroup_missing");
    CHECK(d.action == SwapMaxAction::no_swap_max);
    CHECK(!d.swap_blocked);
    CHECK(has(d.message, "does not exist"));
}

TEST(process_can_swap_reads_zero_and_host_swap) {
    CHECK(!process_can_swap("0", 99 * GiB));
    CHECK(!process_can_swap("0\n", -1));
    CHECK(!process_can_swap("max", 0));
    CHECK(process_can_swap("max", 99 * GiB));
    CHECK(process_can_swap("", 99 * GiB));  /* cgroup v1 or memory controller not delegated */
}
RAD_TEST_MAIN()
