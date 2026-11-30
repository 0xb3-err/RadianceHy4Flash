/* pin_gate.h -- the startup gate over pinned host memory left swappable, the cgroup v2 guard that
 * can make it unswappable, and the line the stall dump adds (issue #272 follow-up).
 *
 * kfd_evict.h counts what mlock2 could not lock. That count is only a warning at bring-up, while
 * the process then serves for hours with the cards' host mirrors on the LRU: one swap-out evicts
 * every queue of the process on every card, and a stop longer than scheduler.stuck-exit ends it.
 * This gate makes the state a startup decision instead of a warning:
 *
 *   - engage_swap_guard: when some pinned memory is unlocked, write 0 to this process's own
 *     cgroup v2 memory.swap.max. Unprivileged, bounded to the process's own cgroup, and a no-op
 *     on cgroup v1 or when the file is absent or not writable. It never fails the start.
 *   - pin_swap_gate: allow when this process cannot swap, when less than 1 GiB is unlocked, or
 *     when RADIANCE_ALLOW_SWAPPABLE_PIN=1; deny otherwise.
 *   - pin_swap_message: the one wording shared by the gate's refusal and the stall dump's line.
 *
 * Everything here is usable without a card. The cgroup reads/writes take explicit paths so the
 * tests exercise the logic on a temporary tree and never touch /sys/fs/cgroup. */
#pragma once

#include <cstdint>
#include <string>

namespace rad {

/* Below this much unlocked pinned memory the gate allows: an eviction of a few hundred KiB is
 * not the hours-long stall #272 describes, and a small refusal is not worth refusing to serve. */
inline constexpr int64_t kPinSwapGateMinUnlocked = (int64_t)1 << 30;  /* 1 GiB */

/* The override that lets a serve start with swappable card-mapped memory. */
inline constexpr const char* kPinSwapGateOverrideEnv = "RADIANCE_ALLOW_SWAPPABLE_PIN";

struct PinSwapGateDecision {
    bool        allow = true;
    std::string message;  /* one line, always filled */
};

/* The one wording: RLIMIT_MEMLOCK, the unlocked bytes, the exact remedies, and the override.
 * `pinned_bytes` is the whole pinned total (0 when unknown); `memlock_soft` is bytes, -2 for
 * unlimited, -1 for unknown. */
std::string pin_swap_message(int64_t pinned_bytes, int64_t unlocked_bytes,
                             int64_t memlock_soft);

/* Deny only when this process can still swap, at least 1 GiB is unlocked, and the override is
 * not set. `pinned_bytes` is reported, not tested. */
PinSwapGateDecision pin_swap_gate(int64_t pinned_bytes, int64_t unlocked_bytes, bool swap_active,
                                  bool allow_override, int64_t memlock_soft = -1);

/* Whether the stall dump adds the gate's line: the driver's evicted_ms grew since the previous
 * dump and the process still has pinned memory that is not locked. */
bool pin_swap_dump_wanted(int64_t evicted_grew_ms, int64_t unlocked_bytes);

/* The stall dump's line. Same wording as the gate's refusal, prefixed to say where it comes from. */
std::string pin_swap_dump_line(int64_t unlocked_bytes, int64_t memlock_soft);

/* The current soft RLIMIT_MEMLOCK: bytes, -2 unlimited, -1 unreadable. */
int64_t pin_swap_memlock_soft();

/* ------------------------------------------------------------------ the cgroup v2 swap guard */

enum class SwapMaxAction {
    no_cgroup_v2,  /* /proc/self/cgroup has no 0:: line: cgroup v1, or no cgroup */
    no_swap_max,   /* memory.swap.max is absent at this cgroup (controller not delegated) */
    unreadable,    /* the file exists but its value cannot be read */
    already_zero,  /* it is already 0: nothing to write */
    write_zero,    /* it holds another value and the file is writable */
    unwritable,    /* it needs the write and the file cannot be opened for it */
};

/* The cgroup v2 path from /proc/self/cgroup: the text after the single 0:: line. Empty when
 * there is no such line (v1, or a kernel without cgroup v2). */
std::string parse_cgroup_v2_path(const std::string& proc_self_cgroup);

/* <root><cgroup>/memory.swap.max, or empty when the cgroup path is empty. */
std::string cgroup_swap_max_path(const std::string& cgroup_root,
                                 const std::string& cgroup_v2_path);

/* The pure decision: what to do given the file's current text and whether it exists and can be
 * opened for writing. A current value of "0" wins over unwritable: there is nothing to write. */
SwapMaxAction plan_swap_max(const std::string& current_value, bool exists, bool writable);

struct SwapGuardOutcome {
    SwapMaxAction action = SwapMaxAction::no_cgroup_v2;
    std::string   path;      /* the file considered, empty when there is no cgroup v2 path */
    std::string   previous;  /* what it held before, empty when unreadable/absent */
    std::string   message;   /* one line: what was done, why, the bytes and the previous value */
    bool          swap_blocked = false;  /* memory.swap.max is 0 after the call */
};

/* Locate this process's cgroup v2 memory.swap.max and, when some pinned memory is unlocked, set
 * it to 0. Explicit paths for the tests; the defaults are the real ones. Never touches a parent
 * cgroup and never fails the start. */
SwapGuardOutcome engage_swap_guard(int64_t unlocked_bytes, const std::string& cgroup_root,
                                   const std::string& proc_self_cgroup_path);
SwapGuardOutcome engage_swap_guard(int64_t unlocked_bytes);

/* The current memory.swap.max value of this process (trimmed), or empty when it cannot be read
 * or does not exist (cgroup v1, or the memory controller is not delegated here). */
std::string process_swap_max(const std::string& cgroup_root,
                             const std::string& proc_self_cgroup_path);
std::string process_swap_max();

/* Whether this process can still be swapped out: false when the host has no swap, or when its
 * memory.swap.max is exactly 0. A missing value (v1, not delegated) counts as swappable, because
 * this process may still be swapped then. `host_swap_bytes` < 0 is unknown and counts as swap. */
bool process_can_swap(const std::string& swap_max_value, int64_t host_swap_bytes);

/* SwapTotal from /proc/meminfo in bytes, -1 when unreadable. */
int64_t host_swap_total_bytes();

}  /* namespace rad */