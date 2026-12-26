// event_stats.h -- one reading of the EVENTS queues, for GET /metrics.
//
// EventBus::stats() (events.h) fills it on the thread that serves the scrape;
// render_events_prometheus (csrc/server/prom_render.h) turns it into text. Plain
// values only, so the renderer needs no lock and no EventBus.
//
// The reading is not one atomic cut. `written` and `lost` are two relaxed loads
// of counters that the driver thread and the watchdog add to without a lock, so
// the reader can see a loss before the write it belongs to. `stats` raises
// `written` to `lost` in that case: written >= lost in every reading, and
// neither ever goes down while one provider stays attached. `written` can be
// short of the true count by the writes in flight during the reading. Both
// start again at 0 when the provider changes (load and test reset only).
#pragma once

#include <cstdint>

#include "tnd/plugin/events.h"

namespace tnd {
namespace plugin_host {

struct EventClassStats {
  bool on = false;  // a provider subscribed to this class; the others are not rendered
  // Records the engine produced for the class since the provider attached, the
  // lost ones included. It is the class's next `seq`. A record that reached its
  // queue is one of `written - lost`.
  uint64_t written = 0;
  // Records lost: refused by a full share, dropped by the full lossy ring, or
  // lost in the fault hand-off. The same count `drain` carries for the class.
  uint64_t lost = 0;
  // Records written and not yet collected. A share counts a record until the
  // `drain` call that took it has returned, so a provider stuck inside `drain`
  // still shows them. The lossy ring counts only the records still in the ring:
  // a record leaves it when `events_pump` takes it, so a provider stuck inside
  // `drain` can show 0 here for OPERATIONS.
  uint64_t waiting = 0;
  // The most records the class's queue holds: its share, or the lossy ring.
  uint64_t size = 0;
  // CLOCK_MONOTONIC ns of the provider's last collection for this class: the end
  // of the last `events_pump` call that took a record of the class or found none
  // waiting. Before the first such call it is the time the provider attached.
  uint64_t collected_ns = 0;
};

struct EventStats {
  bool any = false;     // at least one class is on; false renders nothing
  uint64_t now_ns = 0;  // CLOCK_MONOTONIC ns when the reading was taken
  EventClassStats cls[TND_EV_N_CLASSES];
};

} // namespace plugin_host
} // namespace tnd
