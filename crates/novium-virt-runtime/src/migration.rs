//! NVE-unique live migration.
//!
//! A running request can be evacuated from a device that is heating up toward
//! its throttle point *before* the throttle actually hits, provided a cooler,
//! sufficiently fast and idle-enough destination exists and the move pays for
//! itself. Decisions are deliberately conservative: every planner input is
//! guarded, and a plan is only produced when the thermal score improvement
//! beats the cost of copying the request state over the slower interconnect.

use novium_virt_core::{DeviceSpec, ThermalPolicy, ThermalReading};

/// Tunables for preemptive thermal migration.
#[derive(Debug, Clone)]
pub struct MigrationPolicy {
    /// Temperature at which the source device is considered at risk.
    pub trigger_temp_c: f32,
    /// Maximum temperature a destination may have.
    pub target_temp_c: f32,
    /// Minimum temperature difference required to justify the move.
    pub min_temp_gain_c: f32,
    /// Minimum sustained memory bandwidth of the destination, in GB/s.
    pub min_bandwidth_gbps: f64,
    /// Maximum number of migrations admitted per rolling minute.
    pub max_per_minute: usize,
}

impl Default for MigrationPolicy {
    fn default() -> Self {
        Self {
            trigger_temp_c: 75.0,
            target_temp_c: 55.0,
            min_temp_gain_c: 8.0,
            min_bandwidth_gbps: 10.0,
            max_per_minute: 4,
        }
    }
}

const WINDOW_MS: u64 = 60_000;

/// Projected remaining useful work used to amortize a migration decision (ms).
/// A move only pays off if the thermal improvement over this horizon beats the
/// one-off cost of transferring live request state.
const HORIZON_MS: f64 = 100.0;

/// Rolling one-minute admission budget.
///
/// Call [`MigrationBudget::allow`] first (it advances the window on a hole in
/// time), then [`MigrationBudget::record`] once the migration is committed.
#[derive(Debug, Clone, Default)]
pub struct MigrationBudget {
    count: usize,
    window_start_ms: u64,
}

impl MigrationBudget {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether another migration may be admitted at `now_ms`.
    pub fn allow(&mut self, now_ms: u64, max: usize) -> bool {
        if self.window_start_ms == 0 || now_ms.saturating_sub(self.window_start_ms) >= WINDOW_MS {
            self.window_start_ms = now_ms.max(1);
            self.count = 0;
        }
        self.count < max
    }

    /// Consume one slot in the current window.
    pub fn record(&mut self) {
        self.count = self.count.saturating_add(1);
    }

    /// Number of migrations admitted in the current window.
    pub fn used(&self) -> usize {
        self.count
    }
}

/// A concrete, justified migration decision.
#[derive(Debug, Clone)]
pub struct MigrationPlan {
    pub from: usize,
    pub to: usize,
    pub reason: String,
    /// Net saved milliseconds: thermal improvement minus migration cost.
    pub expected_gain_ms: f64,
}

/// Decide whether a request on `current` should be moved, and where.
///
/// `devices` and `readings` are index-parallel; a `None` reading carries no
/// thermal penalty and therefore never triggers a migration. Bandwidths are
/// compared against the policy in MB/s (`min_bandwidth_gbps * 1000`).
pub fn plan_migration(
    devices: &[DeviceSpec],
    readings: &[Option<ThermalReading>],
    current: usize,
    req_bytes: u64,
    policy: &MigrationPolicy,
) -> Option<MigrationPlan> {
    let source = devices.get(current)?;
    let source_reading = readings.get(current)?.as_ref()?;

    if !source_reading.temp_c.is_finite() || source_reading.temp_c <= policy.trigger_temp_c {
        return None;
    }

    let thermal = ThermalPolicy::default();
    let source_score = thermal.score(source, Some(source_reading)) as f64;
    if source_score <= 0.0 {
        return None;
    }

    // Thermal penalty inflates effective service time by 1 / score. Amortize
    // over a projected work horizon; `req_bytes` only drives the one-off copy.
    let source_ms = HORIZON_MS / source_score;

    let mut candidates: Vec<(f32, usize, f64, String)> = Vec::new();

    for (idx, device) in devices.iter().enumerate() {
        if idx == current {
            continue;
        }
        let reading = match readings.get(idx).and_then(|r| r.as_ref()) {
            Some(r) => r,
            None => continue,
        };
        if !reading.temp_c.is_finite()
            || reading.throttled
            || reading.temp_c > policy.target_temp_c
            || source_reading.temp_c - reading.temp_c < policy.min_temp_gain_c
        {
            continue;
        }
        let needed_bw = policy.min_bandwidth_gbps * 1000.0;
        if !needed_bw.is_finite()
            || !device.mem_bw_mbps.is_finite()
            || device.mem_bw_mbps < needed_bw
        {
            continue;
        }

        let dest_score = thermal.score(device, Some(reading)) as f64;
        if dest_score <= 0.0 {
            continue;
        }
        let dest_ms = HORIZON_MS / dest_score;

        // State must cross the slower of the two links; handoff adds one hop.
        let link_bw = source.mem_bw_mbps.min(device.mem_bw_mbps);
        if !link_bw.is_finite() || link_bw <= 0.0 {
            continue;
        }
        let copy_ms = req_bytes as f64 / (link_bw * 1e6) * 1e3 + device.latency_us.max(0.0) / 1e3;
        let gain_ms = source_ms - dest_ms - copy_ms;
        if !gain_ms.is_finite() || gain_ms <= 0.0 {
            continue;
        }

        let reason = format!(
            "thermal: {:.1}C -> {:.1}C, {:.1} ms net gain (copy {:.2} ms)",
            source_reading.temp_c, reading.temp_c, gain_ms, copy_ms
        );
        candidates.push((reading.temp_c, idx, gain_ms, reason));
    }

    // Coolest viable destination wins; ties break on larger net gain.
    candidates.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal))
    });

    let (_, to, expected_gain_ms, reason) = candidates.into_iter().next()?;
    Some(MigrationPlan {
        from: current,
        to,
        reason,
        expected_gain_ms,
    })
}

/// Stateless hysteresis check for telemetry-driven callers.
///
/// Above `trigger_temp_c` migration is justified; at or below `target_temp_c`
/// it is not. Inside the dead band the midpoint is used as the conservative
/// "armed" line: callers with persistent state should prefer
/// [`MigrationHysteresis`] to remember which way the temperature crossed it.
pub fn should_preemptively_migrate(temp_c: f32, policy: &MigrationPolicy) -> bool {
    if !temp_c.is_finite() {
        return false;
    }
    if temp_c >= policy.trigger_temp_c {
        return true;
    }
    if temp_c <= policy.target_temp_c {
        return false;
    }
    let span = (policy.trigger_temp_c - policy.target_temp_c).max(f32::EPSILON);
    temp_c > policy.target_temp_c + 0.5 * span
}

/// Stateful two-threshold latch: arm at the trigger, release at the target.
#[derive(Debug, Clone, Default)]
pub struct MigrationHysteresis {
    armed: bool,
}

impl MigrationHysteresis {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Feed one temperature sample and return the latched decision.
    pub fn update(&mut self, temp_c: f32, policy: &MigrationPolicy) -> bool {
        if temp_c.is_finite() {
            if temp_c >= policy.trigger_temp_c {
                self.armed = true;
            } else if temp_c <= policy.target_temp_c {
                self.armed = false;
            }
        }
        self.armed
    }
}

/// Append-only audit trail of committed migrations.
#[derive(Debug, Clone, Default)]
pub struct MigrationLog {
    entries: Vec<(u64, usize, usize, String)>,
}

impl MigrationLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, now_ms: u64, from: usize, to: usize, reason: impl Into<String>) {
        self.entries.push((now_ms, from, to, reason.into()));
    }

    /// The last `n` entries, oldest first (fewer if fewer are recorded).
    pub fn recent(&self, n: usize) -> &[(u64, usize, usize, String)] {
        &self.entries[self.entries.len().saturating_sub(n)..]
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use novium_virt_core::Arch;

    fn dev(id: &str, bw_gbps: f64) -> DeviceSpec {
        DeviceSpec::with_network(
            id,
            Arch::CudaGpu,
            100.0,
            16 * 1024,
            bw_gbps * 1000.0,
            10.0,
            0,
            None,
            0,
        )
    }

    fn reading(id: &str, temp_c: f32, throttled: bool) -> Option<ThermalReading> {
        Some(ThermalReading {
            device_id: id.to_string(),
            temp_c,
            power_w: 100.0,
            throttled,
        })
    }

    fn devices() -> Vec<DeviceSpec> {
        vec![
            dev("cuda:0", 32.0),
            dev("cuda:1", 32.0),
            dev("cuda:2", 32.0),
        ]
    }

    #[test]
    fn hot_device_triggers_cool_target() {
        let p = MigrationPolicy::default();
        let d = devices();
        let r = vec![
            reading("cuda:0", 82.0, false),
            reading("cuda:1", 68.0, false),
            reading("cuda:2", 45.0, false),
        ];
        let plan = plan_migration(&d, &r, 0, 64 << 20, &p).expect("plan expected");
        assert_eq!(plan.from, 0);
        assert_eq!(plan.to, 2);
        assert!(plan.expected_gain_ms > 0.0);
    }

    #[test]
    fn no_migration_when_all_cool() {
        let p = MigrationPolicy::default();
        let d = devices();
        let r = vec![
            reading("cuda:0", 50.0, false),
            reading("cuda:1", 40.0, false),
            reading("cuda:2", 30.0, false),
        ];
        assert!(plan_migration(&d, &r, 0, 64 << 20, &p).is_none());
    }

    #[test]
    fn rate_limit_enforced() {
        let mut b = MigrationBudget::new();
        assert!(b.allow(1_000, 2));
        b.record();
        assert!(b.allow(2_000, 2));
        b.record();
        assert!(!b.allow(3_000, 2));
        // Window rolls over after one minute.
        assert!(b.allow(62_000, 2));
        assert_eq!(b.used(), 0);
    }

    #[test]
    fn bandwidth_rejection() {
        let p = MigrationPolicy::default();
        let d = vec![dev("cuda:0", 32.0), dev("cuda:1", 4.0)];
        let r = vec![
            reading("cuda:0", 80.0, false),
            reading("cuda:1", 40.0, false),
        ];
        assert!(plan_migration(&d, &r, 0, 64 << 20, &p).is_none());
    }

    #[test]
    fn hysteresis_dead_band_and_latch() {
        let p = MigrationPolicy::default();
        assert!(should_preemptively_migrate(80.0, &p));
        assert!(!should_preemptively_migrate(50.0, &p));
        assert!(!should_preemptively_migrate(65.0, &p));

        let mut h = MigrationHysteresis::new();
        assert!(h.update(76.0, &p));
        // Still armed in the dead band after cooling past the trigger.
        assert!(h.update(70.0, &p));
        assert!(!h.update(54.0, &p));
        // Cold start inside the band stays disarmed.
        assert!(!MigrationHysteresis::new().update(70.0, &p));
    }

    #[test]
    fn expected_gain_is_positive_and_log_records() {
        let p = MigrationPolicy::default();
        let d = devices();
        let r = vec![
            reading("cuda:0", 82.0, false),
            reading("cuda:1", 35.0, false),
        ];
        let plan = plan_migration(&d, &r, 0, 32 << 20, &p).expect("plan expected");
        assert!(plan.expected_gain_ms > 0.0);
        assert!(plan.reason.contains("thermal"));

        let mut log = MigrationLog::new();
        log.record(10, plan.from, plan.to, plan.reason.clone());
        log.record(20, plan.from, plan.to, "second".to_string());
        assert_eq!(log.len(), 2);
        assert_eq!(log.recent(1).len(), 1);
        assert_eq!(log.recent(1)[0].0, 20);
    }

    #[test]
    fn throttled_and_too_small_gain_targets_rejected() {
        let p = MigrationPolicy::default();
        let d = devices();
        let r = vec![
            reading("cuda:0", 80.0, false),
            reading("cuda:1", 40.0, true),
            reading("cuda:2", 72.0, false),
        ];
        assert!(plan_migration(&d, &r, 0, 64 << 20, &p).is_none());
    }
}
