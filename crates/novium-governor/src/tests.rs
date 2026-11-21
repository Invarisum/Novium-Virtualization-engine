use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use novium_errors::E_MEM_OUT_OF_BUDGET;

use super::*;

fn limits(pairs: &[(Resource, u64)]) -> HashMap<Resource, u64> {
    pairs.iter().copied().collect()
}

#[test]
fn reservation_and_release_are_exact() {
    let mut b = ResourceBudget::new(limits(&[(Resource::Vram, 100), (Resource::Ssd, 50)]));
    assert_eq!(b.used(Resource::Vram), 0);
    assert_eq!(b.free(Resource::Vram), 100);

    b.try_reserve(Resource::Vram, 40).unwrap();
    b.try_reserve(Resource::Vram, 10).unwrap();
    assert_eq!(b.used(Resource::Vram), 50);
    assert_eq!(b.free(Resource::Vram), 50);
    assert_eq!(b.utilization(Resource::Vram), 0.5);

    b.release(Resource::Vram, 30);
    assert_eq!(b.used(Resource::Vram), 20);
    b.release(Resource::Vram, 1000); // saturates at zero
    assert_eq!(b.used(Resource::Vram), 0);

    let snap = b.snapshot();
    assert_eq!(snap.limits[&Resource::Ssd], 50);
    assert_eq!(snap.used[&Resource::Vram], 0);
    assert_eq!(snap.free[&Resource::Ssd], 50);
}

#[test]
fn over_budget_error_mentions_and_carries_error_code() {
    let mut b = ResourceBudget::new(limits(&[(Resource::HostRam, 10)]));
    b.try_reserve(Resource::HostRam, 6).unwrap();

    let err = b.try_reserve(Resource::HostRam, 5).unwrap_err();
    let msg = format!("{}", err);
    assert!(msg.contains("E_MEM_OUT_OF_BUDGET"), "error was: {}", msg);
    assert!(msg.contains("3001"), "error was: {}", msg);
    assert!(format!("{:#}", err).contains("host_ram"));

    let coded = err
        .downcast_ref::<BudgetError>()
        .expect("downcastable code");
    assert_eq!(coded.code, E_MEM_OUT_OF_BUDGET);
    assert_eq!(coded.requested, 5);
    assert_eq!(coded.used, 6);
    assert_eq!(b.used(Resource::HostRam), 6, "failed reserve changed state");
}

#[test]
fn fair_share_weight_ordering_and_admission() {
    let mut f = FairShare::new();
    f.insert(TenantUsage {
        tenant: "heavy".into(),
        tokens: 1_000,
        requests: 10,
        priority: 1,
        deadline_ms: None,
    });
    f.insert(TenantUsage {
        tenant: "light".into(),
        tokens: 1,
        requests: 1,
        priority: 5,
        deadline_ms: None,
    });
    f.insert(TenantUsage {
        tenant: "sla".into(),
        tokens: 1,
        requests: 1,
        priority: 1,
        deadline_ms: Some(100),
    });

    assert!(f.weight("light") > f.weight("sla"));
    assert!(f.weight("sla") > f.weight("heavy"));
    assert_eq!(f.weight("unknown"), 0.0);

    assert!(f.admit("light", 1), "highest weight wins the only slot");
    assert!(!f.admit("heavy", 1), "lowest weight is excluded");
    assert!(!f.admit("light", 0), "zero capacity admits nobody");

    let snap = f.snapshot();
    let names: Vec<_> = snap.tenants.iter().map(|t| t.tenant.as_str()).collect();
    assert_eq!(names, vec!["heavy", "light", "sla"], "stable ordering");
}

#[test]
fn preemption_victim_prefers_no_deadline() {
    let mut f = FairShare::new();
    f.insert(TenantUsage {
        tenant: "sla".into(),
        tokens: 5_000,
        requests: 50,
        priority: 1,
        deadline_ms: Some(10),
    });
    f.insert(TenantUsage {
        tenant: "batch".into(),
        tokens: 2_000,
        requests: 20,
        priority: 1,
        deadline_ms: None,
    });
    assert_eq!(f.victim().as_deref(), Some("batch"));

    // With no deadline-free tenant left, the SLA tenant becomes the victim.
    f.set_deadline("batch", Some(500));
    assert_eq!(f.victim().as_deref(), Some("sla"));
}

#[test]
fn governor_preemption_counter_increments_on_rejection() {
    let g = Governor::new(limits(&[(Resource::Vram, 100)]));
    g.try_admit("resident", &[(Resource::Vram, 10)], 1).unwrap();
    let err = g
        .try_admit("newcomer", &[(Resource::Vram, 10)], 1)
        .unwrap_err();
    assert!(err.to_string().contains("fair-share"));
    assert_eq!(g.preemptions(), 1);
    assert_eq!(g.stats().preemptions, 1);
    // Reservations were unwound on the rejected path.
    assert_eq!(g.stats().budget.used[&Resource::Vram], 10);
}

#[test]
fn failed_reservation_releases_earlier_reservations() {
    let g = Governor::new(limits(&[(Resource::Vram, 4), (Resource::HostRam, 4)]));
    let err = g
        .try_admit("greedy", &[(Resource::Vram, 4), (Resource::HostRam, 10)], 8)
        .unwrap_err();
    assert!(err.to_string().contains("E_MEM_OUT_OF_BUDGET"));
    let stats = g.stats();
    assert_eq!(stats.budget.used[&Resource::Vram], 0);
    assert_eq!(stats.budget.used[&Resource::HostRam], 0);
}

#[test]
fn backpressure_tracks_ninety_percent_threshold() {
    let g = Governor::new(limits(&[(Resource::Vram, 10)]));
    assert!(!g.is_backpressured());

    g.try_admit("a", &[(Resource::Vram, 9)], 4).unwrap();
    assert!(
        !g.is_backpressured(),
        "exactly 90% is below the strict threshold"
    );

    g.try_admit("b", &[(Resource::Vram, 1)], 4).unwrap();
    assert!(g.is_backpressured(), "100% must raise backpressure");

    g.complete("b", &[(Resource::Vram, 1)], 5);
    assert!(!g.is_backpressured());

    g.set_backpressure(true);
    assert!(g.is_backpressured());
    g.set_backpressure(false);
    assert!(!g.is_backpressured());
}

#[test]
fn concurrent_admits_are_deterministic_and_never_overbook() {
    const THREADS: usize = 16;
    const SLOTS: u64 = 4;

    let g = Arc::new(Governor::new(limits(&[(Resource::ComputeSlots, SLOTS)])));
    let admitted = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();
    for i in 0..THREADS {
        let g = Arc::clone(&g);
        let admitted = Arc::clone(&admitted);
        handles.push(thread::spawn(move || {
            let tenant = format!("tenant-{}", i);
            if g.try_admit(&tenant, &[(Resource::ComputeSlots, 1)], THREADS)
                .is_ok()
            {
                admitted.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(admitted.load(Ordering::SeqCst), SLOTS as usize);
    assert_eq!(g.stats().budget.used[&Resource::ComputeSlots], SLOTS);
    assert!(g.is_backpressured());
}

#[test]
fn stats_reflect_shared_state_and_completion() {
    let g = Governor::new(limits(&[(Resource::KvBlocks, 8)]));
    let clone = g.clone();
    g.try_admit("t1", &[(Resource::KvBlocks, 3)], 4).unwrap();
    clone
        .try_admit("t2", &[(Resource::KvBlocks, 2)], 4)
        .unwrap();

    let stats = g.stats();
    assert_eq!(stats.budget.used[&Resource::KvBlocks], 5);
    assert_eq!(stats.budget.free[&Resource::KvBlocks], 3);
    assert_eq!(stats.admitted, 2);
    assert!(!stats.backpressured);
    assert_eq!(stats.preemptions, 0);
    assert_eq!(stats.fair_share.tenants.len(), 2);

    clone.complete("t1", &[(Resource::KvBlocks, 3)], 42);
    let stats = g.stats();
    assert_eq!(stats.budget.used[&Resource::KvBlocks], 2);
    let t1 = stats
        .fair_share
        .tenants
        .iter()
        .find(|t| t.tenant == "t1")
        .unwrap();
    assert_eq!(t1.tokens, 42);
}
