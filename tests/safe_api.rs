#![forbid(unsafe_code)]

use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::thread;
use verihook::{got_find, strip_pac, Context, Handler, Hook, HookConfig, IH_LIVE};

struct ProbeState {
    entries: AtomicUsize,
    leaves: AtomicUsize,
    replaces: AtomicUsize,
    last_arg0: AtomicU64,
    last_retval: AtomicU64,
    override_trigger: AtomicU64,
}

impl ProbeState {
    const fn new(trigger: u64) -> Self {
        Self {
            entries: AtomicUsize::new(0),
            leaves: AtomicUsize::new(0),
            replaces: AtomicUsize::new(0),
            last_arg0: AtomicU64::new(0),
            last_retval: AtomicU64::new(0),
            override_trigger: AtomicU64::new(trigger),
        }
    }
}

struct FullHandler;
impl Handler<ProbeState> for FullHandler {
    fn on_entry(ctx: &mut Context, state: &'static ProbeState) {
        state.entries.fetch_add(1, Relaxed);
        state.last_arg0.store(ctx.args[0], Relaxed);
    }
    fn on_leave(ctx: &mut Context, state: &'static ProbeState) {
        state.leaves.fetch_add(1, Relaxed);
        state.last_retval.store(ctx.retval, Relaxed);
    }
    fn on_replace(ctx: &mut Context, state: &'static ProbeState) {
        state.replaces.fetch_add(1, Relaxed);
        if ctx.args[0] == state.override_trigger.load(Relaxed) {
            ctx.set_override(777);
        }
    }
}

static UNIT_HITS: AtomicUsize = AtomicUsize::new(0);
struct UnitHandler;
impl Handler for UnitHandler {
    fn on_entry(_ctx: &mut Context, _state: &'static ()) {
        UNIT_HITS.fetch_add(1, Relaxed);
    }
}

macro_rules! define_target {
    ($name:ident, $bias:expr) => {
        #[inline(never)]
        extern "C" fn $name(a: u64, b: u64) -> u64 {
            let mut acc = a.wrapping_mul(3).wrapping_add(b).wrapping_add($bias);
            for i in 0..4u64 {
                acc = black_box(acc.wrapping_add(i));
            }
            acc
        }
    };
}

define_target!(target_lifecycle, 1);
define_target!(target_unit, 2);
define_target!(target_shared, 3);
define_target!(target_c0, 10);
define_target!(target_c1, 20);
define_target!(target_c2, 30);
define_target!(target_c3, 40);

fn call(f: extern "C" fn(u64, u64) -> u64, a: u64, b: u64) -> u64 {
    black_box(f)(black_box(a), black_box(b))
}

#[test]
fn safe_hook_lifecycle_and_override() {
    static STATE: ProbeState = ProbeState::new(42);
    let baseline = call(target_lifecycle, 10, 5);
    assert_eq!(baseline, 10 * 3 + 5 + 1 + 6);

    let cfg = HookConfig {
        entry: true,
        leave: true,
        replace: true,
        flags: IH_LIVE,
    };
    let hook = Hook::<FullHandler, ProbeState>::attach(
        target_lifecycle as *const () as usize,
        &STATE,
        cfg,
    )
    .unwrap_or_else(|(_, e)| panic!("attach failed: {e}"));

    assert_eq!(call(target_lifecycle, 10, 5), baseline);
    assert_eq!(STATE.entries.load(Relaxed), 1);
    assert_eq!(STATE.leaves.load(Relaxed), 1);
    assert_eq!(STATE.replaces.load(Relaxed), 1);
    assert_eq!(STATE.last_arg0.load(Relaxed), 10);
    assert_eq!(STATE.last_retval.load(Relaxed), baseline);

    // Override skips original execution and leave callback.
    assert_eq!(call(target_lifecycle, 42, 5), 777);
    assert_eq!(STATE.entries.load(Relaxed), 2);
    assert_eq!(STATE.replaces.load(Relaxed), 2);
    assert_eq!(STATE.leaves.load(Relaxed), 1);

    // Dynamic leave toggle.
    hook.set_leave(false).unwrap();
    assert_eq!(call(target_lifecycle, 10, 5), baseline);
    assert_eq!(STATE.entries.load(Relaxed), 3);
    assert_eq!(STATE.leaves.load(Relaxed), 1);

    hook.set_leave(true).unwrap();
    assert_eq!(call(target_lifecycle, 10, 5), baseline);
    assert_eq!(STATE.leaves.load(Relaxed), 2);

    // Reclaiming an active hook must fail and return ownership of the Hook.
    let Err((hook, rc)) = hook.reclaim_quiescent() else {
        panic!("reclaim of active hook unexpectedly succeeded");
    };
    assert!(rc < 0);

    // Detach disables callbacks and override; enable turns them back on.
    hook.detach().unwrap();
    assert_eq!(call(target_lifecycle, 42, 5), 42 * 3 + 5 + 1 + 6);
    assert_eq!(STATE.entries.load(Relaxed), 4);

    hook.enable().unwrap();
    assert_eq!(call(target_lifecycle, 42, 5), 777);
    assert_eq!(STATE.entries.load(Relaxed), 5);

    hook.detach().unwrap();
    if let Err((_, rc)) = hook.reclaim_quiescent() {
        panic!("reclaim failed: {rc}");
    }
    assert_eq!(call(target_lifecycle, 42, 5), 42 * 3 + 5 + 1 + 6);
}

#[test]
fn safe_hook_default_unit_state() {
    let cfg = HookConfig {
        entry: true,
        flags: IH_LIVE,
        ..HookConfig::default()
    };
    let before = UNIT_HITS.load(Relaxed);
    let hook = Hook::<UnitHandler>::attach(target_unit as *const () as usize, &(), cfg)
        .unwrap_or_else(|(_, e)| panic!("unit attach failed: {e}"));
    let _ = call(target_unit, 3, 4);
    assert!(UNIT_HITS.load(Relaxed) > before);
    hook.detach().unwrap();
    if let Err((_, rc)) = hook.reclaim_quiescent() {
        panic!("unit reclaim failed: {rc}");
    }
}

#[test]
fn safe_context_override_and_strip_pac() {
    let mut ctx = Context {
        args: [0; 8],
        retval: 0,
        sp: 0,
        ip: 0,
        flags: 0,
        override_value: 0,
        overridden: 0,
        gpr: [0; 32],
    };
    ctx.set_override(0xdead_beef);
    assert_eq!(ctx.overridden, 1);
    assert_eq!(ctx.override_value, 0xdead_beef);

    assert_eq!(strip_pac(0), 0);
    let sample = 0x0000_1234_5678_9abc;
    assert_eq!(strip_pac(sample) & 0x0000_ffff_ffff_ffff, sample);
}

#[test]
fn safe_error_handling_and_got_find() {
    let cfg = HookConfig {
        entry: true,
        flags: IH_LIVE,
        ..HookConfig::default()
    };
    let Err((h, rc)) = Hook::<UnitHandler>::attach(0, &(), cfg) else {
        panic!("null target attach unexpectedly succeeded");
    };
    assert!(h.is_none());
    assert_eq!(rc, -22);

    assert!(got_find(c"/nonexistent-verihook-module.so", c"abs").is_err());
    assert!(got_find(c"", c"verihook_nonexistent_got_symbol").is_err());

    // If a GOT slot is resolvable in the test binary, verify attach_got rejects invalid flags
    // before mutating the slot.
    if let Ok(slot) = got_find(c"", c"__cxa_atexit").or_else(|_| got_find(c"", c"malloc")) {
        let bad = HookConfig {
            entry: true,
            flags: u64::MAX,
            ..HookConfig::default()
        };
        let Err((h, rc)) = Hook::<UnitHandler>::attach_got(slot, &(), bad) else {
            panic!("invalid-flag attach_got unexpectedly succeeded");
        };
        assert!(h.is_none());
        assert_eq!(rc, -22);
    }
}

#[test]
fn safe_concurrent_control_plane() {
    static SHARED_STATE: ProbeState = ProbeState::new(u64::MAX);
    let cfg = HookConfig {
        entry: true,
        leave: true,
        replace: false,
        flags: IH_LIVE,
    };

    // Exercise Send + Sync on Hook across threads toggling detach/enable/set_leave.
    let shared = Arc::new(
        Hook::<FullHandler, ProbeState>::attach(
            target_shared as *const () as usize,
            &SHARED_STATE,
            cfg,
        )
        .unwrap_or_else(|(_, e)| panic!("shared attach failed: {e}")),
    );
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let h = Arc::clone(&shared);
        handles.push(thread::spawn(move || {
            for iter in 0..10usize {
                let _ = h.set_leave((tid + iter) % 2 == 0);
                let _ = h.detach();
                let _ = h.enable();
                assert_eq!(
                    call(target_shared, iter as u64, tid as u64),
                    (iter as u64) * 3 + (tid as u64) + 3 + 6
                );
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let shared = Arc::try_unwrap(shared).ok().expect("unique owner");
    let _ = shared.detach();
    if let Err((_, rc)) = shared.reclaim_quiescent() {
        panic!("shared reclaim failed: {rc}");
    }

    // Exercise concurrent attach/detach/reclaim across distinct targets through the CONTROL lock.
    let targets: [extern "C" fn(u64, u64) -> u64; 4] = [target_c0, target_c1, target_c2, target_c3];
    let mut workers = Vec::new();
    for (i, f) in targets.into_iter().enumerate() {
        workers.push(thread::spawn(move || {
            for _ in 0..8 {
                let hook = Hook::<UnitHandler>::attach(f as *const () as usize, &(), cfg)
                    .unwrap_or_else(|(_, e)| panic!("concurrent attach {i} failed: {e}"));
                let _ = call(f, i as u64, 1);
                hook.set_leave(false).unwrap();
                hook.detach().unwrap();
                hook.enable().unwrap();
                hook.detach().unwrap();
                if let Err((_, rc)) = hook.reclaim_quiescent() {
                    panic!("concurrent reclaim {i} failed: {rc}");
                }
            }
        }));
    }
    for w in workers {
        w.join().unwrap();
    }
}
