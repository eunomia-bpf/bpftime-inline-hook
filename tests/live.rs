#![cfg(target_os = "linux")]

use core::{
    arch::global_asm,
    ffi::c_void,
    ptr,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::*},
};
use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};
use verihook::*;

#[cfg(target_arch = "x86_64")]
global_asm!(
    r#"
    .text
    .p2align 4
    .global vh_sled
vh_sled:
    .rept 5
    nop
    .endr
    lea rax, [rdi + 1]
    ret
    .p2align 4
    .global vh_frame
vh_frame:
    endbr64
    push rbp
    mov rbp, rsp
    lea rax, [rdi + 1]
    pop rbp
    ret
    .p2align 4
    .global vh_short
vh_short:
    endbr64
    push r12
    mov r12, rdi
    lea rax, [r12 + 1]
    pop r12
    ret
    "#
);

#[cfg(target_arch = "aarch64")]
global_asm!(
    r#"
    .text
    .global vh_sled
vh_sled:
    stp x29, x30, [sp, #-16]!
    add x0, x0, #1
    ldp x29, x30, [sp], #16
    ret
    .global vh_frame
vh_frame:
    hint #34
    hint #25
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    add x0, x0, #1
    ldp x29, x30, [sp], #16
    hint #29
    ret
    .global vh_short
vh_short:
    sub sp, sp, #32
    add x0, x0, #1
    add sp, sp, #32
    ret
    "#
);

unsafe extern "C" {
    fn vh_sled(x: u64) -> u64;
    fn vh_frame(x: u64) -> u64;
    fn vh_short(x: u64) -> u64;
}

static ENTRIES: AtomicUsize = AtomicUsize::new(0);
static LEAVES: AtomicUsize = AtomicUsize::new(0);
static CONTROL_RETURNS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn entry(_: *mut Context, _: *mut c_void) {
    ENTRIES.fetch_add(1, Relaxed);
}
unsafe extern "C" fn leave(ctx: *mut Context, _: *mut c_void) {
    if (*ctx).retval == 101 {
        CONTROL_RETURNS.fetch_add(1, Relaxed);
    }
    LEAVES.fetch_add(1, Relaxed);
}
unsafe extern "C" fn replace(ctx: *mut Context, _: *mut c_void) {
    if (*ctx).args[0] == 200 {
        (*ctx).override_value = 999;
        (*ctx).overridden = 1;
    }
}

fn wait_until(done: impl Fn() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < Duration::from_secs(5));
        thread::yield_now();
    }
}

struct StopOnDrop<'a>(&'a AtomicBool);
impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Release);
    }
}

fn diagnose_attach_failure(name: &str, addr: usize, rc: i32) {
    let words = unsafe { (addr as *const [u32; 3]).read() };
    eprintln!("attach failed: {name} @ {addr:#x} rc={rc} words={words:#x?}");
    if let Ok(auxv) = std::fs::read("/proc/self/auxv") {
        eprintln!("  auxv_len={}", auxv.len());
        for pair in auxv.as_chunks::<16>().0 {
            let k = usize::from_ne_bytes(pair[..8].try_into().unwrap());
            let v = usize::from_ne_bytes(pair[8..].try_into().unwrap());
            if matches!(k, 6 | 16 | 26) {
                eprintln!("  auxv[{k}] = {v:#x}");
            }
        }
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if line.starts_with("Threads:")
                || line.starts_with("SigBlk:")
                || line.starts_with("SigIgn:")
                || line.starts_with("SigCgt:")
            {
                eprintln!("  status: {line}");
            }
        }
    }
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            if let Some((a, b)) = line.split_once(' ').and_then(|(r, _)| r.split_once('-')) {
                if let (Ok(lo), Ok(hi)) =
                    (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16))
                {
                    if lo <= addr && addr < hi {
                        eprintln!("  maps: {line}");
                    }
                }
            }
        }
    }
    if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
        let mut hit = false;
        for line in smaps.lines() {
            if let Some((a, b)) = line.split_once(' ').and_then(|(r, _)| r.split_once('-')) {
                if let (Ok(lo), Ok(hi)) =
                    (usize::from_str_radix(a, 16), usize::from_str_radix(b, 16))
                {
                    hit = lo <= addr && addr < hi;
                    if hit {
                        eprintln!("  smaps_hdr: {line}");
                    }
                    continue;
                }
            }
            if hit && line.starts_with("VmFlags:") {
                eprintln!("  smaps_vmflags: {line}");
            }
        }
    }
}

#[test]
fn live_probes_under_load() {
    for (name, call) in [
        ("vh_sled", vh_sled as unsafe extern "C" fn(u64) -> u64),
        ("vh_frame", vh_frame),
        ("vh_short", vh_short),
    ] {
        let opts = Options {
            flags: IH_LIVE,
            entry: Some(entry),
            leave: Some(leave),
            replace: Some(replace),
            user: ptr::null_mut(),
        };
        let mut site = ptr::null_mut();
        let stop = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(AtomicUsize::new(0));
        let before = unsafe { (call as *const [u8; 12]).read() };
        // Join every worker before reclaim so no call can enter the site or
        // return through its trampoline while the original bytes are restored.
        let mut workers = Vec::with_capacity(4);
        for i in 0..4u64 {
            let ready = Arc::clone(&ready);
            let stop = Arc::clone(&stop);
            workers.push(thread::spawn(move || {
                assert_eq!(unsafe { call(i) }, i + 1);
                ready.fetch_add(1, Release);
                while !stop.load(Acquire) {
                    assert_eq!(unsafe { call(i) }, i + 1);
                }
            }));
        }
        {
            let _stop = StopOnDrop(&stop);
            wait_until(|| ready.load(Acquire) == 4);
            let entries = ENTRIES.load(Relaxed);
            let leaves = LEAVES.load(Relaxed);
            let rc = unsafe { ih_attach(call as *mut c_void, &opts, &raw mut site) };
            if rc != 0 {
                diagnose_attach_failure(name, call as usize, rc);
            }
            assert_eq!(rc, 0, "ih_attach failed for {name}");
            wait_until(|| ENTRIES.load(Relaxed) > entries && LEAVES.load(Relaxed) > leaves);
            unsafe {
                let returns = CONTROL_RETURNS.load(Relaxed);
                assert_eq!(call(200), 999);
                assert_eq!(ih_set_leave(site, None), 0);
                assert_eq!(call(100), 101);
                assert_eq!(CONTROL_RETURNS.load(Relaxed), returns);
                assert_eq!(ih_detach(site), 0);
                assert_eq!(call(200), 201);
                assert_eq!(ih_set_leave(site, Some(leave)), 0);
                assert_eq!(ih_enable(site), 0);
                assert_eq!(call(200), 999);
                assert_eq!(call(100), 101);
                assert_eq!(CONTROL_RETURNS.load(Relaxed), returns + 1);
                assert_eq!(ih_detach(site), 0);
            }
        }
        for w in workers {
            w.join().unwrap();
        }
        unsafe {
            assert_eq!(ih_reclaim_quiescent(site), 0);
            assert_eq!((call as *const [u8; 12]).read(), before);
            assert_eq!(call(200), 201);
        }
    }
}
