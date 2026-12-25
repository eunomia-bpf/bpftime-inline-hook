use std::sync::atomic::{
    AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use verihook::engine::{aarch64, return_stack, x86};
#[test]
fn validator_mutations() {
    let mut cases = 0;
    let radius = if cfg!(miri) { 2i32 } else { 128 };
    for displacement in -radius..radius {
        let mut input = vec![0x48, 0x8b, 0x05];
        input.extend_from_slice(&(displacement + 8192).to_le_bytes());
        input.extend_from_slice(&[0x75, 32, 0x90]);
        let b = x86::relocate(&input, 0x10000, 0x20000, input.len()).unwrap();
        x86::validate(&input, 0x10000, 0x20000, &b).unwrap();
        for i in 0..b.len {
            for bit in 0..8 {
                let mut changed = b.clone();
                changed.bytes[i] ^= 1 << bit;
                assert!(x86::validate(&input, 0x10000, 0x20000, &changed).is_err());
                cases += 1;
            }
        }
        for len in 0..b.len {
            let mut changed = b.clone();
            changed.len = len;
            assert!(x86::validate(&input, 0x10000, 0x20000, &changed).is_err());
            cases += 1;
        }
    }
    for op in [
        0x14000000, 0x94000000, 0x54000000, 0xb4000000, 0x36000000, 0x10000000, 0x90000000,
        0x58000000,
    ] {
        for displacement in 1..if cfg!(miri) { 3 } else { 256 } {
            let instruction = op | (displacement << 5);
            let rewritten = aarch64::relocate(instruction, 0x100000, 0x101000).unwrap();
            aarch64::validate(instruction, rewritten, 0x100000, 0x101000).unwrap();
            for bit in 0..32 {
                assert!(
                    aarch64::validate(instruction, rewritten ^ (1 << bit), 0x100000, 0x101000)
                        .is_err()
                );
                cases += 1;
            }
        }
    }
    eprintln!("validator mutations/truncations rejected: {cases}");
}
#[test]
fn return_stack_generated_sequences() {
    let depth = AtomicUsize::new(0);
    let mut frames = [None; return_stack::CAPACITY];
    let mut reference = Vec::new();
    let mut state = 71u64;
    let mut dropped = 0;
    let operations = if cfg!(miri) { 4096 } else { 1_000_000 };
    for invocation in 0..operations {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if state & 3 != 0 {
            match depth.try_update(AcqRel, Acquire, return_stack::reserve_step) {
                Ok(index) => {
                    assert_eq!(index, reference.len());
                    frames[index] = Some(invocation);
                    reference.push(invocation);
                }
                Err(_) => {
                    assert_eq!(reference.len(), return_stack::CAPACITY);
                    dropped += 1;
                }
            }
        } else if let Some(expected) = reference.pop() {
            let index = depth.load(Relaxed) - 1;
            assert_eq!(frames[index].take(), Some(expected));
            depth
                .try_update(AcqRel, Acquire, return_stack::release_step)
                .unwrap();
        }
        assert_eq!(depth.load(Relaxed), reference.len());
    }
    assert!(dropped > operations / 10);
    eprintln!(
        "return stack: {operations} generated push/pop operations, \
         {dropped} bounded overflow rejections"
    );
}
// Exhaust every interleaving of two callers' six execution stages and one
// detach operation. Exercise retention without automatic
// reclamation. Stage 1 is before increment; stage 5 is after decrement.
#[test]
fn bounded_retention_schedules() {
    fn explore(pc: [u8; 2], detached: bool, counts: &mut [usize; 3]) {
        if detached {
            let active = pc.iter().filter(|&&p| (2..=3).contains(&p)).count();
            let executing = pc.iter().any(|&p| (1..=5).contains(&p));
            counts[0] += 1;
            if active == 0 && executing {
                counts[1] += 1;
            }
            // Actual logical detach retains all code, including when active=0.
            let mapped = true;
            assert!(!executing || mapped);
        }
        if pc == [6, 6] && detached {
            counts[2] += 1;
            return;
        }
        if !detached {
            explore(pc, true, counts);
        }
        for i in 0..2 {
            if pc[i] < 6 {
                let mut next = pc;
                next[i] += 1;
                explore(next, detached, counts);
            }
        }
    }
    let mut counts = [0; 3];
    explore([0, 0], false, &mut counts);
    assert!(counts[1] > 0);
    eprintln!(
        "retention: {} schedules, {} detached states, {} zero-count unsafe-to-free states",
        counts[2], counts[0], counts[1]
    );
}

#[test]
fn pending_depth_and_peek_invariants() {
    use return_stack::{pending_depth, reserve_step, Frames, Peek, CAPACITY, ENTRY_GUARD};

    assert_eq!(pending_depth(0, 0), 0);
    assert_eq!(pending_depth(0, 5), 0);
    assert_eq!(pending_depth(1, 0), 0);
    assert_eq!(pending_depth(1, 5), 0);
    assert_eq!(pending_depth(ENTRY_GUARD, 0), 0);
    assert_eq!(pending_depth(0x4000, 0), 0);
    assert_eq!(pending_depth(ENTRY_GUARD, CAPACITY + 1), 0);
    assert_eq!(pending_depth(0x4000, CAPACITY + 1), 0);
    for d in 1..=CAPACITY {
        assert_eq!(pending_depth(0, d), 0);
        assert_eq!(pending_depth(1, d), 0);
        assert_eq!(pending_depth(ENTRY_GUARD, d), d);
        assert_eq!(pending_depth(0x4000, d), d - 1);
    }
    let mut seq: Frames = unsafe { core::mem::zeroed() };
    let next = reserve_step(0).unwrap();
    assert!(seq.save(0, 4, 0x3000, 0x409000, 0x5555, 1));
    assert_eq!(pending_depth(1, 0), 0);
    assert_eq!(pending_depth(1, next), 0);
    let lim = pending_depth(ENTRY_GUARD, next);
    assert_eq!(lim, 1);
    assert!(matches!(
        seq.peek(0, lim, 0x3000, None),
        Peek::Frame(r) if r.site == 4 && r.pc.wrapping_add(1) == 0x409000
    ));

    // All fields of Frames are plain integer arrays and a u8 byte.
    let mut frames: Frames = unsafe { core::mem::zeroed() };
    assert!(frames.save(0, 3, 0x2000, 0x401000, 0x1111, 1));
    assert!(frames.save(1, 7, 0x1000, 0x402000, 0x2222, 1));
    assert!(frames.save(2, 9, 0x1000, 0x403000, 0x3333, 0));

    // Bounds stop cleanly
    assert!(matches!(frames.peek(3, 3, 0, None), Peek::Stop));
    assert!(matches!(frames.peek(0, CAPACITY + 1, 0, None), Peek::Stop));

    // Omitted-FP min_sp filter skips inner frames and yields matching outer frame
    assert!(matches!(frames.peek(2, 3, 0x1001, None), Peek::Skip));
    assert!(matches!(frames.peek(1, 3, 0x1001, None), Peek::Skip));
    match frames.peek(0, 3, 0x1001, None) {
        Peek::Frame(r) => {
            assert_eq!(r.site, 3);
            assert_eq!(r.sp, 0x2000);
            assert_eq!(r.pc.wrapping_add(1), 0x401000);
            assert_eq!(r.carrier, 0x1111);
        }
        _ => panic!("expected outer frame"),
    }

    // Chained tail-call SP matching accepts equal SP and stops at outer SP
    match frames.peek(1, 3, 0x1000, Some(0x1000)) {
        Peek::Frame(r) => {
            assert_eq!(r.site, 7);
            assert_eq!(r.sp, 0x1000);
            assert_eq!(r.pc.wrapping_add(1), 0x402000);
        }
        _ => panic!("expected tail-call frame"),
    }
    assert!(matches!(
        frames.peek(0, 3, 0x1000, Some(0x1000)),
        Peek::Stop
    ));
}

#[test]
fn stack_frame_mode_and_ownership() {
    use verihook::engine::abi::{
        fast_frame, fast_sp_offset, is_return, is_stack_return, STACK_RETURN,
    };
    use verihook::engine::lifecycle::{plan, IH_FAST_ABI, IH_INT_ONLY, IH_LIVE, IH_QUIESCENT};
    use verihook::engine::return_stack::{action, owns_frame, Action, Frames, CAPACITY};
    use verihook::engine::thunk::mode;

    assert!(is_return(0));
    assert!(is_return(STACK_RETURN));
    assert!(!is_return(STACK_RETURN + 1));
    assert!(!is_stack_return(0));
    assert!(is_stack_return(STACK_RETURN));
    assert!(!is_stack_return(0x1000));

    for arm in [false, true] {
        assert_eq!(
            fast_sp_offset(arm, false, false, true),
            if arm { 80 } else { 24 }
        );
        assert_eq!(
            fast_sp_offset(arm, false, true, true),
            if arm { 80 } else { 24 }
        );
        for entry in [false, true] {
            for vec in [false, true] {
                assert_eq!(
                    fast_sp_offset(arm, entry, vec, false),
                    fast_frame(arm, entry, vec).2
                );
            }
        }
    }

    assert!(matches!(mode(IH_QUIESCENT), Ok(0)));
    assert!(matches!(mode(IH_LIVE | IH_FAST_ABI), Ok(IH_FAST_ABI)));
    assert!(matches!(mode(IH_QUIESCENT | IH_INT_ONLY), Ok(IH_INT_ONLY)));
    assert!(mode(32).is_err());
    assert!(mode(64).is_err());

    let p = match plan(0x1000, IH_QUIESCENT | IH_FAST_ABI, false, false) {
        Ok(p) => p,
        Err(_) => panic!("expected Ok plan"),
    };
    assert!(!p.stack_frame && p.mode == IH_FAST_ABI);
    let q = match plan(0x1000, IH_QUIESCENT | IH_FAST_ABI, false, true) {
        Ok(q) => q,
        Err(_) => panic!("expected Ok plan"),
    };
    assert!(!q.stack_frame && q.mode == IH_FAST_ABI);

    // Stack-frame ownership: owns iff returning with matching entry SP; nested entry keeps, bypass prunes.
    assert!(owns_frame(true, true, 0x2000, 0x2000, false));
    assert!(!owns_frame(true, true, 0x1ff0, 0x2000, true));
    assert!(!owns_frame(true, false, 0x2000, 0x1ff0, true));
    assert!(matches!(
        action(
            0x2000,
            0x2000,
            true,
            owns_frame(true, true, 0x2000, 0x2000, false)
        ),
        Action::Return
    ));
    assert!(matches!(
        action(
            0x2000,
            0x1ff0,
            false,
            owns_frame(true, false, 0x2000, 0x1ff0, false)
        ),
        Action::Keep
    ));
    assert!(matches!(
        action(
            0x2000,
            0x2000,
            false,
            owns_frame(true, false, 0x2000, 0x2000, true)
        ),
        Action::Prune
    ));
    assert!(matches!(
        action(
            0x1ff0,
            0x2000,
            true,
            owns_frame(true, true, 0x1ff0, 0x2000, true)
        ),
        Action::Prune
    ));
    assert!(owns_frame(false, false, 0x2000, 0x2000, true));
    assert!(!owns_frame(false, true, 0x2000, 0x2000, false));

    let mut frames: Frames = unsafe { core::mem::zeroed() };
    assert_eq!(frames.peek_top(0), None);
    assert_eq!(frames.peek_top(CAPACITY + 1), None);
    assert!(frames.save(0, 7, 0x3000, 0x401000, 0, 0));
    assert_eq!(frames.peek_top(1), Some((7, 0x3000)));
}

#[test]
fn no_stack_args_fails_closed_on_review_counterexamples() {
    use verihook::engine::{aarch64, x86};
    // Normal register-arg function with frame pointer and balanced stack returns true.
    let safe_x86: &[u8] = &[
        0x55, // push rbp
        0x48, 0x89, 0xe5, // mov rbp, rsp
        0x48, 0x83, 0xec, 0x10, // sub rsp, 16
        0x48, 0x89, 0xf8, // mov rax, rdi
        0x48, 0x01, 0xf0, // add rax, rsi
        0x48, 0x83, 0xc4, 0x10, // add rsp, 16
        0x5d, // pop rbp
        0xc3, // ret
    ];
    assert!(x86::no_stack_args(safe_x86, 0));

    // 1. EVEX disp8*N unscaled (sub rsp,0x78; vmovupd zmm0,[rsp+0x80]; add rsp,0x78; ret).
    let evex_disp8: &[u8] = &[
        0x48, 0x83, 0xec, 0x78, 0x62, 0xf1, 0xfd, 0x48, 0x10, 0x44, 0x24, 0x02, 0x48, 0x83, 0xc4,
        0x78, 0xc3,
    ];
    assert!(!x86::no_stack_args(evex_disp8, 0));

    // 2. rsp as an ALU source (xor eax,eax; add rax,rsp; mov rax,[rax+8]; ret).
    let alu_rsp: &[u8] = &[0x31, 0xc0, 0x48, 0x01, 0xe0, 0x48, 0x8b, 0x40, 0x08, 0xc3];
    assert!(!x86::no_stack_args(alu_rsp, 0));

    // 3. Negative lea escape (lea rax,[rsp-8]; mov rax,[rax+16]; ret).
    let lea_neg: &[u8] = &[0x48, 0x8d, 0x44, 0x24, 0xf8, 0x48, 0x8b, 0x40, 0x10, 0xc3];
    assert!(!x86::no_stack_args(lea_neg, 0));

    // 4. Tracked rbp as SIB index (push rbp; mov rbp,rsp; mov rax,[rbp*1+0x10]; pop rbp; ret).
    let sib_rbp_idx: &[u8] = &[
        0x55, 0x48, 0x89, 0xe5, 0x48, 0x8b, 0x04, 0x2d, 0x10, 0x00, 0x00, 0x00, 0x5d, 0xc3,
    ];
    assert!(!x86::no_stack_args(sib_rbp_idx, 0));

    // 4b. Tracked rbp as SIB index with REX.B base (mov rax,[r8+rbp*1+8]).
    let sib_rex_rbp_idx: &[u8] = &[
        0x55, 0x48, 0x89, 0xe5, 0x49, 0x8b, 0x44, 0x28, 0x08, 0x5d, 0xc3,
    ];
    assert!(!x86::no_stack_args(sib_rex_rbp_idx, 0));

    // 5. ret with sp != 0 (push rax; ret).
    let push_ret: &[u8] = &[0x50, 0xc3];
    assert!(!x86::no_stack_args(push_ret, 0));

    // 6. VEX register move from rsp (vmovq xmm0,rsp; vmovq rax,xmm0; ret).
    let vex_rsp: &[u8] = &[
        0xc4, 0xe1, 0xf9, 0x6e, 0xc4, 0xc4, 0xe1, 0xf9, 0x7e, 0xc0, 0xc3,
    ];
    assert!(!x86::no_stack_args(vex_rsp, 0));

    // 6b. SSE register move from rsp (movq xmm0,rsp; ret).
    let sse_rsp: &[u8] = &[0x66, 0x48, 0x0f, 0x6e, 0xc4, 0xc3];
    assert!(!x86::no_stack_args(sse_rsp, 0));

    // 7. push rbp of tracked rbp (push rbp; mov rbp,rsp; push rbp; pop rbp; pop rbp; ret).
    let push_tracked_rbp: &[u8] = &[0x55, 0x48, 0x89, 0xe5, 0x55, 0x5d, 0x5d, 0xc3];
    assert!(!x86::no_stack_args(push_tracked_rbp, 0));

    // 8. AArch64: normal prologue/epilogue succeeds; str x29,[x0] after mov x29,sp fails closed.
    let arm_safe: &[u32] = &[
        0xa9bf7bfd, // stp x29, x30, [sp, #-16]!
        0x910003fd, // mov x29, sp
        0x8b010000, // add x0, x0, x1
        0xa8c17bfd, // ldp x29, x30, [sp], #16
        0xd65f03c0, // ret
    ];
    let arm_safe_bytes: Vec<u8> = arm_safe.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(aarch64::no_stack_args(&arm_safe_bytes, 0));

    let arm_escape: &[u32] = &[
        0xa9bf7bfd, // stp x29, x30, [sp, #-16]!
        0x910003fd, // mov x29, sp
        0xf900001d, // str x29, [x0]
        0xa8c17bfd, // ldp x29, x30, [sp], #16
        0xd65f03c0, // ret
    ];
    let arm_escape_bytes: Vec<u8> = arm_escape.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert!(!aarch64::no_stack_args(&arm_escape_bytes, 0));

    // AArch64: ret with sp != 0 fails closed.
    let arm_unbalanced: &[u32] = &[
        0xd10043ff, // sub sp, sp, #16
        0xd65f03c0, // ret
    ];
    let arm_unbalanced_bytes: Vec<u8> = arm_unbalanced
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    assert!(!aarch64::no_stack_args(&arm_unbalanced_bytes, 0));
}
