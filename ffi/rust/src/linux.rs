//! Linux raw-syscall OS backend.
//!
//! Every kernel call bypasses libc wrappers so host `errno`, heap allocators,
//! and potentially hooked libc functions (`mmap`, `mprotect`, `openat`, `read`)
//! are never disturbed.
use super::{errno, layout, Result, ARM};
use crate::engine::{abi, maps};
use core::{arch::asm, ffi::CStr};

const NR: [usize; 6] = if ARM { abi::ARM_NR } else { abi::INTEL_NR };
const SIGPROCMASK: usize = abi::sigprocmask(ARM);

/// Issue a raw Linux syscall with 6 register arguments, never touching `errno`.
pub unsafe fn syscall(nr: usize, args: [usize; 6]) -> isize {
    let ret: isize;
    // SAFETY: Caller supplies a valid Linux syscall number and argument registers.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        asm!(
            "syscall",
            inlateout("rax") nr => ret,
            in("rdi") args[0],
            in("rsi") args[1],
            in("rdx") args[2],
            in("r10") args[3],
            in("r8") args[4],
            in("r9") args[5],
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack)
        );
    }
    // SAFETY: Caller supplies a valid Linux syscall number and argument registers.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!(
            "svc 0",
            in("x8") nr,
            inlateout("x0") args[0] => ret,
            in("x1") args[1],
            in("x2") args[2],
            in("x3") args[3],
            in("x4") args[4],
            in("x5") args[5],
            options(nostack)
        );
    }
    ret
}

/// Allocate a private anonymous RW mapping; roll back immediately if the kernel
/// ignores `MAP_FIXED_NOREPLACE` and returns an unexpected address.
pub unsafe fn map(hint: usize, size: usize, fixed: bool) -> Result<usize> {
    let flags = abi::map_flags(fixed);
    let ret = unsafe {
        syscall(
            NR[abi::SYS_MMAP],
            [hint, size, abi::RW, flags, usize::MAX, 0],
        )
    };
    ensure!(ret >= 0, ret as i32);
    // Older kernels may ignore MAP_FIXED_NOREPLACE and honor only the hint.
    if !abi::accepted_address(ret as usize, hint, fixed) {
        unsafe {
            unmap(ret as usize, size);
        }
        return Err(abi::ENOMEM);
    }
    Ok(ret as usize)
}

pub unsafe fn unmap(addr: usize, size: usize) {
    unsafe {
        syscall(NR[abi::SYS_MUNMAP], [addr, size, 0, 0, 0, 0]);
    }
}

pub unsafe fn protect(addr: usize, size: usize, flags: usize) -> i32 {
    unsafe { syscall(NR[abi::SYS_MPROTECT], [addr, size, flags, 0, 0, 0]) as i32 }
}

/// Read a `/proc/self/*` pseudo-file with `O_CLOEXEC`, refusing stdio descriptors
/// (`fd < 3`) and closing the descriptor unconditionally on every exit path.
unsafe fn read_proc(path: &CStr, buf: *mut u8, len: usize, read_all: bool) -> Result<usize> {
    let name = path.as_ptr() as usize;
    let fd = unsafe { syscall(NR[abi::SYS_OPENAT], abi::open_args(name)) };
    ensure!(fd >= 0, fd as i32);
    if fd < abi::STDIO_FD_END {
        unsafe {
            syscall(NR[abi::SYS_CLOSE], [fd as usize, 0, 0, 0, 0, 0]);
        }
        return Err(abi::EBADF);
    }
    let fd = fd as usize;
    let mut offset = 0;
    let result = loop {
        let count = unsafe {
            syscall(
                NR[abi::SYS_READ],
                [fd, buf.add(offset) as usize, len - offset, 0, 0, 0],
            )
        };
        match abi::read_step(offset, len, count, read_all) {
            abi::Read::Done(end) => break Ok(end),
            abi::Read::Failed(err) => break Err(err),
            abi::Read::More => offset += count as usize,
        }
    };
    unsafe {
        syscall(NR[abi::SYS_CLOSE], [fd, 0, 0, 0, 0, 0]);
    }
    result
}

/// Read `/proc/self/maps` into a transient anonymous mapping (zero host heap use).
unsafe fn with_maps<T>(parse: impl FnOnce(&[u8]) -> Result<T>) -> Result<T> {
    const MAPS_BUF_BYTES: usize = 1024 * 1024;
    let buf_addr = unsafe { map(0, MAPS_BUF_BYTES, false)? };
    let result = unsafe {
        read_proc(
            c"/proc/self/maps",
            buf_addr as *mut u8,
            MAPS_BUF_BYTES,
            true,
        )
    }
    .and_then(|bytes_read| {
        // SAFETY: `buf_addr` holds an anonymous RW mapping of `MAPS_BUF_BYTES` and `bytes_read <= MAPS_BUF_BYTES`.
        let slice = unsafe { core::slice::from_raw_parts(buf_addr as *const u8, bytes_read) };
        parse(slice)
    });
    unsafe {
        unmap(buf_addr, MAPS_BUF_BYTES);
    }
    result
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    unsafe { with_maps(|lines| maps::lookup(lines, addr, len).map_err(|_| abi::EOPNOTSUPP)) }
}

pub unsafe fn candidates(target: usize, len: usize, page: usize) -> Result<([usize; 64], usize)> {
    unsafe {
        with_maps(|lines| {
            ensure!(
                maps::lookup(lines, target, len) == Ok(abi::RX),
                abi::EOPNOTSUPP
            );
            Ok(maps::candidates(lines, target, page, ARM))
        })
    }
}

/// Serialize instruction fetch after modifying executable text on x86-64.
#[cfg(target_arch = "x86_64")]
pub unsafe fn flush(_start: usize, _end: usize) {
    // Serialize the writer. Other CPUs still need a synchronized restart.
    unsafe {
        asm!(
            "mfence",
            "mov rsi, rbx",
            "cpuid",
            "mov rbx, rsi",
            inout("eax") 0 => _,
            out("ecx") _,
            out("edx") _,
            out("rsi") _,
            options(nostack)
        );
    }
}

/// Clean data cache to Point of Unification and invalidate instruction cache
/// across the inner-shareable domain on AArch64 (`dc cvau -> dsb ish -> ic ivau -> dsb ish -> isb`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn flush(start: usize, end: usize) {
    let ctr: usize;
    unsafe {
        asm!("mrs {}, ctr_el0", out(reg) ctr, options(nostack));
    }
    let (dline, iline) = abi::cache_lines(ctr);
    for addr in (start & !(dline - 1)..end).step_by(dline) {
        unsafe {
            asm!("dc cvau, {}", in(reg) addr, options(nostack));
        }
    }
    unsafe {
        asm!("dsb ish", options(nostack));
    }
    for addr in (start & !(iline - 1)..end).step_by(iline) {
        unsafe {
            asm!("ic ivau, {}", in(reg) addr, options(nostack));
        }
    }
    unsafe {
        asm!("dsb ish", "isb", options(nostack));
    }
}

unsafe fn aux_value(key: usize) -> Result<usize> {
    const AUXV_WORDS: usize = 128;
    const AUXV_BYTES: usize = AUXV_WORDS * core::mem::size_of::<usize>();
    let mut data = [0usize; AUXV_WORDS];
    let bytes_read = unsafe {
        read_proc(
            c"/proc/self/auxv",
            data.as_mut_ptr().cast(),
            AUXV_BYTES,
            false,
        )?
    };
    layout::aux(
        data.get(..bytes_read / core::mem::size_of::<usize>())
            .ok_or(abi::ENOSPC)?,
        key,
    )
    .map_err(errno)
}

pub unsafe fn page_size() -> Result<usize> {
    unsafe { aux_value(abi::AT_PAGESZ) }
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(unsafe { aux_value(abi::AT_HWCAP)? } & abi::HWCAP_PACA != 0)
}

pub unsafe fn single_threaded() -> bool {
    let mut buf = [0u8; 8192];
    unsafe { read_proc(c"/proc/self/status", buf.as_mut_ptr(), buf.len(), true) }
        .is_ok_and(|bytes_read| buf.get(..bytes_read).is_some_and(maps::single_threaded))
}

pub unsafe fn mask_signals(old_mask: &mut u64) -> Result<()> {
    let all = &abi::ALL_SIGNALS as *const u64 as usize;
    let args = abi::signal_args(abi::SIG_BLOCK, all, old_mask as *mut u64 as usize);
    super::checked(unsafe { syscall(SIGPROCMASK, args) } as i32)
}

pub unsafe fn restore_signals(old_mask: u64) {
    let args = abi::signal_args(abi::SIG_SETMASK, &old_mask as *const u64 as usize, 0);
    unsafe {
        syscall(SIGPROCMASK, args);
    }
}
