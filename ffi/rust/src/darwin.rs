//! macOS (Darwin) Mach VM / libSystem backend.
//!
//! Uses only `libSystem.B.dylib` symbols, validates exact mapping placement,
//! retries `mach_vm_protect` with `VM_PROT_COPY` when required, and rolls back
//! via verified `abi::revert` whenever observed protections do not match.
use super::*;

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_vm_protect(task: u32, addr: usize, size: usize, maximum: i32, prot: i32) -> i32;
    fn mach_vm_region_recurse(
        task: u32,
        addr: *mut usize,
        size: *mut usize,
        depth: *mut u32,
        info: *mut u32,
        count: *mut u32,
    ) -> i32;
    fn mmap(addr: usize, size: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> usize;
    fn munmap(addr: usize, size: usize) -> i32;
    fn getpagesize() -> i32;
    fn sys_icache_invalidate(addr: usize, len: usize);
}

pub unsafe fn page_size() -> Result<usize> {
    Ok(unsafe { getpagesize() } as usize)
}

#[cfg(target_arch = "aarch64")]
pub unsafe fn pac() -> Result<bool> {
    Ok(true)
}

pub unsafe fn flush(start: usize, end: usize) {
    unsafe {
        sys_icache_invalidate(start, end - start);
    }
}

pub unsafe fn unmap(addr: usize, size: usize) {
    unsafe {
        munmap(addr, size);
    }
}

pub unsafe fn map(hint: usize, size: usize, exact: bool) -> Result<usize> {
    // MAP_PRIVATE | MAP_ANON; never replace a racing allocation.
    let addr = unsafe {
        mmap(
            hint,
            size,
            abi::RW as i32,
            abi::DARWIN_MAP_PRIVATE_ANON,
            -1,
            0,
        )
    };
    ensure!(addr != usize::MAX, abi::ENOMEM);
    if !abi::accepted_address(addr, hint, exact) {
        unsafe {
            unmap(addr, size);
        }
        return Err(abi::ENOMEM);
    }
    Ok(addr)
}

// The first natural_t of vm_region_submap_info_64 is the current protection mask.
unsafe fn region(mut addr: usize) -> Result<(usize, usize, usize)> {
    let (mut size, mut depth, mut info, mut count) = (0, u32::MAX, [0u32; 32], 32);
    let rc = unsafe {
        mach_vm_region_recurse(
            mach_task_self_,
            &mut addr,
            &mut size,
            &mut depth,
            info.as_mut_ptr(),
            &mut count,
        )
    };
    ensure!(rc == 0 && count > 0 && size != 0, abi::EOPNOTSUPP);
    Ok((
        addr,
        addr.checked_add(size).ok_or(abi::ERANGE)?,
        info[0] as usize,
    ))
}

pub unsafe fn perms(addr: usize, len: usize) -> Result<usize> {
    let (lo, hi, current_prot) = unsafe { region(addr)? };
    ensure!(
        lo <= addr && addr.checked_add(len).ok_or(abi::ERANGE)? <= hi,
        abi::EOPNOTSUPP
    );
    Ok(current_prot)
}

pub unsafe fn candidates(pc: usize, len: usize, page: usize) -> Result<([usize; 64], usize)> {
    ensure!(unsafe { perms(pc, len)? } == abi::RX, abi::EOPNOTSUPP);
    let (mut low, end) = layout::search(pc, ARM);
    let (mut out, mut count) = ([0; 64], 0);
    while low < end {
        let (high, next, _) = unsafe { region(low)? };
        count = layout::candidate(&mut out, count, pc, page, ARM, low, high);
        ensure!(next > low, abi::EOPNOTSUPP);
        low = next;
    }
    Ok((out, count))
}

fn self_page_conflict(addr: usize, size: usize) -> bool {
    let end = addr.saturating_add(size);
    let pcs = [
        protect as *const () as usize,
        mach_vm_protect as *const () as usize,
        mach_vm_region_recurse as *const () as usize,
        sys_icache_invalidate as *const () as usize,
        super::ih_attach as *const () as usize,
    ];
    pcs.iter().any(|&pc| pc >= addr && pc < end)
}

pub unsafe fn protect(addr: usize, size: usize, flags: usize) -> i32 {
    if (flags & (abi::RX & !abi::READ)) == 0 && self_page_conflict(addr, size) {
        return abi::EACCES;
    }
    let apply =
        |mask: usize| unsafe { mach_vm_protect(mach_task_self_, addr, size, 0, mask as i32) };
    let copy_fallback = abi::mach_protection(flags, true);
    if apply(flags) != 0 && (copy_fallback == flags || apply(copy_fallback) != 0) {
        return abi::EACCES;
    }
    abi::revert(flags, unsafe { perms(addr, size) }.unwrap_or(0)).map_or(0, |rollback_mask| {
        apply(rollback_mask);
        abi::EACCES
    })
}

pub unsafe fn single_threaded() -> bool {
    false
}

pub unsafe fn mask_signals(_: &mut u64) -> Result<()> {
    Err(abi::EOPNOTSUPP)
}

pub unsafe fn restore_signals(_: u64) {}
