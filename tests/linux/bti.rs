fn check_smaps(maps: &[u8], at: usize) -> super::Result<bool> {
    let (mut target, mut found) = (false, None);
    for line in maps.split(|&c| c == b'\n') {
        found = super::guarded(line, at, &mut target, false)?;
        if found.is_some() {
            break;
        }
    }
    found.ok_or(super::abi::EOPNOTSUPP)
}

#[test]
fn bti_is_local_to_the_target_vma() {
    let maps = b"1000-2000 r-xp 0 00:00 0\nVmFlags: rd ex bt me\n\
                 2000-3000 r-xp 0 00:00 0 bt\nVmFlags: rd ex bti me\n";
    assert_eq!(check_smaps(maps, 0x1ffc), Ok(true));
    assert_eq!(check_smaps(maps, 0x2000), Ok(false));
    assert!(check_smaps(maps, 0x3000).is_err());
    let missing = b"1000-2000 r-xp\n2000-3000 r-xp\nVmFlags: rd ex bt\n";
    assert!(check_smaps(missing, 0x1000).is_err());
    let mut target = true;
    assert_eq!(
        super::guarded(b"VmFlags: rd ex bt", 0x1000, &mut target, true),
        Err(super::abi::ENOSPC)
    );
}

#[test]
fn each_line_handles_eintr_splits_and_long_paths() {
    extern crate std;
    let mut stream = std::vec![0u8; 0];
    let long = std::vec![b'a'; 700];
    stream.extend_from_slice(b"1000-2000 r-xp 0 00:00 0 /");
    stream.extend_from_slice(&long);
    stream.extend_from_slice(b"\nlast-line");
    let (mut pos, mut step) = (0usize, 0usize);
    let mut seen = std::vec::Vec::new();
    super::each_line_read(
        |buf| {
            step += 1;
            if step == 2 {
                return super::abi::EINTR;
            }
            let n = (stream.len() - pos).min(173);
            buf[..n].copy_from_slice(&stream[pos..pos + n]);
            pos += n;
            n as isize
        },
        |line, truncated| {
            seen.push((line.to_vec(), truncated));
            Ok(false)
        },
    )
    .unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen[0].1 && seen[0].0.len() == 512);
    assert_eq!(
        super::maps::parse_line(&seen[0].0),
        Some((0x1000, 0x2000, 5))
    );
    assert_eq!(seen[1], (b"last-line".to_vec(), false));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn retain_bti_on_attach_and_reclaim() {
    extern crate std;
    use crate::{abi, os, Options, IH_LIVE, IH_QUIESCENT};
    use core::ptr;
    unsafe {
        if os::aux_value(abi::AT_HWCAP2).unwrap() & abi::HWCAP2_BTI == 0 {
            std::eprintln!("BTI unavailable");
            return;
        }
        let page = os::page_size().unwrap();
        let at = os::map(0, page, false).unwrap();
        // BTI c, NOP, RET
        (at as *mut [u32; 3]).write([0xd503245f, 0xd503201f, 0xd65f03c0]);
        let rx = crate::protection(at, page, abi::RX, page).unwrap();
        assert_eq!(os::Vm(true).protect(rx), 0);
        assert!(os::bti(at).unwrap());
        for flags in [IH_LIVE, IH_QUIESCENT] {
            let opts = Options {
                entry: None,
                leave: None,
                replace: None,
                user: ptr::null_mut(),
                flags,
            };
            let mut site = ptr::null_mut();
            assert_eq!(crate::ih_attach(at as _, &opts, &mut site), 0);
            assert!(os::bti(at).unwrap());
            assert_eq!(crate::ih_detach(site), 0);
            assert_eq!(crate::ih_reclaim_quiescent(site), 0);
            assert!(os::bti(at).unwrap());
        }
        os::unmap(at, page);
    }
}
