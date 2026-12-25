use super::{delta, Error, Result};

/// Number of words skipped before patching and whether LR has been signed.
pub fn landing(words: [u32; 3]) -> Result<(usize, bool)> {
    let mut pac = false;
    for (n, word) in words.into_iter().enumerate() {
        match word {
            0xd503241f | 0xd503245f | 0xd503249f | 0xd50324df => (),
            0xd503233f if !pac => pac = true,
            0xd503233f | 0xd503237f => return Err(Error::Unsupported),
            _ => return Ok((n, pac)),
        }
    }
    Err(Error::Unsupported)
}

fn signed(v: u32, bits: u32) -> i64 {
    ((v as i64) << (64 - bits)) >> (64 - bits)
}

/// (immediate mask, immediate shift, signed width, address scale).
fn class(i: u32) -> Option<(u32, u32, u32, u32)> {
    if i & 0x7c000000 == 0x14000000 {
        Some((0x03ffffff, 0, 26, 2))
    } else if i & 0xff000000 == 0x54000000
        || i & 0x7e000000 == 0x34000000
        || i & 0x3b000000 == 0x18000000
    {
        Some((0x00ffffe0, 5, 19, 2))
    } else if i & 0x7e000000 == 0x36000000 {
        Some((0x0007ffe0, 5, 14, 2))
    } else {
        None
    }
}

pub fn target(i: u32, pc: u64) -> Option<u64> {
    if i & 0x1f000000 == 0x10000000 {
        let imm = ((i >> 5) & 0x7ffff) << 2 | ((i >> 29) & 3);
        let page = i & 0x80000000 != 0;
        Some(
            (if page { pc & !4095 } else { pc })
                .wrapping_add((signed(imm, 21) << if page { 12 } else { 0 }) as u64),
        )
    } else {
        class(i).map(|(m, s, b, a)| pc.wrapping_add((signed((i & m) >> s, b) << a) as u64))
    }
}

pub fn relocate(i: u32, pc: u64, dst: u64) -> Result<u32> {
    if pc & 3 != 0 || dst & 3 != 0 {
        return Err(Error::Invalid);
    }
    let Some(t) = target(i, pc) else {
        // Exclusive accesses may depend on nearby instructions and the exclusive monitor.
        if i & 0x3f000000 == 0x08000000 || i & 0xffff0000 == 0 {
            return Err(Error::Unsupported);
        }
        return Ok(i);
    };
    if i & 0x1f000000 == 0x10000000 {
        let page = i & 0x80000000 != 0;
        let d = if page {
            delta(t >> 12, dst >> 12, 21)?
        } else {
            delta(t, dst, 21)?
        } as u32;
        Ok((i & !0x60ffffe0) | ((d & 3) << 29) | (((d >> 2) & 0x7ffff) << 5))
    } else {
        let (m, s, b, a) = class(i).ok_or(Error::Unsupported)?;
        let d = delta(t, dst, b + a)?;
        if d & ((1 << a) - 1) != 0 {
            return Err(Error::Range);
        }
        Ok((i & !m) | (((d >> a) as u32) << s & m))
    }
}

pub fn validate(old: u32, new: u32, pc: u64, dst: u64) -> Result<()> {
    if (pc | dst) & 3 != 0 || old & 0x3f000000 == 0x08000000 || old & 0xffff0000 == 0 {
        return Err(Error::Validation);
    }
    let mask = if old & 0x1f000000 == 0x10000000 {
        0x60ffffe0
    } else {
        class(old).map(|x| x.0).unwrap_or(0)
    };
    if old & !mask != new & !mask || target(old, pc) != target(new, dst) {
        return Err(Error::Validation);
    }
    Ok(())
}

pub fn branch(pc: u64, dst: u64) -> Result<u32> {
    relocate(0x14000000, dst, pc)
}

fn arm_base(rn: u32, sp: i64, fp: Option<i64>) -> Option<i64> {
    if rn == 31 {
        Some(sp)
    } else if rn == 29 {
        fp
    } else {
        None
    }
}

fn step_arm(w: u32, sp: &mut i64, fp: &mut Option<i64>) -> Option<bool> {
    if w & 0xfffff01f == 0xd503201f || w & 0xfc000000 == 0x94000000 {
        return Some(true);
    }
    if w == 0xd65f03c0 || w == 0xd65f0fff {
        return if *sp == 0 && fp.is_none() {
            Some(false)
        } else {
            None
        };
    }
    if w & 0xff8003ff == 0xd10003ff || w & 0xff8003ff == 0x910003ff {
        let imm = (((w >> 10) & 0xfff) as i64) << if w & (1 << 22) != 0 { 12 } else { 0 };
        *sp = if w & 0x40000000 != 0 {
            sp.checked_sub(imm)?
        } else {
            sp.checked_add(imm)?
        };
        return if *sp <= 0 && *sp >= -8192 {
            Some(true)
        } else {
            None
        };
    }
    if w & 0xff8003ff == 0x910003fd {
        let imm = (((w >> 10) & 0xfff) as i64) << if w & (1 << 22) != 0 { 12 } else { 0 };
        let nfp = sp.checked_add(imm)?;
        #[allow(clippy::manual_range_contains)]
        if !(nfp >= -8192 && nfp <= 0) {
            return None;
        }
        *fp = Some(nfp);
        return Some(true);
    }
    if w == 0x910003bf {
        *sp = (*fp)?;
        return if *sp <= 0 && *sp >= -8192 {
            Some(true)
        } else {
            None
        };
    }
    let (rn, rt, rt2) = ((w >> 5) & 31, w & 31, (w >> 10) & 31);
    if w & 0x3a000000 == 0x28000000 {
        let (opc, vec, idx, load) = (
            w >> 30,
            w & (1 << 26) != 0,
            (w >> 23) & 3,
            w & (1 << 22) != 0,
        );
        let scale = 4i64 << if vec { opc & 3 } else { opc >> 1 };
        let off = ((((w >> 15) & 0x7f) as i64) << 57 >> 57).checked_mul(scale)?;
        if let Some(b) = arm_base(rn, *sp, *fp) {
            let at = if idx == 1 { b } else { b.checked_add(off)? };
            if at.checked_add(2 * scale)? > 0 {
                return None;
            }
            if idx == 1 || idx == 3 {
                let nb = b.checked_add(off)?;
                #[allow(clippy::manual_range_contains)]
                if !(nb >= -8192 && nb <= 0) {
                    return None;
                }
                if rn == 31 {
                    *sp = nb
                } else {
                    *fp = Some(nb)
                }
            }
        }
        if !load && !vec && fp.is_some() && (rt == 29 || rt2 == 29) {
            return None;
        }
        if load && !vec && (rt == 29 || rt2 == 29) {
            *fp = None
        }
        return Some(true);
    }
    if w & 0x3b000000 == 0x39000000 {
        let (size, vec, opc) = (w >> 30, w & (1 << 26) != 0, (w >> 22) & 3);
        let scale = if vec && opc & 2 != 0 {
            16
        } else {
            1i64 << size
        };
        let uimm = (((w >> 10) & 0xfff) as i64).checked_mul(scale)?;
        if let Some(b) = arm_base(rn, *sp, *fp) {
            if b.checked_add(uimm)?.checked_add(scale)? > 0 {
                return None;
            }
        }
        if !vec && opc == 0 && fp.is_some() && rt == 29 {
            return None;
        }
        if opc != 0 && !vec && rt == 29 {
            *fp = None
        }
        return Some(true);
    }
    let reg_ok = w & 0x1f000000 == 0x10000000
        || w & 0x1f800000 == 0x12800000
        || (w & 0x1f000000 == 0x13000000 && rn != 31 && !(rn == 29 && fp.is_some()));
    if reg_ok {
        if rt == 29 {
            *fp = None
        }
        return Some(true);
    }
    if w & 0x1f000000 == 0x11000000 {
        if (rt == 31 && w & (1 << 29) == 0) || rn == 31 || (rn == 29 && fp.is_some()) {
            return None;
        }
        if rt == 29 {
            *fp = None
        }
        return Some(true);
    }
    if w & 0x0a000000 == 0x0a000000 && w & 0xfc000000 != 0xd4000000 && w & 0xfe000000 != 0xd6000000
    {
        let (rm, ra) = ((w >> 16) & 31, (w >> 10) & 31);
        if (w & 0x1f200000 == 0x0b200000 && (rt == 31 || rn == 31))
            || (fp.is_some()
                && (rn == 29 || rm == 29 || (w & 0x1f000000 == 0x1b000000 && ra == 29)))
        {
            return None;
        }
        if rt == 29 {
            *fp = None
        }
        return Some(true);
    }
    None
}

/// Conservatively prove that an AArch64 function entry never reads entry
/// stack arguments (`[entry_sp + >=0]`) or escapes `sp` / stack-derived `x29`.
#[derive(Clone, Copy)]
struct Node {
    pc: usize,
    sp: i64,
    fp: i64,
    has_fp: bool,
}

const EMPTY: Node = Node {
    pc: 0,
    sp: 0,
    fp: 0,
    has_fp: false,
};

fn seen_node(seen: &[Node; 64], n: usize, cur: Node) -> bool {
    let mut i = 0;
    while i < n && i < 64 {
        let Some(&s) = seen.get(i) else { return false };
        if s.pc == cur.pc && s.sp == cur.sp && s.fp == cur.fp && s.has_fp == cur.has_fp {
            return true;
        }
        i += 1;
    }
    false
}

fn visit_arm(code: &[u8], cur: Node) -> Option<(Option<Node>, Option<Node>)> {
    let bytes = code.get(cur.pc..cur.pc + 4)?;
    let w = u32::from_le_bytes(bytes.try_into().ok()?);
    let kind = if w & 0xfc000000 == 0x14000000 {
        1u8
    } else if w & 0xff000010 == 0x54000000
        || w & 0x7e000000 == 0x34000000
        || w & 0x7e000000 == 0x36000000
    {
        2u8
    } else {
        0u8
    };
    if kind != 0 {
        let t = target(w, cur.pc as u64)?;
        if t >= code.len() as u64 || t & 3 != 0 {
            return None;
        }
        let br = Some(Node {
            pc: t as usize,
            ..cur
        });
        let ft = if kind == 2 {
            Some(Node {
                pc: cur.pc + 4,
                ..cur
            })
        } else {
            None
        };
        return Some((br, ft));
    }
    let (mut sp, mut fp) = (cur.sp, if cur.has_fp { Some(cur.fp) } else { None });
    match step_arm(w, &mut sp, &mut fp) {
        Some(true) => {
            let (fp_val, has_fp) = match fp {
                Some(v) => (v, true),
                None => (0, false),
            };
            Some((
                Some(Node {
                    pc: cur.pc + 4,
                    sp,
                    fp: fp_val,
                    has_fp,
                }),
                None,
            ))
        }
        Some(false) => Some((None, None)),
        None => None,
    }
}

fn run_arm(
    code: &[u8],
    work: &mut [Node; 32],
    seen: &mut [Node; 64],
    top: usize,
    nseen: usize,
    fuel: usize,
) -> bool {
    if fuel == 0 {
        return false;
    }
    if top == 0 {
        return true;
    }
    let mut t = top - 1;
    let Some(&cur) = work.get(t) else {
        return false;
    };
    if seen_node(seen, nseen, cur) {
        return run_arm(code, work, seen, t, nseen, fuel - 1);
    }
    let Some(slot) = seen.get_mut(nseen) else {
        return false;
    };
    *slot = cur;
    let Some((a, b)) = visit_arm(code, cur) else {
        return false;
    };
    if let Some(n) = a {
        let Some(w) = work.get_mut(t) else {
            return false;
        };
        *w = n;
        t += 1;
    }
    if let Some(n) = b {
        let Some(w) = work.get_mut(t) else {
            return false;
        };
        *w = n;
        t += 1;
    }
    run_arm(code, work, seen, t, nseen + 1, fuel - 1)
}

/// Conservatively prove that an AArch64 function entry never reads entry
/// stack arguments (`[entry_sp + >=0]`) or escapes `sp` / stack-derived `x29`.
pub fn no_stack_args(code: &[u8], entry: usize) -> bool {
    if entry >= code.len() || entry & 3 != 0 || code.len() < 4 || code.len() & 3 != 0 {
        return false;
    }
    let mut work = [EMPTY; 32];
    let mut seen = [EMPTY; 64];
    work[0] = Node {
        pc: entry,
        sp: 0,
        fp: 0,
        has_fp: false,
    };
    run_arm(code, &mut work, &mut seen, 1, 0, 128)
}
