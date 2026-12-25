//! Decode supported instruction lengths and relocate complete instruction windows.
//! A successful decode describes the layout needed for relocation. It does not
//! certify that every operand or prefix combination is legal on the host.

macro_rules! any_opcode {
    ($op:expr, $($pat:pat_param)|+) => {
        $(matches!($op, $pat))|+
    };
}

use super::{delta, window, write, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relative {
    None,
    Rip,
    Call,
    Jump,
    Cond(u8),
}

#[derive(Clone, Copy, Debug)]
pub struct Instruction {
    pub len: usize,
    /// Byte offset of the relative operand from the start of the instruction.
    pub displacement: usize,
    /// Relative operand size in bytes, zero when no displacement needs relocation.
    pub width: usize,
    pub relative: Relative,
    /// Stop extending a patch window past an unconditional transfer.
    pub terminal: bool,
}

fn byte(b: &[u8], p: &mut usize) -> Result<u8> {
    if *p >= 15 {
        return Err(Error::Unsupported);
    }
    let v = *b.get(*p).ok_or(Error::Invalid)?;
    *p += 1;
    Ok(v)
}

#[derive(Clone, Copy)]
struct Meta {
    map: u8,
    op: u8,
    rex: u8,
    addr32: bool,
    vector: bool,
    modrm: Option<u8>,
    sib: Option<u8>,
    disp: i64,
    imm: usize,
}

/// Length decoding uses an allowlist; unknown/reserved maps and XOP are rejected.
pub fn decode(b: &[u8]) -> Result<Instruction> {
    Ok(decode_full(b)?.0)
}

fn decode_full(b: &[u8]) -> Result<(Instruction, Meta)> {
    let mut p = 0;
    let (mut op, op16, addr32, mut rex) = prefixes(b, &mut p)?;
    let (mut map, mut vector, mut broadcast) = (0, false, false);
    match op {
        0x0f => {
            map = 1;
            op = byte(b, &mut p)?;
            if op == 0x38 || op == 0x3a {
                map = if op == 0x38 { 2 } else { 3 };
                op = byte(b, &mut p)?;
            }
        }
        0xc5 => {
            let b1 = byte(b, &mut p)?;
            rex = ((b1 >> 7) ^ 1) << 2;
            map = 1;
            vector = true;
            op = byte(b, &mut p)?;
        }
        0xc4 => {
            let (m, w) = (byte(b, &mut p)?, byte(b, &mut p)?);
            map = m & 31;
            rex = (((m >> 5) & 7) ^ 7) | ((w & 128) >> 4);
            vector = true;
            op = byte(b, &mut p)?;
        }
        0x62 => {
            let (m, w, v) = (byte(b, &mut p)?, byte(b, &mut p)?, byte(b, &mut p)?);
            if m & 12 != 0 || w & 4 == 0 || v & 0x60 == 0x60 {
                return Err(Error::Unsupported);
            }
            map = m & 7;
            broadcast = w == 0x7d && v & 0x10 == 0;
            rex = (((m >> 5) & 7) ^ 7) | ((w & 128) >> 4);
            vector = true;
            op = byte(b, &mut p)?;
        }
        _ => {}
    }
    let rexw = rex & 8 != 0;
    let os = if op16 && !rexw { 2 } else { 4 };
    let (i, has_modrm, imm) = operands(op, map, os, addr32, rexw, vector, broadcast)?;
    let mut meta = Meta {
        map,
        op,
        rex,
        addr32,
        vector,
        modrm: None,
        sib: None,
        disp: 0,
        imm,
    };
    let (i, imm) = if has_modrm {
        addressing(b, &mut p, (os, addr32), i, &mut meta)?
    } else {
        (i, imm)
    };
    let inst = finish(i, p, imm, map, b.len())?;
    meta.disp = read_disp(b, p, meta.disp)?;
    Ok((inst, meta))
}

fn read_disp(b: &[u8], p: usize, disp: i64) -> Result<i64> {
    if disp == 1 {
        Ok(*b
            .get(p.checked_sub(1).ok_or(Error::Invalid)?)
            .ok_or(Error::Invalid)? as i8 as i64)
    } else if disp == 4 {
        let w = window(b, p.checked_sub(4).ok_or(Error::Invalid)?, 4)?;
        Ok(i32::from_le_bytes(w.try_into().map_err(|_| Error::Invalid)?) as i64)
    } else {
        Ok(0)
    }
}

fn finish(
    mut i: Instruction,
    mut p: usize,
    imm: usize,
    map: u8,
    available: usize,
) -> Result<Instruction> {
    if matches!(
        i.relative,
        Relative::Call | Relative::Jump | Relative::Cond(_)
    ) {
        // Operand-size-prefixed rel32 and branch-hint prefixes need separate rewrite rules.
        let opcode_len = if imm == 1 || map == 0 { 1 } else { 2 };
        if p != opcode_len {
            return Err(Error::Unsupported);
        }
        i.displacement = p;
        i.width = imm;
    }
    p += imm;
    if p == 0 || p > 15 {
        return Err(Error::Unsupported);
    }
    if p > available {
        return Err(Error::Invalid);
    }
    i.len = p;
    Ok(i)
}

fn operands(
    op: u8,
    map: u8,
    os: usize,
    addr32: bool,
    rexw: bool,
    vector: bool,
    broadcast: bool,
) -> Result<(Instruction, bool, usize)> {
    let (mut modrm, mut imm) = (false, 0);
    let mut i = Instruction {
        len: 0,
        displacement: 0,
        width: 0,
        relative: Relative::None,
        terminal: false,
    };
    if map == 0 {
        match op {
            _ if op <= 0x3f && op & 7 <= 3 => modrm = true,
            0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c => imm = 1,
            0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d => imm = os,
            _ if plain(op) => {}
            0x63 | 0x8d | 0x8f | 0xfe | 0xff | 0xf6 | 0xf7 => modrm = true,
            0x68 => imm = os,
            0x69 | 0x81 | 0xc7 => {
                modrm = true;
                imm = os;
            }
            0x6a | 0xa8 | 0xb0..=0xb7 => imm = 1,
            0x6b | 0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => {
                modrm = true;
                imm = 1;
            }
            0x70..=0x7f => {
                i.relative = Relative::Cond(op & 15);
                imm = 1;
            }
            0xa0..=0xa3 => imm = if addr32 { 4 } else { 8 },
            0xa9 => imm = os,
            0xb8..=0xbf => imm = if rexw { 8 } else { os },
            0xc2 => {
                imm = 2;
                i.terminal = true;
            }
            0xc3 => i.terminal = true,
            0xe8 => {
                i.relative = Relative::Call;
                imm = 4;
            }
            0xe9 | 0xeb => {
                i.relative = Relative::Jump;
                imm = if op == 0xeb { 1 } else { 4 };
                i.terminal = true;
            }
            0x84..=0x8b | 0xd0..=0xd3 => modrm = true,
            _ => return Err(Error::Unsupported),
        }
    } else if map == 1 && !vector && op & 0xf0 == 0x80 {
        i.relative = Relative::Cond(op & 15);
        imm = 4;
    } else if map == 1 {
        match op {
            0x31 | 0x32 | 0x33 | 0xa0 | 0xa1 | 0xa2 | 0xa8 | 0xa9 | 0xc8..=0xcf if !vector => {}
            0x77 => {}

            _ if extended(op) => {
                modrm = true;
                if matches!(op, 0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6) {
                    imm = 1;
                }
                // AMD immediate forms of EXTRQ/INSERTQ are not ordinary ModRM instructions.
                if matches!(op, 0x78 | 0x79) {
                    return Err(Error::Unsupported);
                }
            }
            _ => return Err(Error::Unsupported),
        }
    } else if map == 2 || map == 3 {
        // Only well-understood SSE/AVX maps; newer/reserved opcode spaces fail closed.
        let known = if map == 2 {
            any_opcode!(
                op,
                0x00..=0x0b
                    | 0x17
                    | 0x1c..=0x1e
                    | 0x20..=0x25
                    | 0x28..=0x2b
                    | 0x30..=0x35
                    | 0x37..=0x41
                    | 0x58
                    | 0xdb..=0xdf
                    | 0xf0..=0xf7
            )
        } else {
            any_opcode!(
                op,
                0x08..=0x0f
                    | 0x14..=0x17
                    | 0x20..=0x22
                    | 0x40..=0x42
                    | 0x44
                    | 0x60..=0x63
                    | 0xcc
                    | 0xdf
            )
        };
        // EVEX.66.0F38.W0 7A broadcasts a byte from a general register.
        if !(known || (broadcast && map == 2 && op == 0x7a)) {
            return Err(Error::Unsupported);
        }
        modrm = true;
        imm = if map == 3 { 1 } else { 0 };
    } else {
        return Err(Error::Unsupported);
    }
    Ok((i, modrm, imm))
}

/// Resolve a signed displacement relative to the end of the instruction.
/// Supply the same instruction bytes that produced the decoded layout.
pub fn target(bytes: &[u8], pc: u64, i: Instruction) -> Result<u64> {
    let d = bytes
        .get(i.displacement..i.displacement.checked_add(i.width).ok_or(Error::Range)?)
        .ok_or(Error::Invalid)?;
    let value = match i.width {
        1 => *d.first().ok_or(Error::Invalid)? as i8 as i64,
        4 => i32::from_le_bytes(d.try_into().map_err(|_| Error::Invalid)?) as i64,
        _ => return Err(Error::Invalid),
    };
    Ok(pc.wrapping_add(i.len as u64).wrapping_add(value as u64))
}

/// The first `len` bytes replace `consumed` input bytes. Short branches
/// can widen, so the two lengths need not agree.
#[derive(Clone)]
pub struct Block {
    pub bytes: [u8; 256],
    pub len: usize,
    pub consumed: usize,
}

// Corresponding instruction starts in the input and output byte streams.
#[derive(Clone, Copy)]
struct Step(usize, usize);

/// Expand short branches and remap internal branches only to original boundaries.
pub fn relocate(src: &[u8], pc: u64, dst: u64, minimum: usize) -> Result<Block> {
    if minimum == 0 {
        return Ok(Block {
            bytes: [0; 256],
            len: 0,
            consumed: 0,
        });
    }
    let mut plan = [Step(0, 0); 32];
    let (n, pos, out) = layout(src, minimum, &mut plan)?;
    let mut block = Block {
        bytes: [0; 256],
        len: out,
        consumed: pos,
    };
    // Reserve five bytes for the jump back to the unmodified code.
    if out > 251 {
        return Err(Error::Capacity);
    }
    let steps = plan.get(..n).ok_or(Error::Capacity)?;
    let mut k = 0;
    loop {
        let step = *steps.get(k).ok_or(Error::Invalid)?;
        emit(src, pc, dst, &mut block, steps, step)?;
        k += 1;
        if k == n {
            return Ok(block);
        }
    }
}

fn boundary(steps: &[Step], offset: u64) -> Result<usize> {
    for &Step(old, new) in steps {
        if old as u64 == offset {
            return Ok(new);
        }
    }
    Err(Error::Unsupported)
}

fn emit(
    src: &[u8],
    pc: u64,
    dst: u64,
    block: &mut Block,
    steps: &[Step],
    Step(s, d): Step,
) -> Result<()> {
    let i = decode(src.get(s..).ok_or(Error::Invalid)?)?;
    let len = expanded(i);
    write(&mut block.bytes, d, window(src, s, i.len)?)?;
    if i.relative != Relative::None {
        let mut t = target(
            src.get(s..).ok_or(Error::Invalid)?,
            pc.wrapping_add(s as u64),
            i,
        )?;
        if t >= pc && t < pc.wrapping_add(block.consumed as u64) {
            if i.relative == Relative::Rip {
                return Err(Error::Unsupported);
            }
            t = dst.wrapping_add(boundary(steps, t - pc)? as u64);
        }
        let displacement = if i.width == 1 {
            match i.relative {
                Relative::Jump => {
                    write(&mut block.bytes, d, &[0xe9])?;
                    1
                }
                Relative::Cond(c) => {
                    write(&mut block.bytes, d, &[0x0f, 0x80 | c])?;
                    2
                }
                _ => return Err(Error::Unsupported),
            }
        } else {
            i.displacement
        };
        let v = delta(t, dst.wrapping_add(d as u64).wrapping_add(len as u64), 32)? as i32;
        write(&mut block.bytes, d + displacement, &v.to_le_bytes())?;
    }
    Ok(())
}

fn expanded(i: Instruction) -> usize {
    match (i.relative, i.width) {
        (Relative::Jump, 1) => 5,
        (Relative::Cond(_), 1) => 6,
        _ => i.len,
    }
}

fn layout(src: &[u8], minimum: usize, plan: &mut [Step; 32]) -> Result<(usize, usize, usize)> {
    let (mut n, mut pos, mut out) = (0, 0, 0);
    loop {
        if n == 32 {
            return Err(Error::Capacity);
        }
        let i = decode(src.get(pos..).ok_or(Error::Invalid)?)?;
        plan[n] = Step(pos, out);
        n += 1;
        pos += i.len;
        out += expanded(i);
        if pos >= minimum {
            break;
        }
        if i.terminal {
            return Err(Error::Unsupported);
        }
    }
    Ok((n, pos, out))
}

pub use super::validator::x86 as validate;

fn prefixes(b: &[u8], p: &mut usize) -> Result<(u8, bool, bool, u8)> {
    let (mut seen, mut rex) = (0u8, 0u8);
    loop {
        let op = byte(b, p)?;
        let group = match op {
            0xf0 => return Err(Error::Unsupported),
            0xf2 | 0xf3 => 1,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 => 2,
            0x66 => 4,
            0x67 => 8,
            0x40..=0x47 => {
                rex = op & 15;
                16
            }
            0x48..=0x4f => {
                rex = op & 15;
                32
            }
            0xc4 | 0xc5 | 0x62 if seen & 0x35 != 0 => return Err(Error::Unsupported),
            _ => return Ok((op, seen & 4 != 0, seen & 8 != 0, rex)),
        };
        // A REX prefix must be last. Accept at most one prefix per group.
        if seen >= 16 || seen & group != 0 {
            return Err(Error::Unsupported);
        }
        seen |= group;
    }
}

fn addressing(
    b: &[u8],
    p: &mut usize,
    (os, addr32): (usize, bool),
    mut i: Instruction,
    meta: &mut Meta,
) -> Result<(Instruction, usize)> {
    let (map, op, mut imm) = (meta.map, meta.op, meta.imm);
    let m = byte(b, p)?;
    if (map == 2) & (op == 0x7a) & (m < 0xc0) {
        return Err(Error::Unsupported);
    }
    let ext = (m >> 3) & 7;
    if (map == 1) & (op == 0x1f) & (ext != 0) {
        return Err(Error::Unsupported);
    }
    if map == 0 {
        // Copying FF /2 or /3 would push the trampoline PC as the return link.
        if (op == 0xff) & (m & 0x30 == 0x10) {
            return Err(Error::Unsupported);
        }
        if (any_opcode!(op, 0x8f | 0xc6 | 0xc7) & (ext != 0))
            | ((op == 0x8d) & (m >= 0xc0))
            | ((op == 0xfe) & (ext > 1))
            | ((op == 0xff) & ((ext == 7) | ((ext == 5) & (m >= 0xc0))))
        {
            return Err(Error::Unsupported);
        }
        if (op == 0xf6 || op == 0xf7) && ext <= 1 {
            imm = if op == 0xf6 { 1 } else { os };
        }
        if op == 0xff && matches!(ext, 4 | 5) {
            i.terminal = true;
        }
    }
    let mode = m >> 6;
    let rm = m & 7;
    let mut disp = 0;
    if mode != 3 && rm == 4 {
        let sib = byte(b, p)?;
        meta.sib = Some(sib);
        if mode == 0 && sib & 7 == 5 {
            disp = 4;
        }
    }
    if mode == 0 && rm == 5 {
        disp = 4;
        // Address-size override uses EIP-relative addressing in long mode too.
        if addr32 {
            return Err(Error::Unsupported);
        }
        i.relative = Relative::Rip;
        i.displacement = *p;
        i.width = 4;
    }
    if mode == 1 {
        disp = 1;
    }
    if mode == 2 {
        disp = 4;
    }
    *p += disp;
    meta.modrm = Some(m);
    meta.disp = disp as i64;
    meta.imm = imm;
    Ok((i, imm))
}

fn plain(op: u8) -> bool {
    any_opcode!(
        op,
        0x50..=0x5f
            | 0x90 | 0x98 | 0x99
            | 0x9b..=0x9f
            | 0xa4..=0xa7
            | 0xaa..=0xaf
            | 0xc9
            | 0xf5
            | 0xf8..=0xfd
    )
}

fn extended(op: u8) -> bool {
    any_opcode!(
        op,
        0x10..=0x1f
            | 0x28..=0x2f
            | 0x40..=0x76
            | 0x78..=0x7f
            | 0x90..=0x9f
            | 0xa3..=0xa7
            | 0xab..=0xc7
            | 0xd0..=0xff
    )
}

fn stack_offset(meta: Meta, sp: i64, bp: Option<i64>) -> core::result::Result<Option<i64>, ()> {
    let Some(m) = meta.modrm else { return Ok(None) };
    let (mode, rm) = (m >> 6, m & 7);
    if mode == 3 {
        return Ok(None);
    }
    let (base, has_index) = if rm == 4 {
        let s = meta.sib.ok_or(())?;
        let idx = ((s >> 3) & 7) | ((meta.rex & 2) << 2);
        // Reject tracked rbp as a SIB index regardless of base (including REX.B bases).
        if idx == 5 && bp.is_some() {
            return Err(());
        }
        let b = (s & 7) | ((meta.rex & 1) << 3);
        (b, idx != 4)
    } else {
        (rm | ((meta.rex & 1) << 3), false)
    };
    let origin = if base == 4 {
        Some(sp)
    } else if base == 5 && mode != 0 {
        bp
    } else {
        None
    };
    let Some(origin) = origin else {
        return Ok(None);
    };
    if has_index {
        return Err(());
    }
    Ok(Some(origin.checked_add(meta.disp).ok_or(())?))
}

fn imm_signed(bytes: &[u8], len: usize) -> Option<i64> {
    if len == 1 {
        Some(*bytes.last()? as i8 as i64)
    } else if len == 4 {
        let tail = bytes.get(bytes.len().checked_sub(4)?..)?;
        Some(i32::from_le_bytes(tail.try_into().ok()?) as i64)
    } else {
        None
    }
}

fn reg_ok(dst: u8, bp: Option<i64>, clear_bp: bool) -> Option<Option<i64>> {
    if dst == 4 {
        None
    } else if dst == 5 {
        if clear_bp {
            Some(None)
        } else if bp.is_some() {
            None
        } else {
            Some(bp)
        }
    } else {
        Some(bp)
    }
}

fn src_ok(reg: u8, bp: Option<i64>) -> bool {
    reg != 4 && !(reg == 5 && bp.is_some())
}

fn check_stack_op(op: u8, reg: u8, sp: i64, bp: Option<i64>) -> Option<(i64, Option<i64>, bool)> {
    match op {
        0x50..=0x57 => {
            if src_ok(reg, bp) {
                Some((sp.checked_sub(8)?, bp, true))
            } else {
                None
            }
        }
        0x58..=0x5f => {
            let nsp = sp.checked_add(8)?;
            if nsp <= 0 {
                Some((nsp, reg_ok(reg, bp, true)?, true))
            } else {
                None
            }
        }
        0x9c => Some((sp.checked_sub(8)?, bp, true)),
        0x9d => {
            let nsp = sp.checked_add(8)?;
            if nsp <= 0 {
                Some((nsp, bp, true))
            } else {
                None
            }
        }
        0xc9 => {
            let nsp = bp?.checked_add(8)?;
            if nsp <= 0 {
                Some((nsp, None, true))
            } else {
                None
            }
        }
        // Reject ret when sp != 0 or tracked rbp is live (prevents computed-target bypasses).
        0xc3 => {
            if sp == 0 && bp.is_none() {
                Some((sp, bp, false))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[allow(clippy::manual_range_contains)]
fn check_mov(
    op: u8,
    reg: u8,
    rm: u8,
    mode: u8,
    eff: Option<i64>,
    sp: i64,
    bp: Option<i64>,
) -> Option<(i64, Option<i64>)> {
    if op == 0x8d {
        let Some(e) = eff else {
            return Some((sp, reg_ok(reg, bp, true)?));
        };
        return match reg {
            4 => {
                if e <= 0 && e >= -8192 {
                    Some((e, bp))
                } else {
                    None
                }
            }
            5 => {
                if e <= 0 && e >= -8192 {
                    Some((sp, Some(e)))
                } else {
                    None
                }
            }
            // Reject lea derived from rsp or tracked rbp into any other register.
            _ => None,
        };
    }
    if mode == 3 {
        let (src, dst) = if op == 0x89 { (reg, rm) } else { (rm, reg) };
        if src == 4 && dst == 5 {
            Some((sp, Some(sp)))
        } else if src == 5 && dst == 4 {
            let nsp = bp?;
            if nsp <= 0 && nsp >= -8192 {
                Some((nsp, bp))
            } else {
                None
            }
        } else if !src_ok(src, bp) {
            None
        } else {
            Some((sp, reg_ok(dst, bp, true)?))
        }
    } else if op == 0x89 {
        if !src_ok(reg, bp) {
            None
        } else {
            Some((sp, bp))
        }
    } else {
        Some((sp, reg_ok(reg, bp, true)?))
    }
}

fn push_rm_ok(mode: u8, rm: u8, sp: i64, bp: Option<i64>) -> Option<(i64, Option<i64>)> {
    if mode == 3 && !src_ok(rm, bp) {
        None
    } else {
        Some((sp.checked_sub(8)?, bp))
    }
}

fn alu_ok(
    op: u8,
    mode: u8,
    reg: u8,
    rm: u8,
    sp: i64,
    bp: Option<i64>,
) -> Option<(i64, Option<i64>)> {
    if mode == 3 {
        if (op == 0x31 || op == 0x33) && reg == 5 && rm == 5 {
            return Some((sp, None));
        }
        if !src_ok(reg, bp) || !src_ok(rm, bp) {
            return None;
        }
        if op & 2 != 0 {
            Some((sp, reg_ok(reg, bp, false)?))
        } else {
            Some((sp, reg_ok(rm, bp, false)?))
        }
    } else if !src_ok(reg, bp) {
        None
    } else {
        Some((sp, bp))
    }
}

fn rm_op_ok(
    mode: u8,
    rm: u8,
    sp: i64,
    bp: Option<i64>,
    clear_bp: bool,
) -> Option<(i64, Option<i64>)> {
    if mode != 3 {
        Some((sp, bp))
    } else if clear_bp {
        Some((sp, reg_ok(rm, bp, true)?))
    } else if !src_ok(rm, bp) {
        None
    } else {
        Some((sp, bp))
    }
}

fn mov_ext_ok(mode: u8, rm: u8, reg: u8, sp: i64, bp: Option<i64>) -> Option<(i64, Option<i64>)> {
    if !src_ok(reg, bp) || (mode == 3 && !src_ok(rm, bp)) {
        None
    } else {
        Some((sp, reg_ok(reg, bp, false)?))
    }
}

fn check_other(
    code: &[u8],
    pc: usize,
    i: Instruction,
    meta: Meta,
    (reg, rm, mode): (u8, u8, u8),
    sp: i64,
    bp: Option<i64>,
) -> Option<(i64, Option<i64>)> {
    let op = meta.op;
    let op_reg = (op & 7) | ((meta.rex & 1) << 3);
    let ext = (meta.modrm.unwrap_or(0) >> 3) & 7;
    match op {
        0x81 | 0x83 if mode == 3 && rm == 4 => {
            let imm = imm_signed(code.get(pc..pc + i.len)?, meta.imm)?;
            let nsp = match (meta.rex & 8 != 0, ext) {
                (true, 5) => sp.checked_sub(imm)?,
                (true, 0) => sp.checked_add(imm)?,
                _ => return None,
            };
            if nsp <= 0 {
                Some((nsp, bp))
            } else {
                None
            }
        }
        0x81 | 0x83 if mode == 3 && rm == 5 && bp.is_some() => {
            if ext == 7 {
                Some((sp, bp))
            } else {
                None
            }
        }
        0x81 | 0x83 => Some((sp, bp)),
        0xb8..=0xbf => Some((sp, reg_ok(op_reg, bp, true)?)),
        0x00..=0x3f if op & 7 <= 3 => alu_ok(op, mode, reg, rm, sp, bp),
        0x00..=0x3f if op & 7 == 4 || op & 7 == 5 => Some((sp, bp)),
        0x84 | 0x85 => mov_ext_ok(mode, rm, reg, sp, bp),
        0x8f => {
            let nsp = sp.checked_add(8)?;
            let nbp = if mode == 3 { reg_ok(rm, bp, true)? } else { bp };
            if nsp <= 0 {
                Some((nsp, nbp))
            } else {
                None
            }
        }
        0xc6 | 0xc7 => rm_op_ok(mode, rm, sp, bp, true),
        0xff if ext == 6 => push_rm_ok(mode, rm, sp, bp),
        0x86 | 0x87 | 0x88 | 0x8a | 0x63 | 0x69 | 0x6b => mov_ext_ok(mode, rm, reg, sp, bp),
        0xc0 | 0xc1 | 0xd0..=0xd3 | 0xf6 | 0xf7 | 0xfe => rm_op_ok(mode, rm, sp, bp, false),
        0x90 | 0x98 | 0x99 | 0xe8 | 0xe9 | 0xeb | 0x70..=0x7f => Some((sp, bp)),
        _ => None,
    }
}

fn check_map1(
    op: u8,
    mode: u8,
    reg: u8,
    rm: u8,
    sp: i64,
    bp: Option<i64>,
) -> Option<(i64, Option<i64>)> {
    match op {
        0x1e | 0x1f | 0x80..=0x8f => Some((sp, bp)),
        0x40..=0x4f | 0xb6 | 0xb7 | 0xbe | 0xbf | 0xaf => mov_ext_ok(mode, rm, reg, sp, bp),
        0x90..=0x9f => rm_op_ok(mode, rm, sp, bp, false),
        _ => None,
    }
}

fn step_x86(
    code: &[u8],
    pc: usize,
    i: Instruction,
    meta: Meta,
    sp: i64,
    bp: Option<i64>,
) -> Option<(i64, Option<i64>, Option<usize>)> {
    // Fail closed on all VEX/EVEX encodings (disp8*N scaling and vector register moves).
    if meta.vector {
        return None;
    }
    let Ok(eff) = stack_offset(meta, sp, bp) else {
        return None;
    };
    let is_lea = meta.map == 0 && meta.op == 0x8d;
    if !is_lea && matches!(eff, Some(e) if e >= 0) {
        return None;
    }
    let (reg, rm, mode) = match meta.modrm {
        Some(m) => (
            ((m >> 3) & 7) | ((meta.rex & 4) << 1),
            (m & 7) | ((meta.rex & 1) << 3),
            m >> 6,
        ),
        None => (99, 99, 3),
    };
    if meta.map != 0 {
        if meta.map != 1 {
            return None;
        }
        let (nsp, nbp) = check_map1(meta.op, mode, reg, rm, sp, bp)?;
        return Some((nsp, nbp, Some(pc + i.len)));
    }
    let (nsp, nbp, cont) = if matches!(meta.op, 0x50..=0x5f | 0x9c | 0x9d | 0xc2 | 0xc3 | 0xc9) {
        check_stack_op(meta.op, (meta.op & 7) | ((meta.rex & 1) << 3), sp, bp)?
    } else if matches!(meta.op, 0x89 | 0x8b | 0x8d) {
        let (s, b) = check_mov(meta.op, reg, rm, mode, eff, sp, bp)?;
        (s, b, true)
    } else {
        let (s, b) = check_other(code, pc, i, meta, (reg, rm, mode), sp, bp)?;
        (s, b, true)
    };
    if nsp >= -8192 {
        Some((nsp, nbp, if cont { Some(pc + i.len) } else { None }))
    } else {
        None
    }
}

/// Conservatively prove that a function entry never reads entry stack arguments
/// (`[entry_rsp + >=0]`) or escapes `rsp` / a stack-derived `rbp`.
#[derive(Clone, Copy)]
struct Node {
    pc: usize,
    sp: i64,
    bp: i64,
    has_bp: bool,
}

const EMPTY: Node = Node {
    pc: 0,
    sp: 0,
    bp: 0,
    has_bp: false,
};

fn seen_node(seen: &[Node; 64], n: usize, cur: Node) -> bool {
    let mut i = 0;
    while i < n && i < 64 {
        let Some(&s) = seen.get(i) else { return false };
        if s.pc == cur.pc && s.sp == cur.sp && s.bp == cur.bp && s.has_bp == cur.has_bp {
            return true;
        }
        i += 1;
    }
    false
}

fn visit_x86(code: &[u8], cur: Node) -> Option<(Option<Node>, Option<Node>)> {
    let tail = code.get(cur.pc..)?;
    let (i, meta) = decode_full(tail).ok()?;
    if meta.addr32 {
        return None;
    }
    let bp = if cur.has_bp { Some(cur.bp) } else { None };
    let (nsp, nbp, next) = step_x86(code, cur.pc, i, meta, cur.sp, bp)?;
    let (bp_val, has_bp) = match nbp {
        Some(v) => (v, true),
        None => (0, false),
    };
    let br = if matches!(i.relative, Relative::Jump | Relative::Cond(_)) {
        let t = target(tail, cur.pc as u64, i).ok()?;
        if t >= code.len() as u64 {
            return None;
        }
        Some(Node {
            pc: t as usize,
            sp: nsp,
            bp: bp_val,
            has_bp,
        })
    } else {
        None
    };
    let ft = if i.relative != Relative::Jump {
        next.map(|n| Node {
            pc: n,
            sp: nsp,
            bp: bp_val,
            has_bp,
        })
    } else {
        None
    };
    Some((br, ft))
}

fn run_x86(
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
        return run_x86(code, work, seen, t, nseen, fuel - 1);
    }
    let Some(slot) = seen.get_mut(nseen) else {
        return false;
    };
    *slot = cur;
    let Some((a, b)) = visit_x86(code, cur) else {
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
    run_x86(code, work, seen, t, nseen + 1, fuel - 1)
}

/// Conservatively prove that a function entry never reads entry stack arguments
/// (`[entry_rsp + >=0]`) or escapes `rsp` / a stack-derived `rbp`.
pub fn no_stack_args(code: &[u8], entry: usize) -> bool {
    if entry >= code.len() {
        return false;
    }
    let mut work = [EMPTY; 32];
    let mut seen = [EMPTY; 64];
    work[0] = Node {
        pc: entry,
        sp: 0,
        bp: 0,
        has_bp: false,
    };
    run_x86(code, &mut work, &mut seen, 1, 0, 128)
}
