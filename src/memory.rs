//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal (issue #132), and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// One `/proc/pressure/memory` line (Linux PSI): stall percentages over 10/60/300 s and total stall microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PressureLine { pub avg10: f32, pub avg60: f32, pub avg300: f32, pub total_us: u64 }

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MemoryPressure { pub some: PressureLine, pub full: Option<PressureLine> }

fn parse_pressure_line(line: &str) -> Option<PressureLine> {
    let mut p = PressureLine::default();
    for tok in line.split_whitespace() {
        let (k, v) = tok.split_once('=')?;
        match k {
            "avg10" => p.avg10 = v.parse().ok()?,
            "avg60" => p.avg60 = v.parse().ok()?,
            "avg300" => p.avg300 = v.parse().ok()?,
            "total" => p.total_us = v.parse().ok()?,
            _ => {}
        }
    }
    Some(p)
}

/// Parse `/proc/pressure/memory` (`some ...` and optional `full ...` lines).
pub fn parse_pressure(text: &str) -> Option<MemoryPressure> {
    let mut some = None;
    let mut full = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("some ") { some = parse_pressure_line(rest); }
        else if let Some(rest) = line.strip_prefix("full ") { full = parse_pressure_line(rest); }
    }
    Some(MemoryPressure { some: some?, full })
}

/// Current Linux memory pressure, or `None` when unavailable (non-Linux or PSI not exposed).
pub fn read_memory_pressure() -> Option<MemoryPressure> {
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/pressure/memory").ok()?;
        return parse_pressure(&t);
    }
    #[allow(unreachable_code)]
    None
}

/// Whether OS memory pressure is high enough to shrink host caches: PSI `some avg10` >= `STRATA_PSI_PCT` (default 10
/// percent; 0 disables). Magnitude lowers its cache budget on a pressure event; this reads the same Linux signal
/// when a cache decision is made.
pub fn memory_pressure_high() -> bool {
    static PCT: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let pct = *PCT.get_or_init(|| std::env::var("STRATA_PSI_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0));
    pct > 0.0 && read_memory_pressure().is_some_and(|p| p.some.avg10 >= pct)
}

/// Host cache budget under memory pressure: halved while the OS reports a high stall share.
pub fn effective_parked_budget(cache_ram: usize, pressure: bool) -> usize {
    if pressure { cache_ram / 2 } else { cache_ram }
}

/// RAM that programs can still take (Linux MemAvailable or Windows ullAvailPhys), or `None`.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        return m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.avail > 0 {
            return Some(m.avail);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// The memory limit of this process's cgroup: v2 `memory.max` of its own cgroup or one above it (a container sees
/// its own as the root), else v1 `memory.limit_in_bytes`. `None` without a limit.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned))).unwrap_or_default();
    let mut dir = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", own.trim_end_matches('/')));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut lim: Option<u64> = None;
    loop {
        if let Some(v) = read(dir.join("memory.max")) { lim = Some(lim.map_or(v, |l| l.min(v))); }
        if !dir.pop() || !dir.starts_with("/sys/fs/cgroup") { break; }
    }
    lim.or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes".into()))
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

const PAGE_SIZE: usize = 4096;
const LOCK_CHUNK: usize = 256 << 20;
const LOCK_MIN_SPARAM: u64 = 512 << 20;

fn lock_parked_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_LOCK_PARKED").as_deref() != Some(std::ffi::OsStr::new("0")))
}

/// Page-locked ledger tracking Windows hard working-set minimum so `VirtualLock` stays bounded to active locked bytes.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Default)]
struct WorkingSetLedger {
    base_min: usize,
    held: usize,
    applied_min: usize,
}

#[cfg_attr(not(windows), allow(dead_code))]
impl WorkingSetLedger {
    const SLACK: usize = 512 << 20;

    fn new(base_min: usize) -> Self {
        Self { base_min, held: 0, applied_min: base_min }
    }

    fn minimum(&self) -> usize {
        self.base_min.saturating_add(self.held)
    }

    fn hold(&mut self, bytes: usize) -> Option<usize> {
        let prev = self.minimum();
        self.held = self.held.saturating_add(bytes);
        if self.minimum() > self.applied_min {
            self.applied_min = self.minimum();
            Some(prev)
        } else {
            None
        }
    }

    fn release(&mut self, bytes: usize) -> Option<usize> {
        let prev = self.minimum();
        self.held = self.held.saturating_sub(bytes);
        if self.held == 0 && self.applied_min != self.base_min {
            self.applied_min = self.base_min;
            Some(prev)
        } else if self.held > 0 && self.applied_min.saturating_sub(self.minimum()) > Self::SLACK {
            self.applied_min = self.minimum();
            Some(prev)
        } else {
            None
        }
    }

    fn rollback(&mut self, previous_min: usize) {
        self.held = previous_min.saturating_sub(self.base_min);
        self.applied_min = self.base_min.max(previous_min);
    }
}

/// Bounded trim-and-retry helper for Windows `VirtualLock` working-set contention:
/// attempts `try_lock`, and on failure calls `trim` before retrying up to `max_retries` times.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn retry_lock_with_trim(max_retries: usize, mut try_lock: impl FnMut() -> bool, mut trim: impl FnMut()) -> bool {
    if try_lock() { return true; }
    for _ in 0..max_retries {
        trim();
        if try_lock() { return true; }
    }
    false
}

#[cfg(windows)]
mod win_lock {
    use super::WorkingSetLedger;
    use std::sync::{Mutex, OnceLock};

    #[repr(C)]
    struct Luid { low: u32, high: i32 }
    #[repr(C)]
    struct LuidAndAttrs { luid: Luid, attrs: u32 }
    #[repr(C)]
    struct TokenPrivileges { count: u32, privs: [LuidAndAttrs; 1] }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn CloseHandle(h: isize) -> i32;
        fn GetProcessWorkingSetSizeEx(p: isize, min: *mut usize, max: *mut usize, flags: *mut u32) -> i32;
        fn SetProcessWorkingSetSizeEx(p: isize, min: usize, max: usize, flags: u32) -> i32;
        fn VirtualLock(addr: *mut std::ffi::c_void, size: usize) -> i32;
        fn VirtualUnlock(addr: *mut std::ffi::c_void, size: usize) -> i32;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(proc_h: isize, access: u32, token: *mut isize) -> i32;
        fn LookupPrivilegeValueW(sys: *const u16, name: *const u16, luid: *mut Luid) -> i32;
        fn AdjustTokenPrivileges(tok: isize, disable_all: i32, new_st: *const TokenPrivileges, buf_len: u32, prev: *mut std::ffi::c_void, ret_len: *mut u32) -> i32;
    }

    struct QuotaState {
        read: bool,
        usable: bool,
        max0: usize,
        flags0: u32,
        ledger: WorkingSetLedger,
    }

    fn quota() -> &'static Mutex<QuotaState> {
        static Q: OnceLock<Mutex<QuotaState>> = OnceLock::new();
        Q.get_or_init(|| Mutex::new(QuotaState {
            read: false, usable: false, max0: 0, flags0: 0, ledger: WorkingSetLedger::default(),
        }))
    }

    fn enable_priv(name: &str) {
        const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;
        const TOKEN_QUERY: u32 = 0x08;
        const SE_PRIVILEGE_ENABLED: u32 = 0x2;
        let mut tok = 0isize;
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut tok) } == 0 {
            return;
        }
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let mut luid = Luid { low: 0, high: 0 };
        if unsafe { LookupPrivilegeValueW(std::ptr::null(), wide.as_ptr(), &mut luid) } != 0 {
            let tp = TokenPrivileges { count: 1, privs: [LuidAndAttrs { luid, attrs: SE_PRIVILEGE_ENABLED }] };
            unsafe { AdjustTokenPrivileges(tok, 0, &tp, 0, std::ptr::null_mut(), std::ptr::null_mut()) };
        }
        unsafe { CloseHandle(tok) };
    }

    fn apply_quota(q: &mut QuotaState, prev: usize) {
        const QUOTA_LIMITS_HARDWS_MIN_ENABLE: u32 = 0x1;
        const QUOTA_LIMITS_HARDWS_MAX_DISABLE: u32 = 0x8;
        let min = q.ledger.applied_min;
        let max = q.max0.max(min.saturating_add(WorkingSetLedger::SLACK));
        let flags = if q.ledger.held == 0 { q.flags0 } else { QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE };
        if unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min, max, flags) } == 0 {
            q.ledger.rollback(prev);
        }
    }

    fn hold_quota(bytes: usize) {
        let mut q = quota().lock().unwrap();
        if !q.read {
            q.read = true;
            enable_priv("SeIncreaseWorkingSetPrivilege");
            enable_priv("SeLockMemoryPrivilege");
            let mut min0 = 0usize;
            q.usable = unsafe { GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut min0, &mut q.max0, &mut q.flags0) } != 0;
            if q.usable { q.ledger = WorkingSetLedger::new(min0); }
        }
        if !q.usable { return; }
        if let Some(prev) = q.ledger.hold(bytes) { apply_quota(&mut q, prev); }
    }

    fn release_quota(bytes: usize) {
        if bytes == 0 { return; }
        let mut q = quota().lock().unwrap();
        if !q.usable { return; }
        if let Some(prev) = q.ledger.release(bytes) { apply_quota(&mut q, prev); }
    }

    pub unsafe fn lock_pages(ptr: *mut u8, len: usize) -> usize {
        hold_quota(len);
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(super::LOCK_CHUNK);
            let ok = super::retry_lock_with_trim(
                2,
                || unsafe { VirtualLock(ptr.add(off).cast(), chunk) } != 0,
                || unsafe {
                    // Request OS working-set trim of idle pages before retrying VirtualLock.
                    SetProcessWorkingSetSizeEx(GetCurrentProcess(), usize::MAX, usize::MAX, 0);
                },
            );
            if !ok {
                release_quota(len - off);
                return off;
            }
            off += chunk;
        }
        off
    }

    pub unsafe fn unlock_pages(ptr: *mut u8, locked_len: usize) {
        if locked_len == 0 { return; }
        unsafe { VirtualUnlock(ptr.cast(), locked_len) };
        release_quota(locked_len);
    }
}

#[cfg(target_os = "linux")]
mod linux_lock {
    use std::sync::atomic::{AtomicBool, Ordering};

    #[repr(C)]
    struct Rlimit { rlim_cur: u64, rlim_max: u64 }

    unsafe extern "C" {
        fn mlock(addr: *const std::ffi::c_void, len: usize) -> i32;
        fn munlock(addr: *const std::ffi::c_void, len: usize) -> i32;
        fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
    }

    fn try_raise_memlock() {
        static TRIED: AtomicBool = AtomicBool::new(false);
        if TRIED.swap(true, Ordering::Relaxed) { return; }
        const RLIMIT_MEMLOCK: i32 = 8;
        let mut rl = Rlimit { rlim_cur: 0, rlim_max: 0 };
        if unsafe { getrlimit(RLIMIT_MEMLOCK, &mut rl) } == 0 && rl.rlim_cur < rl.rlim_max {
            rl.rlim_cur = rl.rlim_max;
            unsafe { setrlimit(RLIMIT_MEMLOCK, &rl) };
        }
    }

    pub unsafe fn lock_pages(ptr: *mut u8, len: usize) -> usize {
        let mut off = 0usize;
        while off < len {
            let chunk = (len - off).min(super::LOCK_CHUNK);
            if unsafe { mlock(ptr.add(off).cast(), chunk) } != 0 {
                try_raise_memlock();
                if unsafe { mlock(ptr.add(off).cast(), chunk) } != 0 {
                    return off;
                }
            }
            off += chunk;
        }
        off
    }

    pub unsafe fn unlock_pages(ptr: *mut u8, locked_len: usize) {
        if locked_len > 0 { unsafe { munlock(ptr.cast(), locked_len) }; }
    }
}

/// Host byte buffer for parked conversation states: page-aligned buffers of >= 1 page are optionally page-locked in RAM
/// (`mlock` on Linux / `VirtualLock` on Windows, falling back silently to pageable heap if OS limits reject locking) so
/// background ZRAM/page-file reclaim does not force major faults on `unpark`.
pub struct LockedBytes {
    inner: LockedInner,
}

enum LockedInner {
    Heap(Vec<u8>),
    Aligned { ptr: std::ptr::NonNull<u8>, len: usize, cap: usize, locked_len: usize },
}

// SAFETY: `LockedBytes` uniquely owns its allocation and exposes immutable `&[u8]`; page lock operations are thread-safe.
unsafe impl Send for LockedBytes {}
unsafe impl Sync for LockedBytes {}

impl LockedBytes {
    pub fn from_vec(v: Vec<u8>) -> Self {
        if v.len() < PAGE_SIZE || !lock_parked_enabled() {
            return Self { inner: LockedInner::Heap(v) };
        }
        let len = v.len();
        let cap = len.next_multiple_of(PAGE_SIZE);
        // No RAM to spare: leave the bytes in the ordinary heap (no page-aligned copy, no failed lock attempt).
        let have_headroom = available_ram().is_none_or(|avail| avail > (cap as u64).saturating_add(LOCK_MIN_SPARAM));
        if !have_headroom {
            return Self { inner: LockedInner::Heap(v) };
        }
        let Ok(layout) = std::alloc::Layout::from_size_align(cap, PAGE_SIZE) else {
            return Self { inner: LockedInner::Heap(v) };
        };
        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw) else {
            return Self { inner: LockedInner::Heap(v) };
        };
        unsafe {
            std::ptr::copy_nonoverlapping(v.as_ptr(), ptr.as_ptr(), len);
            if cap > len {
                std::ptr::write_bytes(ptr.as_ptr().add(len), 0, cap - len);
            }
        }
        let locked_len = {
            #[cfg(windows)]
            unsafe { win_lock::lock_pages(ptr.as_ptr(), cap) }
            #[cfg(target_os = "linux")]
            unsafe { linux_lock::lock_pages(ptr.as_ptr(), cap) }
            #[cfg(not(any(windows, target_os = "linux")))]
            { 0 }
        };
        Self { inner: LockedInner::Aligned { ptr, len, cap, locked_len } }
    }

    pub fn len(&self) -> usize {
        match &self.inner {
            LockedInner::Heap(v) => v.len(),
            LockedInner::Aligned { len, .. } => *len,
        }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn locked_bytes(&self) -> usize {
        match &self.inner {
            LockedInner::Heap(_) => 0,
            LockedInner::Aligned { locked_len, .. } => *locked_len,
        }
    }
}

impl std::ops::Deref for LockedBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match &self.inner {
            LockedInner::Heap(v) => v,
            LockedInner::Aligned { ptr, len, .. } => unsafe { std::slice::from_raw_parts(ptr.as_ptr(), *len) },
        }
    }
}

impl Clone for LockedBytes {
    fn clone(&self) -> Self { Self::from_vec(self.to_vec()) }
}

impl Drop for LockedBytes {
    fn drop(&mut self) {
        if let LockedInner::Aligned { ptr, cap, locked_len, .. } = self.inner {
            if locked_len > 0 {
                #[cfg(windows)]
                unsafe { win_lock::unlock_pages(ptr.as_ptr(), locked_len) };
                #[cfg(target_os = "linux")]
                unsafe { linux_lock::unlock_pages(ptr.as_ptr(), locked_len) };
            }
            if let Ok(layout) = std::alloc::Layout::from_size_align(cap, PAGE_SIZE) {
                unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) { assert!(t <= c); }
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }

    #[test]
    fn working_set_ledger_grows_and_releases_cleanly() {
        let mut l = WorkingSetLedger::new(64 << 20);
        assert!(l.hold(32 << 20).is_some());
        assert_eq!(l.applied_min, 96 << 20);
        assert!(l.release(16 << 20).is_none()); // within 512 MiB slack
        assert!(l.release(16 << 20).is_some()); // held == 0 -> restores base_min
        assert_eq!(l.applied_min, 64 << 20);
        assert!(l.hold(600 << 20).is_some());
        assert!(l.release(550 << 20).is_some()); // > SLACK drop trims applied_min
        assert_eq!(l.applied_min, 114 << 20);
    }

    #[test]
    fn locked_bytes_preserves_small_and_page_aligned_payloads() {
        let small = LockedBytes::from_vec(vec![7u8; 512]);
        assert_eq!(&*small, &[7u8; 512]);
        let payload: Vec<u8> = (0..12345).map(|i| (i * 19 % 251) as u8).collect();
        let big = LockedBytes::from_vec(payload.clone());
        assert_eq!(&*big, payload.as_slice());
        assert_eq!(&*big.clone(), payload.as_slice());
    }
    #[test]
    fn parses_psi_memory_and_halves_budget_under_pressure() {
        let txt = "some avg10=12.34 avg60=0.45 avg300=0.00 total=123456\nfull avg10=1.00 avg60=0.20 avg300=0.00 total=42\n";
        let p = super::parse_pressure(txt).unwrap();
        assert!((p.some.avg10 - 12.34).abs() < 1e-4);
        assert_eq!(p.some.total_us, 123456);
        assert!((p.full.unwrap().avg10 - 1.0).abs() < 1e-4);
        assert_eq!(super::effective_parked_budget(1000, false), 1000);
        assert_eq!(super::effective_parked_budget(1000, true), 500);
        assert!(super::parse_pressure("some avg10=x").is_none());
    }

    #[test]
    fn bounded_trim_retry_recovers_after_transient_lock_failure() {
        let mut tries = 0usize;
        let mut trims = 0usize;
        assert!(super::retry_lock_with_trim(2, || { tries += 1; tries >= 3 }, || { trims += 1; }));
        assert_eq!((tries, trims), (3, 2));
        let mut fail_tries = 0usize;
        let mut fail_trims = 0usize;
        assert!(!super::retry_lock_with_trim(2, || { fail_tries += 1; false }, || { fail_trims += 1; }));
        assert_eq!((fail_tries, fail_trims), (3, 2));
    }

}
