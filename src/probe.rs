//! Machine probes for tuning and the storage link: CPU/memory facts, and a volume read curve (throughput by request
//! size and queue depth). Results are stored under the cache directory keyed by a stable machine fingerprint, so a
//! later `serve`/`calibrate` can plan I/O depth without repeating the measurement. The volume curve follows the
//! Magnitude `probe_volume` idea (every point and the derived knee); it reads with plain positional reads here.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const SCHEMA: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CpuInfo {
    pub brand: String,
    pub arch: String,
    pub logical: usize,
    pub avx2: bool,
    pub f16c: bool,
    pub avx512f: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReadPoint {
    pub bytes: usize,
    pub depth: usize,
    pub gb_per_s: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct VolumeProbe {
    pub path: String,
    pub size_bytes: u64,
    pub points: Vec<ReadPoint>,
    /// Request size with the best single-stream throughput (the link's preferred piece).
    pub preferred_bytes: usize,
    /// Queue depth with the best aggregate throughput at `preferred_bytes`.
    pub due_depth: usize,
    /// `preferred_bytes * due_depth`: the bytes in flight the link keeps busy before read-ahead stops.
    pub knee_bytes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProbeReport {
    pub schema: u32,
    pub created_unix: u64,
    pub fingerprint: String,
    pub cpu: CpuInfo,
    pub memory_total_bytes: u64,
    #[serde(default)]
    pub gpu: Option<String>,
    #[serde(default)]
    pub volume: Option<VolumeProbe>,
}

fn cpu_brand_and_flags() -> (String, Option<String>) {
    let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") else { return (String::new(), None) };
    let brand = text.lines().find_map(|l| l.strip_prefix("model name")).and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string()).unwrap_or_default();
    let flags = text.lines().find_map(|l| l.strip_prefix("flags")).and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string());
    (brand, flags)
}

fn memory_total_bytes() -> u64 {
    crate::memory::total_ram().unwrap_or(0)
}

pub fn cpu_info() -> CpuInfo {
    let (brand, flags) = cpu_brand_and_flags();
    let has = |name: &str| flags.as_deref().is_some_and(|f| f.split_whitespace().any(|x| x == name));
    #[cfg(target_arch = "x86_64")]
    let (avx2, f16c, avx512f) = (
        cfg!(target_feature = "avx2") || std::is_x86_feature_detected!("avx2") || has("avx2"),
        cfg!(target_feature = "f16c") || std::is_x86_feature_detected!("f16c") || has("f16c"),
        cfg!(target_feature = "avx512f") || std::is_x86_feature_detected!("avx512f") || has("avx512f"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (avx2, f16c, avx512f) = (
        cfg!(target_feature = "avx2") || has("avx2"),
        cfg!(target_feature = "f16c") || has("f16c"),
        cfg!(target_feature = "avx512f") || has("avx512f"),
    );
    CpuInfo {
        brand: if brand.is_empty() { std::env::consts::ARCH.to_string() } else { brand },
        arch: std::env::consts::ARCH.to_string(),
        logical: std::thread::available_parallelism().map_or(1, |n| n.get()),
        avx2,
        f16c,
        avx512f,
    }
}

pub fn fnv1a64(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn fingerprint(cpu: &CpuInfo, gpu: Option<&str>) -> String {
    format!("{}|{}|{}|{}|{}", cpu.brand, cpu.arch, cpu.logical, env!("CARGO_PKG_VERSION"), gpu.unwrap_or("-"))
}

/// Stable tuning key: CPU brand/ISA/thread count + GPU label, without the crate version, so rebuilding the binary
/// keeps stored calibration results (as Magnitude keys tuning by device and driver, not by build).
pub fn machine_id(gpu: Option<&str>) -> String {
    let c = cpu_info();
    format!("{}|{}|{}|avx2={}|f16c={}|avx512f={}|{}", c.brand, c.arch, c.logical,
        u8::from(c.avx2), u8::from(c.f16c), u8::from(c.avx512f), gpu.unwrap_or("-"))
}

/// Where a probe result for `fingerprint` lives: `<cache>/probe/<fnv1a64>.json`.
pub fn report_path(fingerprint: &str) -> PathBuf {
    crate::expert_cache::cache_dir().join("probe").join(format!("{:016x}.json", fnv1a64(fingerprint)))
}

pub fn read_report(path: &Path) -> Result<Option<ProbeReport>> {
    match std::fs::read(path) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b).with_context(|| format!("parsing {}", path.display()))?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

pub fn write_report(path: &Path, r: &ProbeReport) -> Result<()> {
    if let Some(parent) = path.parent() { std::fs::create_dir_all(parent)?; }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, serde_json::to_vec_pretty(r)?)?;
    // On Windows `rename` fails with AlreadyExists when replacing an existing report file.
    #[cfg(windows)]
    if path.exists() { let _ = std::fs::remove_file(path); }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Read `len` bytes at `start` in pieces of `chunk`; returns bytes read.
/// On Linux prefers `O_DIRECT` with a 4 KiB-aligned buffer (falling back to `fadvise(DONTNEED)` on tmpfs/FUSE) so the
/// benchmark measures the storage volume rather than the RAM page cache.
fn read_pieces(path: &Path, start: u64, len: u64, chunk: usize) -> Result<u64> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        const P: usize = 4096;
        const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 }
            else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) { 0o400000 } else { 0o40000 };
        let aligned_len = (len & !(P as u64 - 1)) as usize;
        let aligned_chunk = (chunk & !(P - 1)).max(P);
        if start % P as u64 == 0 && aligned_len > 0 {
            if let Ok(df) = std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
                let mut raw = vec![0u8; aligned_chunk + P];
                let off = raw.as_ptr().align_offset(P);
                let buf = &mut raw[off..off + aligned_chunk];
                let mut done = 0usize;
                let mut ok = true;
                while done < aligned_len {
                    let want = (aligned_len - done).min(aligned_chunk);
                    match df.read_at(&mut buf[..want], start + done as u64) {
                        Ok(0) => { ok = false; break; }
                        Ok(k) => done += k,
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => { ok = false; break; }
                    }
                }
                if ok { return Ok(done as u64); }
            }
        }
        let mut f = std::fs::File::open(path)?;
        unsafe {
            unsafe extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }
            posix_fadvise(f.as_raw_fd(), start as i64, len as i64, 4);
        }
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; chunk];
        let mut done = 0u64;
        while done < len {
            let want = ((len - done) as usize).min(chunk);
            f.read_exact(&mut buf[..want])?;
            done += want as u64;
        }
        return Ok(done);
    }
    #[cfg(not(target_os = "linux"))]
    {
        let mut f = std::fs::File::open(path)?;
        f.seek(SeekFrom::Start(start))?;
        let mut buf = vec![0u8; chunk];
        let mut done = 0u64;
        while done < len {
            let want = ((len - done) as usize).min(chunk);
            f.read_exact(&mut buf[..want])?;
            done += want as u64;
        }
        Ok(done)
    }
}

/// Sequential throughput (GB/s) for one request size at one queue depth over `region` bytes of `path`.
pub fn measure_point(path: &Path, region: u64, chunk: usize, depth: usize) -> Result<f64> {
    let depth = depth.max(1);
    let per = (region / depth as u64) & !4095u64;
    let per = if per == 0 { region / depth as u64 } else { per };
    let t0 = Instant::now();
    std::thread::scope(|s| -> Result<()> {
        let mut hs = Vec::new();
        for w in 0..depth {
            let start = w as u64 * per;
            hs.push(s.spawn(move || read_pieces(path, start, per, chunk)));
        }
        for h in hs { h.join().map_err(|_| anyhow::anyhow!("probe reader panicked"))??; }
        Ok(())
    })?;
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    let bytes = per * depth as u64;
    Ok(bytes as f64 / 1e9 / secs)
}

/// Derive the link's preferred piece, due depth and knee from measured points.
/// The latest stored volume probe covering `path`'s directory, if any (used by direct readers to size requests).
pub fn cached_volume_for(path: &Path) -> Option<VolumeProbe> {
    let dir = if path.is_file() { path.parent()? } else { path };
    let want = std::fs::canonicalize(dir).ok().unwrap_or_else(|| dir.to_path_buf());
    let store = crate::expert_cache::cache_dir().join("probe");
    let rd = std::fs::read_dir(store).ok()?;
    let mut best: Option<(u64, VolumeProbe)> = None;
    for e in rd.flatten() {
        let Ok(b) = std::fs::read(e.path()) else { continue };
        let Ok(r) = serde_json::from_slice::<ProbeReport>(&b) else { continue };
        let Some(v) = r.volume else { continue };
        let same = std::fs::canonicalize(&v.path).ok().is_some_and(|p| p == want);
        if same && best.as_ref().is_none_or(|(t, _)| r.created_unix > *t) { best = Some((r.created_unix, v)); }
    }
    best.map(|(_, v)| v)
}

pub fn derive_link(points: &[ReadPoint]) -> (usize, usize, usize) {
    let mut best = (0usize, 0.0f64);
    for p in points {
        if p.gb_per_s > best.1 { best = (p.bytes, p.gb_per_s); }
    }
    let preferred = if best.0 == 0 { 1 << 20 } else { best.0 };
    let mut depth = (1usize, 0.0f64);
    for p in points.iter().filter(|p| p.bytes == preferred) {
        if p.gb_per_s > depth.1 { depth = (p.depth, p.gb_per_s); }
    }
    let due_depth = depth.0.max(1);
    (preferred, due_depth, preferred * due_depth)
}

/// Probe a filesystem volume at `dir` by writing a `size_bytes` test file, reading it at several request sizes and
/// queue depths, then removing it. The file is filled with data (not sparse) so holes do not fake the rate.
pub fn probe_volume(dir: &Path, size_bytes: u64) -> Result<VolumeProbe> {
    let size_bytes = size_bytes.max(1 << 20);
    let dir = if dir.is_file() { dir.parent().unwrap_or(Path::new(".")) } else { dir };
    let file = dir.join(format!(".strata-probe-{}-{}.bin", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos())));
    let result = (|| -> Result<VolumeProbe> {
        {
            use std::io::Write;
            let f = std::fs::File::create(&file)?;
            let mut w = std::io::BufWriter::new(f);
            let block = vec![0xA5u8; 1 << 20];
            let mut left = size_bytes;
            while left > 0 {
                let n = (left as usize).min(block.len());
                w.write_all(&block[..n])?;
                left -= n as u64;
            }
            w.flush()?;
            let f = w.into_inner()?;
            let _ = f.sync_data();
            #[cfg(target_os = "linux")]
            unsafe {
                use std::os::fd::AsRawFd;
                unsafe extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }
                posix_fadvise(f.as_raw_fd(), 0, size_bytes as i64, 4);
            }
        }
        let region = (size_bytes / 2).max(1 << 20);
        let mut points = Vec::new();
        let mut sizes: Vec<usize> = [64 << 10, 256 << 10, 1 << 20, 4 << 20].into_iter()
            .filter(|&b| (b as u64) <= region).collect();
        if sizes.is_empty() { sizes.push(64 << 10); }
        for &bytes in &sizes {
            let rate = measure_point(&file, region, bytes, 1)?;
            points.push(ReadPoint { bytes, depth: 1, gb_per_s: rate });
        }
        let preferred = points.iter().max_by(|a, b| a.gb_per_s.total_cmp(&b.gb_per_s)).map_or(1 << 20, |p| p.bytes);
        let max_depth = std::thread::available_parallelism().map_or(1, |n| n.get()).min(4);
        for depth in 2..=max_depth {
            if region / depth as u64 >= 64 << 10 {
                let rate = measure_point(&file, region, preferred, depth)?;
                points.push(ReadPoint { bytes: preferred, depth, gb_per_s: rate });
            }
        }
        let (preferred_bytes, due_depth, knee_bytes) = derive_link(&points);
        Ok(VolumeProbe { path: dir.display().to_string(), size_bytes, points, preferred_bytes, due_depth, knee_bytes })
    })();
    let _ = std::fs::remove_file(&file);
    result
}

pub fn run_report(dir: &Path, size_bytes: u64, gpu: Option<&str>, with_volume: bool) -> Result<ProbeReport> {
    let cpu = cpu_info();
    let fp = fingerprint(&cpu, gpu);
    let volume = if with_volume { Some(probe_volume(dir, size_bytes)?) } else { None };
    Ok(ProbeReport {
        schema: SCHEMA,
        created_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
        fingerprint: fp,
        cpu,
        memory_total_bytes: memory_total_bytes(),
        gpu: gpu.map(str::to_string),
        volume,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_link_picks_best_size_and_depth() {
        let pts = vec![
            ReadPoint { bytes: 65_536, depth: 1, gb_per_s: 1.0 },
            ReadPoint { bytes: 1 << 20, depth: 1, gb_per_s: 2.0 },
            ReadPoint { bytes: 1 << 20, depth: 2, gb_per_s: 3.5 },
            ReadPoint { bytes: 1 << 20, depth: 4, gb_per_s: 2.2 },
        ];
        assert_eq!(derive_link(&pts), (1 << 20, 2, 2 << 20));
    }

    #[test]
    fn report_roundtrips_and_fingerprint_is_stable() {
        let cpu = CpuInfo { brand: "test-cpu".into(), arch: "x86_64".into(), logical: 8, avx2: true, f16c: true, avx512f: false };
        let fp = fingerprint(&cpu, Some("CMP 50HX"));
        assert_eq!(fp, fingerprint(&cpu, Some("CMP 50HX")));
        assert_ne!(fp, fingerprint(&cpu, None));
        let dir = std::env::temp_dir().join(format!("strata-probe-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{:016x}.json", fnv1a64(&fp)));
        let r = ProbeReport {
            schema: SCHEMA, created_unix: 1, fingerprint: fp, cpu, memory_total_bytes: 1 << 30,
            gpu: Some("CMP 50HX".into()),
            volume: Some(VolumeProbe { path: "/tmp".into(), size_bytes: 1 << 20, points: vec![],
                preferred_bytes: 1 << 20, due_depth: 1, knee_bytes: 1 << 20 }),
        };
        write_report(&path, &r).unwrap();
        // Second write must overwrite cleanly on Windows too.
        write_report(&path, &r).unwrap();
        assert_eq!(read_report(&path).unwrap(), Some(r));
        assert!(memory_total_bytes() > 0, "total RAM must be detected on all supported OSes");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
