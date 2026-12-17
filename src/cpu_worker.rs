//! CPU side of the expert split, without per-layer stream syncs. For each MoE layer the GPU writes routing ids,
//! weights, cache slots and (when some expert missed) the normed activation into host-mapped pinned memory, then
//! raises the layer's request flag (on CUDA a layer with no miss raises only its skip flag). This worker spins on the
//! flag, computes the missed experts with `cpu_moe`, writes their weighted sum back and raises the done flag, which the
//! GPU combine kernel waits on only if the layer missed.

use crate::model::Model;
use crate::backend::{Backend, Buf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Word offsets inside one layer's mailbox. Flags sit on separate cache lines.
pub const REQ: usize = 0;
/// Tokens in the request (1 for decode, up to `TMAX` for a multi-token verify).
pub const NTOK: usize = 1;
/// Raised instead of REQ, with no data, when no expert of the layer missed (CUDA only; Vulkan raises REQ).
pub const SKIP: usize = 2;
/// Vulkan: the combine's verdict on its wait (0 open, 1 the worker answered, 2 gave up; see mb_wait.glsl).
pub const VERDICT: usize = 8;
pub const DONE: usize = 16;
pub const IDS: usize = 32;

/// Most tokens one request may carry (1 current + up to 16 speculative draft tokens).
pub const TMAX: usize = 17;

/// `--tail-skip R`, 0 = off: a CPU expert that every token of a request ranks at R or lower is neither read nor
/// computed, and its weight is dropped (the other weights are not rescaled), as PolyStrata's route tail skip. Experts
/// in VRAM always run. Process-wide, like `crate::ctx_limit`: set before the model loads.
static TAIL_SKIP: AtomicUsize = AtomicUsize::new(0);
/// Set when the expert pool is pinned one thread per core: `on_pool` must then avoid `rayon::broadcast`,
/// which waits for every pinned thread (a preempted worker would stall the whole layer).
pub(crate) static PINNED: AtomicBool = AtomicBool::new(false);
/// `--tail-renorm` (`STRATA_TAIL_RENORM=1`): rescale surviving experts' weights per token when `--tail-skip`
/// or `BMASS` drops CPU picks so pre-scale routing weight mass stays constant.
static TAIL_RENORM: AtomicBool = AtomicBool::new(false);
/// CPU expert picks the workers saw while `--tail-skip` was on, and how many of them they dropped.
static TAIL_PICKS: AtomicU64 = AtomicU64::new(0);
static TAIL_DROPPED: AtomicU64 = AtomicU64::new(0);

pub fn set_tail_skip(rank: usize) { TAIL_SKIP.store(rank, Ordering::Relaxed); }

pub fn tail_skip_rank() -> usize { TAIL_SKIP.load(Ordering::Relaxed) }

pub fn set_tail_renorm(on: bool) { TAIL_RENORM.store(on, Ordering::Relaxed); }

pub fn tail_renorm_enabled() -> bool { TAIL_RENORM.load(Ordering::Relaxed) }

/// Per-token weight multipliers when `--tail-renorm` is active (`1.0` when nothing was dropped or nothing kept).
pub fn tail_renorm_scales_into(v: &[u32], kt: usize, k: usize, keep: &[bool], out: &mut [f32]) {
    if k == 0 { return; }
    let nt = (kt / k).min(out.len());
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    for (t, dst) in out[..nt].iter_mut().enumerate() {
        let (mut total, mut kept, mut dropped) = (0.0f32, 0.0f32, false);
        for j in t * k..(t + 1) * k {
            let wj = w(j);
            total += wj;
            if !cpu(j) || keep[j] { kept += wj; } else { dropped = true; }
        }
        *dst = if dropped && kept > 0.0 && total > 0.0 { total / kept } else { 1.0 };
    }
}

pub fn tail_renorm_scales(v: &[u32], kt: usize, k: usize, keep: &[bool]) -> Vec<f32> {
    if k == 0 { return vec![]; }
    let mut out = vec![1.0f32; kt / k];
    tail_renorm_scales_into(v, kt, k, keep, &mut out);
    out
}

/// Which picks of a request run. `v` is a mailbox's ids, weight bits and slots, `kt` words each, for tokens of `k`
/// picks (token t at t * k); slot -1 is an expert on the CPU (-2: the GPU reads it from host memory). A CPU pick is
/// dropped when its expert's best rank over the request's tokens is `rank` or lower (0-based within the token, by
/// weight, ties by position): in a verify window an expert one token needs runs for all of them. GPU picks, and every
/// pick at `rank` 0, are kept.
pub fn tail_keep_into(v: &[u32], kt: usize, k: usize, rank: usize, keep: &mut Vec<bool>) {
    keep.clear();
    keep.resize(kt, true);
    if rank == 0 || k == 0 { return; }
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let rank_of = |j: usize| { let t0 = j / k * k; (t0..t0 + k).filter(|&i| w(i) > w(j) || (w(i) == w(j) && i < j)).count() };
    // `kt = k * nt` is small (typical <= 8*16 = 128), so an inline `(expert_id, best_rank)` scan avoids HashMap allocs.
    let mut best_stack = [(0u32, usize::MAX); 256];
    let mut n_best = 0usize;
    let mut overflow: Option<Vec<(u32, usize)>> = None;
    for j in 0..kt {
        if !cpu(j) { continue; }
        let id = v[j];
        let r = rank_of(j);
        if let Some(ov) = overflow.as_mut() {
            if let Some(entry) = ov.iter_mut().find(|(e, _)| *e == id) { entry.1 = entry.1.min(r); }
            else { ov.push((id, r)); }
        } else if let Some(entry) = best_stack[..n_best].iter_mut().find(|(e, _)| *e == id) {
            entry.1 = entry.1.min(r);
        } else if n_best < best_stack.len() {
            best_stack[n_best] = (id, r);
            n_best += 1;
        } else {
            let mut ov = best_stack.to_vec();
            ov.push((id, r));
            overflow = Some(ov);
        }
    }
    let slice: &[(u32, usize)] = match overflow.as_deref() { Some(ov) => ov, None => &best_stack[..n_best] };
    for j in 0..kt {
        if !cpu(j) { continue; }
        let id = v[j];
        let br = slice.iter().find(|&&(e, _)| e == id).map_or(0, |&(_, r)| r);
        keep[j] = br < rank;
    }
}

pub fn tail_keep(v: &[u32], kt: usize, k: usize, rank: usize) -> Vec<bool> {
    let mut keep = Vec::with_capacity(kt);
    tail_keep_into(v, kt, k, rank, &mut keep);
    keep
}

/// Cached BMASS flag (`STRATA_MOE_BMASS`): `1` = on, `0` = off, unset = follow `TAIL_SKIP > 0`.
static BMASS_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
static BMASS_TAU: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
static BMASS_MINK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
/// MoE-Spec (2026): hard cap on extra unique CPU experts per inner layer during speculative verification (`t >= 1`),
/// on top of anchor token `t == 0`'s CPU experts which are always preserved 100%. `0` (default) disables the cap.
static MOE_SPEC_BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
/// `--parallel` shares one step's expert picks across slots, so speculative BMASS/MoE-Spec pruning is not allowed there
/// (set from main when the server resolves its slot count).
static BMASS_ALLOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn moe_spec_budget() -> usize {
    *MOE_SPEC_BUDGET.get_or_init(|| {
        std::env::var("STRATA_MOE_SPEC_BUDGET")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
    })
}

/// MoE-Spec expert budgeting for speculative verification (`nt = kt / k >= 2`):
/// preserves every CPU pick of anchor token `t == 0` (and any `t >= 1` pick sharing those same experts at zero extra
/// DRAM read cost), then caps the remaining distinct `t >= 1` CPU experts to the top `budget` by survival-weighted
/// routing mass `sum(0.85^t * w)`. Zero heap allocations for up to 256 unique experts.
pub fn moe_spec_budget_apply(v: &[u32], kt: usize, k: usize, budget: usize, keep: &mut [bool]) {
    if budget == 0 || k == 0 || kt <= k { return; }
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    // Collect distinct CPU experts already paid for by anchor token `t == 0`.
    let mut anchor_stack = [0u32; 64];
    let mut n_anchor = 0usize;
    let mut anchor_ov: Option<Vec<u32>> = None;
    for j in 0..k {
        if !cpu(j) || !keep[j] { continue; }
        let id = v[j];
        if let Some(ov) = anchor_ov.as_mut() {
            if !ov.contains(&id) { ov.push(id); }
        } else if !anchor_stack[..n_anchor].contains(&id) {
            if n_anchor < anchor_stack.len() { anchor_stack[n_anchor] = id; n_anchor += 1; }
            else { let mut ov = anchor_stack.to_vec(); ov.push(id); anchor_ov = Some(ov); }
        }
    }
    let anchor_ids: &[u32] = match anchor_ov.as_deref() { Some(ov) => ov, None => &anchor_stack[..n_anchor] };
    // Aggregate survival-weighted mass for extra distinct CPU experts requested by speculative tokens `t >= 1`.
    let mut extra_stack = [(0u32, 0.0f32); 256];
    let mut n_extra = 0usize;
    let mut extra_ov: Option<Vec<(u32, f32)>> = None;
    let mut pow_t = 0.85f32;
    let mut cur_t = 1usize;
    for j in k..kt {
        if !cpu(j) || !keep[j] { continue; }
        let id = v[j];
        if anchor_ids.contains(&id) { continue; }
        let t = j / k;
        while cur_t < t { pow_t *= 0.85f32; cur_t += 1; }
        let mass = pow_t * w(j);
        if let Some(ov) = extra_ov.as_mut() {
            if let Some(e) = ov.iter_mut().find(|x| x.0 == id) { e.1 += mass; }
            else { ov.push((id, mass)); }
        } else if let Some(e) = extra_stack[..n_extra].iter_mut().find(|x| x.0 == id) {
            e.1 += mass;
        } else if n_extra < extra_stack.len() {
            extra_stack[n_extra] = (id, mass);
            n_extra += 1;
        } else {
            let mut ov = extra_stack.to_vec();
            ov.push((id, mass));
            extra_ov = Some(ov);
        }
    }
    let total_extra = extra_ov.as_ref().map_or(n_extra, Vec::len);
    if total_extra <= budget { return; }
    let extra_slice: &mut [(u32, f32)] = match extra_ov.as_deref_mut() {
        Some(ov) => ov,
        None => &mut extra_stack[..n_extra],
    };
    extra_slice.select_nth_unstable_by(budget - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let kept_extra = &extra_slice[..budget];
    for j in k..kt {
        if !cpu(j) || !keep[j] { continue; }
        let id = v[j];
        if anchor_ids.contains(&id) { continue; }
        if !kept_extra.iter().any(|&(e, _)| e == id) {
            keep[j] = false;
        }
    }
}

/// Enable or disable BMASS independent of `STRATA_MOE_BMASS` (false under `--parallel`).
pub fn set_bmass_allowed(on: bool) { BMASS_ALLOWED.store(on, std::sync::atomic::Ordering::Relaxed); }

fn bmass_enabled(rank: usize) -> bool {
    if !BMASS_ALLOWED.load(std::sync::atomic::Ordering::Relaxed) { return false; }
    let env = *BMASS_ENV.get_or_init(|| std::env::var("STRATA_MOE_BMASS").ok().map(|v| v != "0"));
    env.unwrap_or(rank > 0)
}

/// Veltra `MOE_BMASS` for multi-token speculative verification (`nt = kt / k >= 2`):
/// always keeps the anchor token (`t == 0`), boundary MoE layers, GPU/host-share picks (`slot != -1`),
/// experts shared across `>= 2` picks, top `min_k` picks per token, and picks whose survival-weighted
/// mass `sum(0.85^t * w) >= tau`. Drops only low-mass `t >= 1` CPU-missed singletons.
pub fn bmass_keep_into(v: &[u32], kt: usize, k: usize, min_k: usize, tau: f32, keep: &mut Vec<bool>) {
    keep.clear();
    keep.resize(kt, true);
    if k == 0 || kt <= k { return; }
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let rank_of = |j: usize| {
        let t0 = j / k * k;
        (t0..t0 + k).filter(|&i| w(i) > w(j) || (w(i) == w(j) && i < j)).count()
    };
    let mut stats_stack = [(0u32, 0u16, 0.0f32); 256];
    let mut n_stats = 0usize;
    let mut overflow: Option<Vec<(u32, u16, f32)>> = None;
    let mut pow_t = 1.0f32;
    let mut cur_t = 0usize;
    for j in 0..kt {
        let t = j / k;
        while cur_t < t { pow_t *= 0.85f32; cur_t += 1; }
        let mass = pow_t * w(j);
        let id = v[j];
        if let Some(ov) = overflow.as_mut() {
            if let Some(e) = ov.iter_mut().find(|x| x.0 == id) { e.1 = e.1.saturating_add(1); e.2 += mass; }
            else { ov.push((id, 1, mass)); }
        } else if let Some(e) = stats_stack[..n_stats].iter_mut().find(|x| x.0 == id) {
            e.1 = e.1.saturating_add(1);
            e.2 += mass;
        } else if n_stats < stats_stack.len() {
            stats_stack[n_stats] = (id, 1, mass);
            n_stats += 1;
        } else {
            let mut ov = stats_stack.to_vec();
            ov.push((id, 1, mass));
            overflow = Some(ov);
        }
    }
    let slice: &[(u32, u16, f32)] = match overflow.as_deref() { Some(ov) => ov, None => &stats_stack[..n_stats] };
    for j in k..kt {
        if !cpu(j) { continue; }
        let id = v[j];
        let (cnt, mass) = slice.iter().find(|&&(e, _, _)| e == id).map_or((0, 0.0), |&(_, c, m)| (c, m));
        if cnt < 2 && mass < tau && rank_of(j) >= min_k {
            keep[j] = false;
        }
    }
}

pub fn bmass_keep(v: &[u32], kt: usize, k: usize, min_k: usize, tau: f32) -> Vec<bool> {
    let mut keep = Vec::with_capacity(kt);
    bmass_keep_into(v, kt, k, min_k, tau, &mut keep);
    keep
}

/// Which picks of the current request run, choosing BMASS on speculative inner layers when enabled
/// (`STRATA_MOE_BMASS=1` or `--tail-skip > 0`), applying `STRATA_MOE_SPEC_BUDGET` if set, and `tail_keep` otherwise.
pub(crate) fn tail_select_layer_into(v: &[u32], kt: usize, k: usize, inner_layer: bool, keep: &mut Vec<bool>) {
    let rank = TAIL_SKIP.load(Ordering::Relaxed);
    let nt = if k > 0 { kt / k } else { 0 };
    let spec_ok = inner_layer && nt >= 2 && BMASS_ALLOWED.load(std::sync::atomic::Ordering::Relaxed);
    let use_bmass = spec_ok && bmass_enabled(rank);
    if use_bmass {
        let tau = *BMASS_TAU.get_or_init(|| std::env::var("STRATA_BMASS_TAU").ok().and_then(|s| s.parse().ok()).unwrap_or(0.20));
        let min_k = BMASS_MINK
            .get_or_init(|| std::env::var("STRATA_BMASS_MINK").ok().and_then(|s| s.parse().ok()))
            .unwrap_or_else(|| rank.max(4))
            .min(k);
        bmass_keep_into(v, kt, k, min_k, tau, keep);
    } else {
        tail_keep_into(v, kt, k, rank, keep);
    }
    let budget = if spec_ok { moe_spec_budget() } else { 0 };
    if budget > 0 {
        moe_spec_budget_apply(v, kt, k, budget, keep);
    }
    if rank > 0 || use_bmass || budget > 0 {
        let cpu = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1);
        let (picks, dropped) = cpu.fold((0, 0), |(p, d), j| (p + 1, d + u64::from(!keep[j])));
        TAIL_PICKS.fetch_add(picks, Ordering::Relaxed);
        TAIL_DROPPED.fetch_add(dropped, Ordering::Relaxed);
    }
}

#[allow(dead_code)]
pub(crate) fn tail_select_layer(v: &[u32], kt: usize, k: usize, inner_layer: bool) -> Vec<bool> {
    let mut keep = Vec::with_capacity(kt);
    tail_select_layer_into(v, kt, k, inner_layer, &mut keep);
    keep
}

/// `tail_keep` with the rank in effect, counting the CPU picks it sees and drops.
#[allow(dead_code)]
pub(crate) fn tail_select(v: &[u32], kt: usize, k: usize) -> Vec<bool> {
    tail_select_layer(v, kt, k, true)
}

/// Token `t`'s CPU picks that run, as (expert, weight), and whether it had any CPU pick at all. A token whose CPU
/// picks were all dropped still needs its result written, as zeros: the combine adds it whenever a slot missed.
#[cfg(test)]
fn cpu_picks(v: &[u32], kt: usize, k: usize, t: usize, keep: &[bool]) -> (Vec<(usize, f32)>, bool) {
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let sel = (t * k..(t + 1) * k).filter(|&j| cpu(j) && keep[j]).map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))).collect();
    (sel, (t * k..(t + 1) * k).any(cpu))
}

/// The end-of-run line for `--tail-skip`, when it was on and the CPU had experts to run.
pub fn tail_skip_report() -> Option<String> {
    let (picks, dropped) = (TAIL_PICKS.load(Ordering::Relaxed), TAIL_DROPPED.load(Ordering::Relaxed));
    (picks > 0).then(|| format!("tail skip: {dropped} of {picks} CPU expert picks dropped ({:.1}%)", 100.0 * dropped as f64 / picks as f64))
}

/// Per layer: ids, weights and slots for up to TMAX tokens of `k` entries (token t at t * k; the three arrays are
/// each NTOK * k long), then TMAX activations of `n` floats at `h`, TMAX results at `y`, and TMAX renorm scales at `renorm`.
pub struct Mailbox { pub k: usize, pub n: usize, pub h: usize, pub y: usize, pub renorm: usize, pub stride: usize }

impl Mailbox {
    pub fn new(k: usize, n: usize) -> Mailbox {
        let h = (IDS + 3 * TMAX * k).next_multiple_of(16);
        let y = h + TMAX * n;
        let renorm = y + TMAX * n;
        Mailbox { k, n, h, y, renorm, stride: (renorm + TMAX).next_multiple_of(16) }
    }
}

pub struct CpuWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes (layer `il` at `dev + 4 * il * layout.stride`).
    pub dev: u64,
    pub layout: Mailbox,
    seq: u32,
    layers: Vec<usize>,
    tx: Option<mpsc::Sender<u32>>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl CpuWorker {
    /// Mailboxes cover layers up to the largest of `moe_layers`. Safety: `m` must outlive the worker (it is joined on drop).
    pub fn new(m: &Model, gpu: &dyn Backend, moe_layers: Vec<usize>) -> anyhow::Result<CpuWorker> {
        let c = &m.cfg;
        let layout = Mailbox::new(c.n_expert_used, c.n_embd);
        let len = layout.stride * moe_layers.iter().max().map_or(0, |&il| il + 1);
        let (mem, host) = gpu.host_mailbox(len)?;
        let (host, dev) = (host as usize, mem.addr());

        let (tx, rx) = mpsc::channel::<u32>();
        let (stop, busy_ns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (st, bn) = (stop.clone(), busy_ns.clone());
        let mp = m as *const Model as usize;
        let lay = Mailbox::new(c.n_expert_used, c.n_embd);
        let layers = moe_layers.clone();
        // STRATA_TEST_WORKER_DELAY=ms: answer some requests (layer and seq picked by a hash) that much later, as a
        // worker reading experts from a cold drive would (tests the combines that give up).
        let delay = std::env::var("STRATA_TEST_WORKER_DELAY").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis);
        // The loop runs on a thread of its own pool, so the expert passes start on it at once and it takes part
        // in them instead of sleeping until a woken pool finishes (~12 us less per layer).
        // --pin: one pool thread a physical core but the first, which the thread driving the GPU takes, and one
        // more pinned core for the coordinator thread (it joins pool.install, so it must not share a worker core).
        let mut threads = rayon::current_num_threads();
        let (cores, coord_cores) = if m.w.g.moe.pin {
            let budget = n_cores().saturating_sub(1).max(1);
            let want = threads.min(budget.saturating_sub(1)).max(1);
            match pin_cores(want + 1) {
                Some(v) if v.len() >= 2 => { let coord = v[v.len() - 1]; (Some(v[..v.len() - 1].to_vec()), Some(vec![coord])) }
                _ => (None, None),
            }
        } else { (None, None) };
        if let Some(c) = &cores { threads = c.len(); pin_host(); PINNED.store(true, Ordering::Relaxed); }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i| format!("strata-experts-{i}"))
            .start_handler(move |i| {
                crate::ops::enable_ftz_daz();
                if let Some(c) = cores.as_ref().and_then(|c| c.get(i)) { pin_to(*c) }
            })
            .build()?;
        let thread = std::thread::Builder::new().name("strata-cpu-experts".into()).spawn(move || {
            crate::ops::enable_ftz_daz();
            if let Some(c) = coord_cores.as_deref() { pin_coordinator(c); }
            pool.install(move || {
            let m = unsafe { &*(mp as *const Model) };
            // Missed experts not in the page cache are read from the drive: reading all of a layer's ahead keeps
            // the reads in flight together instead of one page fault at a time per compute thread.
            // Not when the model fits in RAM (the preload keeps it in the page cache): the thread's madvise calls then
            // only take CPU time from the expert threads, a core of the pinned pool (it inherits a pool thread's pin).
            let pre = (!crate::weights::fits_ram()).then(crate::weights::Prefetch::start);
            let fused_enabled = !m.w.g.moe.no_fused;
            let max_il = moe_layers.iter().copied().max().unwrap_or(0);
            let fused: Vec<bool> = (0..=max_il)
                .map(|il| fused_enabled && crate::cpu_moe::fused_experts_supported(m, il)).collect();
            let mut is_inner = vec![false; max_il + 1];
            if moe_layers.len() > 4 {
                for &il in &moe_layers[2..moe_layers.len() - 2] { is_inner[il] = true; }
            }
            let mut decode_scratch = crate::cpu_moe::DecodeExpertScratch::new();
            let mut verify_scratch = crate::cpu_moe::VerifyExpertScratch::new();
            let mut verify_hs: Vec<f32> = Vec::new();
            let mut verify_sels: Vec<Vec<(usize, f32)>> = Vec::new();
            let mut verify_rows: Vec<usize> = Vec::new();
            let mut verify_ys: Vec<f32> = Vec::new();
            let mut route_words = Vec::new();
            let mut keep = Vec::new();
            let mut renorm_scales = [1.0f32; TMAX];
            let mut selected = Vec::new();
            let mut hidden_words = vec![0; m.cfg.n_embd];
            let mut hidden = vec![0.0; m.cfg.n_embd];
            let w = |i: usize| host as *mut u32 as usize + 4 * i;
            // Every forward raises the first MoE layer first: a newer seq there means the GPU started the next token.
            let first = moe_layers.first().map_or(0, |&il| il * lay.stride);
            while let Ok(seq) = rx.recv() {
                for &il in &moe_layers {
                    let b = il * lay.stride;
                    let at = |o: usize| (w(b + o)) as *mut u32;
                    // Skip the layer on its skip flag, or on a newer seq on it or on the first MoE layer (the GPU
                    // already moved on to the next token, so it did not wait for this one). Waiting for the old seq
                    // would hang: a forward that failed after `begin` raised none of its layers.
                    let req = || unsafe { at(REQ).read_volatile() };
                    let skip = || unsafe {
                        let f = |o: usize| (w(first + o) as *mut u32).read_volatile();
                        skip_word(seq, at(SKIP).read_volatile(), f(REQ), f(SKIP))
                    };
                    let Some(r) = wait_req_hot(seq, req, skip, &st) else { return };
                    if r != seq { continue; }
                    // mfence: loads of write-combining memory (the Vulkan BAR mailbox) are weakly ordered, so an
                    // acquire fence (no instruction on x86) would not keep them after the REQ load.
                    fence(Ordering::SeqCst);
                    let t0 = Instant::now();
                    let rd = |o: usize| unsafe { at(o).read_volatile() };
                    let nt = (rd(NTOK) as usize).clamp(1, TMAX);
                    let (k, kt, n) = (lay.k, lay.k * nt, lay.n);
                    // Bulk streaming reads, as in `routing`: plain loads of the Vulkan BAR mailbox are each an
                    // uncached read (~130 us for one activation).
                    route_words.resize((3 * kt).next_multiple_of(4), 0);
                    unsafe { read_wc(at(IDS), &mut route_words) };
                    let v = &route_words;
                    tail_select_layer_into(v, kt, k, is_inner[il], &mut keep);
                    if tail_renorm_enabled() {
                        tail_renorm_scales_into(v, kt, k, &keep, &mut renorm_scales[..nt]);
                    } else {
                        renorm_scales[..nt].fill(1.0);
                    }
                    for (t, &sc) in renorm_scales[..nt].iter().enumerate() {
                        unsafe { at(lay.renorm + t).write_volatile(sc.to_bits()) };
                    }
                    // Slot -1: the CPU's (-2: the GPU reads it from host memory, the host share; >= 0: in VRAM).
                    if let Some(pre) = &pre {
                        let mut missed: Vec<_> = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1 && keep[j]).map(|j| v[j] as usize).collect();
                        missed.sort_unstable();
                        missed.dedup();
                        // Gate and up first: they are read first.
                        let rs: Vec<_> = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter()
                            .filter_map(|s| m.w.layer(il, s).ok())
                            .flat_map(|t| missed.iter().map(move |&e| { let d = t.expert(e, m.cfg.n_expert).data; (d.as_ptr() as usize, d.len()) }).collect::<Vec<_>>())
                            .collect();
                        // A verify of more than two tokens reads many experts: queueing all their reads before the
                        // compute threads fault on them reads a cold drive about twice as fast as racing them (the
                        // calls cost ~1 us per 128 KB when the pages are cached, too much for every decode token).
                        if nt > 2 { for (p, n) in rs { crate::weights::will_need(p, n) } } else if !rs.is_empty() { pre.send(rs) }
                    }
                    let zero = |t: usize| unsafe { std::ptr::write_bytes(at(lay.y + t * n) as *mut f32, 0, n) };
                    if nt > 1 {
                        // A verify batch: one pass over each missed expert's weights using reusable scratch buffers.
                        verify_hs.clear();
                        verify_rows.clear();
                        for (t, s) in verify_sels.iter_mut().enumerate() {
                            if t >= nt { break; }
                            s.clear();
                        }
                        if verify_sels.len() < nt { verify_sels.resize_with(nt, Vec::new); }
                        let mut active = 0usize;
                        for t in 0..nt {
                            let sel_dst = &mut verify_sels[active];
                            sel_dst.clear();
                            let mut any = false;
                            for j in t * k..(t + 1) * k {
                                if v[2 * kt + j] as i32 == -1 {
                                    any = true;
                                    if keep[j] { sel_dst.push((v[j] as usize, f32::from_bits(v[kt + j]))); }
                                }
                            }
                            if sel_dst.is_empty() {
                                if any { zero(t) }
                                continue;
                            }
                            unsafe { read_wc(at(lay.h + t * n), &mut hidden_words) };
                            let start = active * n;
                            verify_hs.resize(start + n, 0.0);
                            for (h, &word) in verify_hs[start..start + n].iter_mut().zip(&hidden_words) {
                                *h = f32::from_bits(word);
                            }
                            verify_rows.push(t);
                            active += 1;
                        }
                        if active > 0 {
                            verify_scratch.experts_multi_flat(m, il, &verify_hs[..active * n], active, &verify_sels[..active], &mut verify_ys);
                            for (i, &t) in verify_rows.iter().enumerate() {
                                unsafe { std::ptr::copy_nonoverlapping(verify_ys[i * n..].as_ptr(), at(lay.y + t * n) as *mut f32, n) };
                            }
                        }
                    } else {
                        selected.clear();
                        selected.extend((0..k).filter(|&j| v[2 * kt + j] as i32 == -1 && keep[j])
                            .map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))));
                        if selected.is_empty() {
                            // Every CPU pick dropped: the combine still adds the result.
                            if (0..k).any(|j| v[2 * kt + j] as i32 == -1) { zero(0) }
                        } else {
                            unsafe { read_wc(at(lay.h), &mut hidden_words) };
                            for (h, &word) in hidden.iter_mut().zip(&hidden_words) { *h = f32::from_bits(word); }
                            let owned;
                            let y = if fused[il] {
                                decode_scratch.run(m, il, &hidden, &selected)
                            } else {
                                owned = crate::cpu_moe::experts(m, il, &hidden, &selected);
                                &owned
                            };
                            unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y) as *mut f32, n) };
                        }
                    }
                    // SeqCst fences (mfence on x86) also order and flush write-combining stores (Vulkan maps the
                    // mailbox through the BAR): y before DONE, and DONE out now.
                    if let Some(d) = delay { if (seq as usize * 31 + il) % 17 == 0 { std::thread::sleep(d) } }
                    fence(Ordering::SeqCst);
                    unsafe { at(DONE).write_volatile(seq) };
                    fence(Ordering::SeqCst);
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);

                }
            }
            })
        })?;
        Ok(CpuWorker { _mem: mem, host, dev, layout, seq: 0, layers, tx: Some(tx), stop, busy_ns, thread: Some(thread) })
    }

    /// Start a new token: returns the sequence number the GPU must publish with.
    pub fn begin(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        let _ = self.tx.as_ref().unwrap().send(self.seq);
        self.seq
    }

    /// Routing of layer `il` from the last finished request, all its tokens: (expert id, routed weight, slot or -1).
    pub fn routing(&self, il: usize) -> Vec<(i32, f32, i32)> {
        let b = il * self.layout.stride;
        let rd = |o: usize| unsafe { (self.host as *const u32).add(b + o).read_volatile() };
        let k = self.layout.k * (rd(NTOK) as usize).clamp(1, TMAX);
        // One bulk read: on Vulkan the mailbox is BAR memory, where each host read is a slow uncached access.
        let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
        unsafe { read_wc((self.host as *const u32).add(b + IDS), &mut v) };
        (0..k).map(|j| (v[j] as i32, f32::from_bits(v[k + j]), v[2 * k + j] as i32)).collect()
    }

    /// Zero-alloc fast path of `routing`: fills `ids_out` with routed expert IDs and returns `(hits, misses)`.
    pub fn routing_tally(&self, il: usize, raw: &mut Vec<u32>, ids_out: &mut Vec<i32>) -> (usize, usize) {
        let b = il * self.layout.stride;
        let rd = |o: usize| unsafe { (self.host as *const u32).add(b + o).read_volatile() };
        let k = self.layout.k * (rd(NTOK) as usize).clamp(1, TMAX);
        let words = (3 * k).next_multiple_of(4);
        let mut stack_raw = [0u32; 128];
        let v: &mut [u32] = if words <= stack_raw.len() {
            &mut stack_raw[..words]
        } else {
            raw.resize(words, 0);
            &mut raw[..words]
        };
        unsafe { read_wc((self.host as *const u32).add(b + IDS), v) };
        ids_out.clear();
        ids_out.reserve(k);
        let mut misses = 0usize;
        for j in 0..k {
            ids_out.push(v[j] as i32);
            if (v[2 * k + j] as i32) < 0 { misses += 1; }
        }
        (k - misses, misses)
    }

    /// The first layer whose combine gave up waiting (verdict 2) in the last request: the layers before it ran.
    pub fn stalled_layer(&self) -> Option<usize> {
        self.layers.iter().copied().find(|&il| unsafe { (self.host as *const u32).add(il * self.layout.stride + VERDICT).read_volatile() } == 2)
    }

    /// Wait until the worker has answered layer `il` of the current request, then reopen the layer's verdict so its
    /// combine can run again.
    pub fn wait_done(&self, il: usize) -> anyhow::Result<()> {
        let at = |o: usize| unsafe { (self.host as *mut u32).add(il * self.layout.stride + o) };
        let mut spins = 0u32;
        while unsafe { at(DONE).read_volatile() } != self.seq {
            anyhow::ensure!(!self.thread.as_ref().is_some_and(|t| t.is_finished()), "the CPU expert worker stopped");
            if spins < 256 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        unsafe { at(VERDICT).write_volatile(0) };
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Total time the worker spent computing experts.
    pub fn busy(&self) -> Duration { Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

/// Wait for the GPU to raise `seq` in a layer's request word: returns the word then, or as soon as it or the skip
/// word holds a newer seq (the GPU moved on without asking); None on `stop`. Spins for 2 ms, then naps 50 us a
/// check, so a request the GPU never sends costs no core (#141).
#[cfg_attr(not(windows), allow(dead_code))]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[cfg(target_os = "linux")]
type CoreTarget = usize;
#[cfg(windows)]
type CoreTarget = GroupAffinity;
#[cfg(not(any(target_os = "linux", windows)))]
type CoreTarget = usize;

/// Parse physical core `GROUP_AFFINITY` records from Windows `GetLogicalProcessorInformationEx(RelationProcessorCore)`.
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_win_cores(buf: &[u8]) -> Vec<GroupAffinity> {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let ga_min = 32 + std::mem::size_of::<usize>() + 2;
    let mut out = Vec::new();
    let mut off = 0usize;
    while let (Some(rel_b), Some(sz_b)) = (buf.get(off..off + 4), buf.get(off + 4..off + 8)) {
        let rel = u32::from_ne_bytes(rel_b.try_into().unwrap());
        let size = u32::from_ne_bytes(sz_b.try_into().unwrap()) as usize;
        if size < 8 || off + size > buf.len() { break; }
        if rel == RELATION_PROCESSOR_CORE && size >= ga_min {
            let group_cnt = u16::from_ne_bytes(buf[off + 30..off + 32].try_into().unwrap());
            if group_cnt >= 1 {
                let m_off = off + 32;
                let g_off = m_off + std::mem::size_of::<usize>();
                let mask = usize::from_ne_bytes(buf[m_off..g_off].try_into().unwrap());
                let group = u16::from_ne_bytes(buf[g_off..g_off + 2].try_into().unwrap());
                if mask != 0 {
                    out.push(GroupAffinity { mask, group, reserved: [0; 3] });
                }
            }
        }
        off += size;
    }
    out.sort_by_key(|ga| (ga.group, ga.mask.trailing_zeros()));
    out
}

#[cfg(windows)]
fn win_cores() -> Vec<GroupAffinity> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
    }
    const RELATION_PROCESSOR_CORE: u32 = 0;
    let mut len = 0u32;
    unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
    if len == 0 { return Vec::new(); }
    let mut buf = vec![0u8; len as usize];
    if unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) } == 0 {
        return Vec::new();
    }
    parse_win_cores(&buf[..(len as usize).min(buf.len())])
}

#[cfg(target_os = "linux")]
fn n_cores() -> usize {
    pin_cores(1).map_or(0, |_| (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists()).filter(|&c| first_sibling(c) == Some(c)).count())
}

#[cfg(windows)]
fn n_cores() -> usize { win_cores().len() }

#[cfg(not(any(target_os = "linux", windows)))]
fn n_cores() -> usize { 0 }

#[cfg(target_os = "linux")]
fn first_sibling(cpu: usize) -> Option<usize> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).ok()?
        .trim().split([',', '-']).next()?.parse().ok()
}

/// One logical CPU on each physical core (the first of its SMT siblings) but the first core: `n` of them.
fn pin_cores(n: usize) -> Option<Vec<CoreTarget>> {
    #[cfg(target_os = "linux")]
    {
        let cores: Vec<usize> = (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists())
            .filter(|&c| first_sibling(c) == Some(c)).collect();
        return (cores.len() > n).then(|| cores[1..=n].to_vec());
    }
    #[cfg(windows)]
    {
        let cores = win_cores();
        return (cores.len() > n).then(|| {
            cores[1..=n].iter().map(|&ga| GroupAffinity {
                mask: 1usize << ga.mask.trailing_zeros(),
                group: ga.group,
                reserved: [0; 3],
            }).collect()
        });
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    { let _ = n; None }
}

#[cfg(target_os = "linux")]
fn set_affinity(cpus: &[usize]) {
    unsafe {
        unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
        let mut set = [0u64; 16];
        for &c in cpus { if c < 1024 { set[c / 64] |= 1 << (c % 64); } }
        sched_setaffinity(0, 128, set.as_ptr());
    }
}

#[cfg(windows)]
fn set_win_affinity(ga: GroupAffinity) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadGroupAffinity(thread: isize, ga: *const GroupAffinity, prev: *mut GroupAffinity) -> i32;
    }
    unsafe { SetThreadGroupAffinity(GetCurrentThread(), &ga, std::ptr::null_mut()); }
}

#[cfg(target_os = "linux")]
fn set_low_timer_slack() {
    unsafe extern "C" { fn prctl(op: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32; }
    const PR_SET_TIMERSLACK: i32 = 29;
    unsafe { prctl(PR_SET_TIMERSLACK, 1000, 0, 0, 0); }
}

fn pin_to(cpu: CoreTarget) {
    #[cfg(target_os = "linux")]
    { set_affinity(&[cpu]); set_low_timer_slack(); }
    #[cfg(windows)]
    set_win_affinity(cpu);
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = cpu;
}

/// Pin `strata-cpu-experts` coordinator across worker cores so it never inherits Core 0 from `pin_host()`.
fn pin_coordinator(cores: &[CoreTarget]) {
    if cores.is_empty() { return; }
    #[cfg(target_os = "linux")]
    { set_affinity(cores); set_low_timer_slack(); }
    #[cfg(windows)]
    {
        let g = cores[0].group;
        let mask = cores.iter().filter(|c| c.group == g).fold(0usize, |acc, c| acc | c.mask);
        if mask != 0 {
            set_win_affinity(GroupAffinity { mask, group: g, reserved: [0; 3] });
        }
    }
}

/// The calling thread (it drives the GPU and spins in CUDA's waits) to the first physical core and its siblings.
fn pin_host() {
    #[cfg(target_os = "linux")]
    {
        let sib = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").unwrap_or_default();
        let cpus: Vec<usize> = sib.trim().split(',').filter_map(|x| x.split('-').next()?.parse().ok()).collect();
        if !cpus.is_empty() { set_affinity(&cpus); }
        set_low_timer_slack();
    }
    #[cfg(windows)]
    {
        if let Some(core0) = win_cores().into_iter().next() {
            set_win_affinity(core0);
        }
    }
}

/// The skip word a layer's wait reads for `seq`: a newer seq the GPU raised on the first MoE layer (`first_req`,
/// `first_skip`), else the layer's own (`own`).
fn skip_word(seq: u32, own: u32, first_req: u32, first_skip: u32) -> u32 {
    let newer = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) > 0;
    if newer(first_req) { first_req } else if newer(first_skip) { first_skip } else { own }
}

fn wait_req(seq: u32, req: impl Fn() -> u32, skip: impl Fn() -> u32, stop: &AtomicBool) -> Option<u32> {
    let newer = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) > 0;
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let t0 = Instant::now();
    loop {
        let r = req();
        let s = skip();
        // A newer seq on the first MoE layer means the GPU already moved to the next forward: leave this layer
        // even if its own REQ still carries the old seq (a failed forward raised it before dying, #370).
        if newer(s) { return Some(if r == seq { s } else { r }); }
        if r == seq || ahead(r) || ahead(s) { return Some(r); }
        if stop.load(Ordering::Relaxed) { return None; }
        if t0.elapsed() < Duration::from_millis(2) { std::hint::spin_loop(); } else { std::thread::sleep(Duration::from_micros(50)); }
    }
}

/// `wait_req` on one thread of the current pool while the others spin until it returns (2 ms at most each), so the
/// expert passes that follow start on awake threads instead of waking a sleeping pool on the critical path. On the
/// Qwen3.8-Flash-Next Gyro file (RTX 3060, 6 threads) worker time went from ~10.4 to ~9.1 ms a token. A request
/// already there skips the broadcast: the threads are still awake from the last layer.
fn wait_req_hot(seq: u32, req: impl Fn() -> u32 + Sync, skip: impl Fn() -> u32 + Sync, stop: &AtomicBool) -> Option<u32> {
    let newer = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) > 0;
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let r = req();
    let s = skip();
    if newer(s) { return Some(if r == seq { s } else { r }); }
    if r == seq || ahead(r) || ahead(s) || rayon::current_num_threads() < 2 { return wait_req(seq, req, skip, stop); }
    let (done, out) = (AtomicBool::new(false), std::sync::Mutex::new(None));
    rayon::broadcast(|ctx| {
        if ctx.index() == 0 {
            *out.lock().unwrap() = wait_req(seq, &req, &skip, stop);
            done.store(true, Ordering::Release);
        } else {
            let t0 = Instant::now();
            while !done.load(Ordering::Acquire) && t0.elapsed() < Duration::from_millis(2) { std::hint::spin_loop(); }
        }
    });
    out.into_inner().unwrap()
}

/// Copies `out.len()` (a multiple of 4) words from 16-byte aligned `p`. On write-combining memory (the Vulkan BAR
/// mailbox) streaming loads fetch a whole 64-byte line per read instead of one uncached read per load.
pub(crate) unsafe fn read_wc(p: *const u32, out: &mut [u32]) {
    #[cfg(target_feature = "sse4.1")]
    for (i, c) in out.chunks_exact_mut(4).enumerate() {
        use std::arch::x86_64::*;
        unsafe { _mm_storeu_si128(c.as_mut_ptr() as *mut __m128i, _mm_stream_load_si128(p.add(4 * i) as *const __m128i)) };
    }
    #[cfg(not(target_feature = "sse4.1"))]
    unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    /// A request that never comes (#141): after 2 ms of spinning the wait naps, so it checks the word a few
    /// thousand times a second instead of millions.
    #[test]
    fn a_wait_for_a_request_that_never_comes_naps() {
        let (stop, checks) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (st, ch) = (stop.clone(), checks.clone());
        let t = std::thread::spawn(move || wait_req(5, || { ch.fetch_add(1, Ordering::Relaxed); 4 }, || 0, &st));
        std::thread::sleep(Duration::from_millis(30));
        let a = checks.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(100));
        let b = checks.load(Ordering::Relaxed);
        stop.store(true, Ordering::Relaxed);
        assert_eq!(t.join().unwrap(), None, "stop ends the wait");
        assert!(b - a < 10_000, "{} checks in 100 ms: still spinning", b - a);
    }

    /// The hot wait sees a request that comes while the pool spins, one that comes after the spin, and a skip.
    #[test]
    fn a_hot_wait_sees_its_request() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let stop = AtomicBool::new(false);
        pool.install(|| {
            assert_eq!(wait_req_hot(5, || 5, || 0, &stop), Some(5));
            assert_eq!(wait_req_hot(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
            for ms in [1, 10] {
                let req = AtomicU32::new(4);
                std::thread::scope(|s| {
                    s.spawn(|| { std::thread::sleep(Duration::from_millis(ms)); req.store(5, Ordering::Relaxed); });
                    assert_eq!(wait_req_hot(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "request after {ms} ms");
                });
            }
        });
    }

    #[test]
    fn a_wait_ends_on_its_seq_or_a_newer_one() {
        let stop = AtomicBool::new(false);
        assert_eq!(wait_req(5, || 5, || 0, &stop), Some(5));
        assert_eq!(wait_req(5, || 6, || 0, &stop), Some(6), "the GPU moved on");
        assert_eq!(wait_req(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
        let req = AtomicU32::new(4);
        std::thread::scope(|s| {
            s.spawn(|| { std::thread::sleep(Duration::from_millis(10)); req.store(5, Ordering::Relaxed); });
            assert_eq!(wait_req(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "a request after the spin is still seen");
        });
    }

    /// A forward that failed after `begin` raised none of its layers: the next token's seq on the first MoE layer
    /// ends the wait for the old one, so the worker gets to the layer the GPU waits on.
    #[test]
    fn a_newer_seq_on_the_first_layer_ends_the_old_token() {
        let stop = AtomicBool::new(false);
        assert_eq!(skip_word(7, 3, 8, 0), 8);
        assert_eq!(skip_word(7, 3, 0, 8), 8);
        assert_eq!(skip_word(7, 3, 7, 0), 3, "seq 7 on the first layer is this token's own");
        assert_eq!(skip_word(7, 3, 0, 7), 3);
        assert_eq!(skip_word(u32::MAX, 0, 1, 0), 1, "seq 1 follows u32::MAX");
        assert_eq!(wait_req(7, || 6, || skip_word(7, 0, 8, 0), &stop), Some(6), "the layer is left");
    }

    /// Mailbox words for a request's (expert, weight, slot) picks.
    fn words(picks: &[(u32, f32, i32)]) -> Vec<u32> {
        let kt = picks.len();
        let mut v = vec![0u32; 3 * kt];
        for (j, &(e, w, s)) in picks.iter().enumerate() { (v[j], v[kt + j], v[2 * kt + j]) = (e, w.to_bits(), s as u32); }
        v
    }

    #[test]
    fn tail_keep_drops_low_ranked_cpu_picks_only() {
        // One token of 4 picks, out of weight order: ranks 2, 0, 3, 1; expert 11 is in VRAM.
        let v = words(&[(10, 0.2, -1), (11, 0.4, 3), (12, 0.1, -1), (13, 0.3, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 0), [true; 4]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [false, true, false, true]);
        assert_eq!(tail_keep(&v, 4, 4, 1), [false, true, false, false]);
        assert_eq!(tail_keep(&v, 4, 4, 4), [true; 4]);
    }

    #[test]
    fn tail_keep_runs_an_expert_any_token_of_a_window_ranks_high() {
        // Expert 7 is rank 2 in token 0 and rank 0 in token 1; expert 8 is rank 2 in token 1 only.
        let v = words(&[(5, 0.5, 0), (6, 0.3, -1), (7, 0.2, -1), (7, 0.6, -1), (9, 0.3, 2), (8, 0.1, -1)]);
        assert_eq!(tail_keep(&v, 6, 3, 2), [true, true, true, true, true, false]);
    }

    #[test]
    fn tail_keep_breaks_weight_ties_by_position() {
        let v = words(&[(1, 0.25, -1), (2, 0.25, -1), (3, 0.25, -1), (4, 0.25, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [true, true, false, false]);
    }

    #[test]
    fn a_token_whose_cpu_picks_were_all_dropped_is_still_answered() {
        // Token 0: its one CPU pick is dropped; token 1: GPU picks only; token 2: its CPU pick runs.
        let v = words(&[(1, 0.9, 0), (2, 0.1, -1), (3, 0.6, 1), (4, 0.4, 2), (5, 0.7, -1), (6, 0.3, 4)]);
        let keep = tail_keep(&v, 6, 2, 1);
        assert_eq!(cpu_picks(&v, 6, 2, 0, &keep), (vec![], true));
        assert_eq!(cpu_picks(&v, 6, 2, 1, &keep), (vec![], false));
        assert_eq!(cpu_picks(&v, 6, 2, 2, &keep), (vec![(5, 0.7)], true));
    }

    #[test]
    fn bmass_protects_anchor_and_shared_cpu_experts() {
        // k = 3, nt = 2, min_k = 1, tau = 0.20:
        // t=0: (10,0.6,-1), (11,0.3,-1), (12,0.05,-1) -> all kept (t=0 protected)
        // t=1: (11,0.5,-1 -> cnt=2 kept), (20,0.35,2 -> GPU kept), (21,0.08,-1 -> rank 2>=1, singleton, 0.85*0.08<0.20 -> DROPPED!)
        let v = words(&[
            (10, 0.60, -1), (11, 0.30, -1), (12, 0.05, -1),
            (11, 0.50, -1), (20, 0.35, 2),  (21, 0.08, -1),
        ]);
        let keep = bmass_keep(&v, 6, 3, 1, 0.20);
        assert_eq!(keep, [true, true, true, true, true, false]);
    }

    #[test]
    fn parses_win_processor_core_group_affinity() {
        let mut buf = Vec::new();
        for (rel, mask, group) in [(0u32, 0b1100usize, 0u16), (3u32, 0b1111usize, 0u16), (0u32, 0b0011usize, 0u16)] {
            let rec_sz = (32 + std::mem::size_of::<usize>() + 8) as u32;
            let mut rec = vec![0u8; rec_sz as usize];
            rec[0..4].copy_from_slice(&rel.to_ne_bytes());
            rec[4..8].copy_from_slice(&rec_sz.to_ne_bytes());
            rec[30..32].copy_from_slice(&1u16.to_ne_bytes());
            let g_off = 32 + std::mem::size_of::<usize>();
            rec[32..g_off].copy_from_slice(&mask.to_ne_bytes());
            rec[g_off..g_off + 2].copy_from_slice(&group.to_ne_bytes());
            buf.extend_from_slice(&rec);
        }
        let cores = parse_win_cores(&buf);
        assert_eq!(cores.len(), 2);
        assert_eq!(cores[0].mask, 0b0011);
        assert_eq!(cores[1].mask, 0b1100);
        assert_eq!(1usize << cores[1].mask.trailing_zeros(), 0b0100);
    }

    #[test]
    fn tail_renorm_scales_rescales_kept_experts_only_when_dropped() {
        // Token 0 keeps all picks -> scale 1.0; Token 1 drops expert 3 (weight 0.25 of 1.0) -> scale 1.0 / 0.75.
        let v = words(&[
            (0, 0.6, 0), (1, 0.4, -1),
            (2, 0.75, 1), (3, 0.25, -1),
        ]);
        let keep = vec![true, true, true, false];
        let scales = tail_renorm_scales(&v, 4, 2, &keep);
        assert_eq!(scales[0], 1.0);
        assert!((scales[1] - 1.0 / 0.75).abs() < 1e-6);
        // All CPU picks dropped -> safe fallback 1.0 (zero result, no division by zero).
        let v_all = words(&[(0, 0.5, -1), (1, 0.5, -1)]);
        assert_eq!(tail_renorm_scales(&v_all, 2, 2, &[false, false]), vec![1.0]);
    }

    #[test]
    fn moe_spec_budget_preserves_anchor_and_keeps_top_survival_mass_extras() {
        // k = 2, nt = 3:
        // t=0 (anchor): CPU experts 10, 11 -> ALWAYS kept (and free for t>=1).
        // t=1 (0.85):   expert 10 (shared with anchor, free), expert 20 (mass 0.85 * 0.40 = 0.34).
        // t=2 (0.7225): expert 30 (mass 0.7225 * 0.90 = 0.65025), expert 40 (mass 0.7225 * 0.20 = 0.1445).
        // With budget = 1 extra distinct CPU expert: keep {30}, drop {20, 40}, keep anchor {10, 11} and shared 10.
        let v = words(&[
            (10, 0.6, -1), (11, 0.4, -1),
            (10, 0.6, -1), (20, 0.4, -1),
            (30, 0.9, -1), (40, 0.2, -1),
        ]);
        let mut keep = vec![true; 6];
        moe_spec_budget_apply(&v, 6, 2, 1, &mut keep);
        assert_eq!(keep, [true, true, true, false, true, false]);
        // Budget = 2 keeps {30, 20} and drops only {40}.
        let mut keep2 = vec![true; 6];
        moe_spec_budget_apply(&v, 6, 2, 2, &mut keep2);
        assert_eq!(keep2, [true, true, true, true, true, false]);
    }
}
