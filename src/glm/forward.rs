//! Slow single-token CPU reference forward for GLM-5.3-Flash (mirrors llama.cpp glm5-next.cpp).
//! Not implemented: the k-pool indexer top-k (it selects everything while the context is <= idx_top_k tokens, so
//! longer contexts are rejected) and the NextN/MTP block.
use super::{GlmConfig, LayerKind};
use crate::deepseek::mat::{Mat, dev_info, matvec_many, matvec_rows, matvec_rows_sets, swiglu_chunk, swiglu_experts, vec_f32};
use crate::deepseek::ops::*;
use crate::gguf::Gguf;
use anyhow::Result;
use rayon::prelude::*;

struct Hcw<'a> {
    f: Mat<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct Kda<'a> {
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    /// depthwise conv taps, [channel * conv_k + tap]
    conv: [Vec<f32>; 3],
    dt_b: Vec<f32>,
    a: Vec<f32>,
    beta: Mat<'a>,
    f_a: Mat<'a>,
    f_b: Mat<'a>,
    g_a: Mat<'a>,
    g_b: Mat<'a>,
    norm: Vec<f32>,
}

struct Dsa<'a> {
    q_a: Mat<'a>,
    q_a_norm: Vec<f32>,
    q_b: Mat<'a>,
    kv_a: Mat<'a>,
    kv_a_norm: Vec<f32>,
    k_b: Mat<'a>,
    v_b: Mat<'a>,
    wo: Mat<'a>,
    /// k-pool indexer
    ix_k: Mat<'a>,
    ix_qb: Mat<'a>,
    ix_proj: Mat<'a>,
    ix_gate: Mat<'a>,
    ix_kn_w: Vec<f32>,
    ix_kn_b: Vec<f32>,
    /// [kpool][head_dim]
    ix_ape: Vec<f32>,
}

enum Mixer<'a> {
    Kda(Kda<'a>),
    Dsa(Dsa<'a>),
}

enum Ffn<'a> {
    Dense { gate: Mat<'a>, up: Mat<'a>, down: Mat<'a> },
    Moe { gate_inp: Mat<'a>, bias: Vec<f32>, g: Mat<'a>, u: Mat<'a>, d: Mat<'a>, gsh: Mat<'a>, ush: Mat<'a>, dsh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    hc_attn: Hcw<'a>,
    hc_ffn: Hcw<'a>,
    mixer: Mixer<'a>,
    ffn: Ffn<'a>,
}

/// Recurrent / cached state of one layer.
#[derive(Default)]
struct State {
    /// KDA: last conv_k-1 projected inputs for q, k, v; [3][tap][channel].
    conv: Vec<f32>,
    /// KDA: [head][key channel][value channel]
    s: Vec<f32>,
    /// DSA: latent rows
    lat: Vec<Vec<f32>>,
    /// DSA indexer: per-position normed key and pool gate [pos][dim], and pooled keys of the complete pools [pool][dim]
    ik: Vec<f32>,
    ig: Vec<f32>,
    pooled: Vec<f32>,
}

pub struct GlmModel<'a> {
    pub cfg: GlmConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    layers: Vec<Layer<'a>>,
    state: Vec<State>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// Experts routed in the previous token, per layer, to read the next layer's likely pages while this one computes.
    last_routes: std::cell::RefCell<Vec<Vec<usize>>>,
    /// Routed-expert counts [layer * n_expert + expert], from the prompt, used to preload the decode hot set.
    route_counts: std::cell::RefCell<Vec<u32>>,
    /// Adaptive share of VRAM-cache misses handled by the CPU during MoE execution, updated via `balance`.
    cpu_share: std::cell::Cell<f32>,
}

/// Context limit: `--ctx`, else `STRATA_GLM_CTX`, else the trained context. Beyond `idx_top_k` the k-pool indexer
/// selects rows; that path is checked against llama.cpp up to ~3.6k tokens. The KV cache grows with the sequence, so RAM is the real bound.
pub fn max_ctx(cfg: &GlmConfig) -> usize {
    crate::ctx_limit(std::env::var("STRATA_GLM_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(cfg.n_ctx_train))
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// x / max(||x||, eps), in place (ggml l2_norm).
fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / x.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    x.iter_mut().for_each(|v| *v *= s);
}

impl<'a> GlmModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = GlmConfig::from_gguf(g)?;
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let hcw = |s: &str| -> Result<Hcw> { Ok(Hcw { f: m(&format!("hc_{s}_fn.weight"))?, base: v(&format!("hc_{s}_base.weight"))?, scale: v(&format!("hc_{s}_scale.weight"))? }) };
            let mixer = match cfg.kind[il] {
                LayerKind::Kda => Mixer::Kda(Kda {
                    wq: m("attn_q.weight")?, wk: m("attn_k.weight")?, wv: m("attn_v.weight")?, wo: m("attn_output.weight")?,
                    conv: [v("ssm_conv1d_q.weight")?, v("ssm_conv1d_k.weight")?, v("ssm_conv1d_v.weight")?],
                    dt_b: v("ssm_dt.bias")?, a: v("ssm_a")?, beta: m("ssm_beta.weight")?,
                    f_a: m("ssm_f_a.weight")?, f_b: m("ssm_f_b.weight")?, g_a: m("ssm_g_a.weight")?, g_b: m("ssm_g_b.weight")?, norm: v("ssm_norm.weight")?,
                }),
                LayerKind::Dsa => Mixer::Dsa(Dsa {
                    q_a: m("attn_q_a.weight")?, q_a_norm: v("attn_q_a_norm.weight")?, q_b: m("attn_q_b.weight")?,
                    kv_a: m("attn_kv_a_mqa.weight")?, kv_a_norm: v("attn_kv_a_norm.weight")?,
                    k_b: m("attn_k_b.weight")?, v_b: m("attn_v_b.weight")?, wo: m("attn_output.weight")?,
                    ix_k: m("indexer.attn_k.weight")?, ix_qb: m("indexer.attn_q_b.weight")?, ix_proj: m("indexer.proj.weight")?, ix_gate: m("indexer_compressor_gate.weight")?,
                    ix_kn_w: v("indexer.k_norm.weight")?, ix_kn_b: v("indexer.k_norm.bias")?, ix_ape: v("indexer_compressor_ape.weight")?,
                }),
            };
            let ffn = if il < cfg.n_dense {
                Ffn::Dense { gate: m("ffn_gate.weight")?, up: m("ffn_up.weight")?, down: m("ffn_down.weight")? }
            } else {
                Ffn::Moe {
                    gate_inp: m("ffn_gate_inp.weight")?, bias: v("exp_probs_b.bias")?,
                    g: m("ffn_gate_exps.weight")?, u: m("ffn_up_exps.weight")?, d: m("ffn_down_exps.weight")?,
                    gsh: m("ffn_gate_shexp.weight")?, ush: m("ffn_up_shexp.weight")?, dsh: m("ffn_down_shexp.weight")?,
                }
            };
            layers.push(Layer { attn_norm: v("attn_norm.weight")?, ffn_norm: v("ffn_norm.weight")?, hc_attn: hcw("attn")?, hc_ffn: hcw("ffn")?, mixer, ffn });
        }
        let n = cfg.n_layer;
        Ok(GlmModel {
            tok_embd: Mat::load(g, "token_embd.weight")?, out_norm: vec_f32(g, "output_norm.weight")?, out_w: Mat::load(g, "output.weight")?,
            layers, state: (0..n).map(|_| State::default()).collect(), toks: vec![], trace: std::env::var("STRATA_GLM_TRACE").is_ok(),
            last_routes: std::cell::RefCell::new(vec![vec![]; n]), route_counts: std::cell::RefCell::new(vec![0; n * cfg.n_expert]),
            cpu_share: std::cell::Cell::new(0.5), cfg,
        })
    }

    /// Forget the whole sequence (new conversation).
    pub fn reset(&mut self) {
        self.state.iter_mut().for_each(|s| *s = State::default());
        self.toks.clear();
        self.last_routes.borrow_mut().iter_mut().for_each(Vec::clear);
        self.route_counts.borrow_mut().fill(0);
    }

    /// Put the prompt's hottest experts in VRAM before decoding. The prompt's routing predicts the reply's; filling
    /// the cache coldest-first leaves the hottest experts resident when decoding starts.
    fn preload_hot(&self) {
        if std::env::var("STRATA_GLM_PRELOAD").ok().as_deref() == Some("0") { return; }
        let Some(Ffn::Moe { g, u, d, .. }) = self.layers.iter().find_map(|l| match &l.ffn { Ffn::Moe { .. } => Some(&l.ffn), _ => None }) else { return };
        let n = self.cfg.n_expert;
        let slot = (g.data.len() + u.data.len() + d.data.len()) / n;
        let resident = crate::deepseek::mat::dev_info().map_or(0, |i| i.1) / 3;
        let cap = (crate::deepseek::mat::budget_left() / slot.max(1)).max(resident).min(4096);
        if cap == 0 { return; }
        let host_cap: usize = std::env::var("STRATA_GLM_PRELOAD_HOST").ok().and_then(|v| v.parse().ok()).unwrap_or(1500);
        if std::env::var_os("STRATA_GLM_PROF").is_some() { eprintln!("PRELOAD cap {cap} host {host_cap}"); }
        let counts = self.route_counts.borrow();
        let mut hot: Vec<(u32, usize)> = counts.iter().enumerate().filter(|(_, c)| **c > 0).map(|(i, c)| (*c, i)).collect();
        hot.sort_unstable();
        let vram_from = hot.len().saturating_sub(cap);
        let host_from = vram_from.saturating_sub(host_cap);
        for (idx, (_, i)) in hot.into_iter().enumerate() {
            if idx < host_from { continue; }
            let (il, e) = (i / n, i % n);
            let Some(Ffn::Moe { g, u, d, .. }) = self.layers.get(il).map(|l| &l.ffn) else { continue };
            if idx >= vram_from {
                let extra = u.data.len() + d.data.len();
                let _ = (g.expert_opt_in(e, n, true, g, extra), u.expert_opt_in(e, n, true, g, extra), d.expert_opt_in(e, n, true, g, extra));
            } else {
                for m in [g, u, d] { m.prefetch_expert(e, n); }
            }
        }
    }

    /// Share of MoE VRAM-cache misses computed on CPU, unless overridden (`STRATA_DS_CPU_SHARE` / `STRATA_FIXED_EXPERTS`).
    fn share(&self) -> (f32, bool) {
        static FIXED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let fixed = *FIXED.get_or_init(|| {
            let share = std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|v| v.parse().ok());
            share.or(std::env::var_os("STRATA_FIXED_EXPERTS").map(|_| 0.0))
        });
        if dev_info().is_none() { return (1.0, true); }
        (fixed.unwrap_or(self.cpu_share.get()).clamp(0.0, 1.0), fixed.is_some())
    }

    /// Shift `cpu_share` toward the side that finished first (GPU time `tg`, CPU time `tc`).
    fn balance(&self, tg: f32, tc: f32) {
        if tg + tc > 0.0 {
            self.cpu_share.set((self.cpu_share.get() + 0.1 * (tg - tc) / (tg + tc)).clamp(0.0, 1.0));
        }
    }

    /// Read the file pages of likely next-layer experts while the current layer computes.
    fn prefetch_experts(&self, il: usize, es: &[usize]) {
        let Ffn::Moe { g, u, d, .. } = &self.layers[il].ffn else { return };
        for &e in es {
            for m in [g, u, d] { m.prefetch_expert(e, self.cfg.n_expert); }
        }
    }

    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_GLM_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    fn hc_mix(&self, h: &Hcw, x: &[f32]) -> Hc {
        let mut xn = vec![0f32; x.len()];
        rms_norm(x, self.cfg.eps, &mut xn);
        let mut mixes = vec![0f32; 24];
        h.f.matvec(&xn, &mut mixes);
        hc_coeffs(&mixes, &h.scale, &h.base, self.cfg.hc_eps, self.cfg.hc_iters)
    }

    /// Batched `hc_mix` across a chunk of tokens: normalizes in parallel, runs one `matvec_rows` call, then computes coefficients in parallel.
    fn hc_mix_batch(&self, h: &Hcw<'a>, xs: &[Vec<f32>]) -> Vec<Hc> {
        if xs.len() <= 1 {
            return xs.iter().map(|x| self.hc_mix(h, x)).collect();
        }
        let w = xs[0].len();
        let (eps, hc_eps, hc_iters) = (self.cfg.eps, self.cfg.hc_eps, self.cfg.hc_iters);
        let (scale, base) = (&h.scale, &h.base);
        let xn: Vec<Vec<f32>> = xs.par_iter().map(|x| {
            let mut v = vec![0f32; w];
            rms_norm(x, eps, &mut v);
            v
        }).collect();
        let xns: Vec<&[f32]> = xn.iter().map(|v| v.as_slice()).collect();
        let mixes = matvec_rows(&h.f, &xns);
        mixes.par_chunks_exact(24)
            .map(|m| hc_coeffs(m, scale, base, hc_eps, hc_iters))
            .collect()
    }

    /// Causal conv + L2-norm + KDA state recurrence for one token, returning the gated activations before `w.wo`.
    fn kda_step(
        st: &mut State,
        w: &Kda<'a>,
        cfg: &GlmConfig,
        raw_q: &[f32],
        raw_k: &[f32],
        raw_v: &[f32],
        raw_beta: &[f32],
        g1_in: &[f32],
        g2: &[f32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (nh, hd, ck) = (cfg.n_head, cfg.kda_head_dim, cfg.conv_k);
        let di = nh * hd;
        if st.conv.is_empty() {
            st.conv = vec![0.0; 3 * (ck - 1) * di];
            st.s = vec![0.0; nh * hd * hd];
        }
        let mut qkv = [vec![0f32; di], vec![0f32; di], vec![0f32; di]];
        for (i, (raw, out)) in [raw_q, raw_k, raw_v].into_iter().zip(qkv.iter_mut()).enumerate() {
            let hist = &mut st.conv[i * (ck - 1) * di..(i + 1) * (ck - 1) * di];
            for c in 0..di {
                let mut acc = 0.0;
                for t in 0..ck - 1 {
                    acc += w.conv[i][c * ck + t] * hist[t * di + c];
                }
                acc += w.conv[i][c * ck + ck - 1] * raw[c];
                out[c] = silu(acc);
            }
            hist.copy_within(di.., 0);
            hist[(ck - 2) * di..].copy_from_slice(raw);
        }
        let [mut q, mut k, v] = qkv;
        for h in 0..nh {
            l2_norm(&mut q[h * hd..(h + 1) * hd], 1e-6);
            l2_norm(&mut k[h * hd..(h + 1) * hd], 1e-6);
        }
        let lb = cfg.gate_lower_bound;
        let g1: Vec<f32> = (0..di).map(|c| lb * sigmoid(-((g1_in[c] + w.dt_b[c]) * w.a[c / hd]))).collect();
        let beta: Vec<f32> = raw_beta.iter().map(|&b| sigmoid(b)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut o = vec![0f32; di];
        st.s.par_chunks_mut(hd * hd).zip(o.par_chunks_mut(hd)).enumerate().for_each(|(h, (sh, oh))| {
            let (qh, kh, vh, gh) = (&q[h * hd..(h + 1) * hd], &k[h * hd..(h + 1) * hd], &v[h * hd..(h + 1) * hd], &g1[h * hd..(h + 1) * hd]);
            let mut kv_stack = [0f32; 128];
            let mut kv_heap = vec![];
            let kv: &mut [f32] = if hd <= 128 { &mut kv_stack[..hd] } else { kv_heap.resize(hd, 0.0); &mut kv_heap };
            for i in 0..hd {
                let e = gh[i].exp();
                let row = &mut sh[i * hd..(i + 1) * hd];
                let khi = kh[i];
                for j in 0..hd {
                    row[j] *= e;
                    kv[j] += row[j] * khi;
                }
            }
            let mut d_stack = [0f32; 128];
            let mut d_heap = vec![];
            let d: &mut [f32] = if hd <= 128 { &mut d_stack[..hd] } else { d_heap.resize(hd, 0.0); &mut d_heap };
            let bh = beta[h];
            for j in 0..hd { d[j] = (vh[j] - kv[j]) * bh; }
            for i in 0..hd {
                let row = &mut sh[i * hd..(i + 1) * hd];
                let (khi, qhi) = (kh[i], qh[i]);
                for j in 0..hd {
                    row[j] += khi * d[j];
                    oh[j] += row[j] * qhi;
                }
            }
            for ov in oh.iter_mut() { *ov *= scale; }
        });
        let mut gated = vec![0f32; di];
        for h in 0..nh {
            rms_norm_w(&o[h * hd..(h + 1) * hd], &w.norm, cfg.eps, &mut gated[h * hd..(h + 1) * hd]);
        }
        for c in 0..di {
            gated[c] *= sigmoid(g2[c]);
        }
        (gated, q, o)
    }

    /// Kimi Delta Attention for one token.
    fn kda(&mut self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let Mixer::Kda(w) = &self.layers[il].mixer else { unreachable!() };
        let (nh, hd) = (cfg.n_head, cfg.kda_head_dim);
        let di = nh * hd;
        // All six projections read `cur`: one GPU round trip instead of six.
        let proj = matvec_many(&[w.wq, w.wk, w.wv, w.f_a, w.g_a, w.beta], cur, 0);
        let (o_fa, o_ga, o_b) = (3 * di, 3 * di + hd, 3 * di + 2 * hd);
        let fg = matvec_many(&[w.f_b, w.g_b], &[&proj[o_fa..o_fa + hd], &proj[o_ga..o_ga + hd]].concat(), hd);
        let (g1_in, g2) = fg.split_at(di);
        let (gated, q, o) = Self::kda_step(
            &mut self.state[il],
            w,
            cfg,
            &proj[0..di],
            &proj[di..2 * di],
            &proj[2 * di..3 * di],
            &proj[o_b..o_b + nh],
            g1_in,
            g2,
        );
        self.tr("kda_q_conv", il as i32, &q);
        self.tr("kda_scan_out", il as i32, &o);
        let mut res = vec![0f32; cfg.n_embd];
        w.wo.matvec(&gated, &mut res);
        res
    }

    /// Batched KDA over a chunk of tokens: batches all token-wise input/output linear projections via GEMM while stepping state causally.
    fn kda_batch(&mut self, il: usize, nrms: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let nt = nrms.len();
        if nt <= 1 {
            return nrms.iter().map(|c| self.kda(il, c)).collect();
        }
        let Mixer::Kda(w) = &self.layers[il].mixer else { unreachable!() };
        let (n, nh, hd) = (cfg.n_embd, cfg.n_head, cfg.kda_head_dim);
        let di = nh * hd;
        let mut flat_nrm = Vec::with_capacity(nt * n);
        for c in nrms { flat_nrm.extend_from_slice(c); }
        let proj = matvec_rows_sets(&[(w.wq, 0), (w.wk, 0), (w.wv, 0), (w.f_a, 0), (w.g_a, 0), (w.beta, 0)], &flat_nrm, nt);
        let o_q = 0;
        let o_k = nt * di;
        let o_v = 2 * nt * di;
        let o_fa = 3 * nt * di;
        let o_ga = o_fa + nt * hd;
        let o_b = o_ga + nt * hd;
        let mut fga = Vec::with_capacity(2 * nt * hd);
        fga.extend_from_slice(&proj[o_fa..o_fa + nt * hd]);
        fga.extend_from_slice(&proj[o_ga..o_ga + nt * hd]);
        let fg = matvec_rows_sets(&[(w.f_b, 0), (w.g_b, 1)], &fga, nt);
        let (g1_all, g2_all) = fg.split_at(nt * di);
        let mut gateds = Vec::with_capacity(nt);
        for t in 0..nt {
            let (gated, _, _) = Self::kda_step(
                &mut self.state[il],
                w,
                cfg,
                &proj[o_q + t * di..o_q + (t + 1) * di],
                &proj[o_k + t * di..o_k + (t + 1) * di],
                &proj[o_v + t * di..o_v + (t + 1) * di],
                &proj[o_b + t * nh..o_b + (t + 1) * nh],
                &g1_all[t * di..(t + 1) * di],
                &g2_all[t * di..(t + 1) * di],
            );
            gateds.push(gated);
        }
        let gated_slices: Vec<&[f32]> = gateds.iter().map(|g| g.as_slice()).collect();
        let res = matvec_rows(&w.wo, &gated_slices);
        res.chunks_exact(n).map(|r| r.to_vec()).collect()
    }

    fn dsa_push(st: &mut State, lat: Vec<f32>, ik: &[f32], ig: &[f32], ix_ape: &[f32], hd: usize, kp: usize) -> usize {
        st.lat.push(lat);
        st.ik.extend_from_slice(ik);
        st.ig.extend_from_slice(ig);
        let pos = st.lat.len() - 1;
        if (pos + 1) % kp == 0 {
            let b0 = (pos + 1 - kp) * hd;
            let mut l_stack = [0f32; 16];
            let mut e_stack = [0f32; 16];
            let mut l_heap = vec![];
            let mut e_heap = vec![];
            let (l, e): (&mut [f32], &mut [f32]) = if kp <= 16 {
                (&mut l_stack[..kp], &mut e_stack[..kp])
            } else {
                l_heap.resize(kp, 0.0);
                e_heap.resize(kp, 0.0);
                (&mut l_heap, &mut e_heap)
            };
            for d in 0..hd {
                let mut mx = f32::NEG_INFINITY;
                for k in 0..kp {
                    let v = st.ig[b0 + k * hd + d] + ix_ape[k * hd + d];
                    l[k] = v;
                    if v > mx { mx = v; }
                }
                let mut z = 0.0f32;
                for k in 0..kp {
                    let ev = (l[k] - mx).exp();
                    e[k] = ev;
                    z += ev;
                }
                let mut psum = 0.0f32;
                for k in 0..kp {
                    psum += e[k] / z * st.ik[b0 + k * hd + d];
                }
                st.pooled.push(psum);
            }
        }
        pos
    }

    fn dsa_attend_pos(
        cache: &[Vec<f32>],
        pooled: &[f32],
        pos: usize,
        qabs: &[f32],
        iq: Option<&[f32]>,
        wt: Option<&[f32]>,
        cfg: &GlmConfig,
    ) -> Vec<f32> {
        let (nh, kd, kl) = (cfg.n_head, cfg.k_mla, cfg.kv_lora);
        let (hd, nih, kp) = (cfg.idx_head_dim, cfg.idx_n_head, cfg.kpool);
        let scale = 1.0 / (kd as f32).sqrt();
        if pos < cfg.idx_top_k {
            let n_rows = pos + 1;
            let accs: Vec<Vec<f32>> = (0..nh).into_par_iter().map(|h| {
                let qa = &qabs[h * kl..(h + 1) * kl];
                let mut sc: Vec<f32> = (0..n_rows).map(|i| cache[i].iter().zip(qa).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut z = 0.0f32;
                for s in sc.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                let mut acc = vec![0f32; kl];
                for (s, r) in sc.iter().zip(&cache[..n_rows]) {
                    let p = s / z;
                    for j in 0..kl { acc[j] += p * r[j]; }
                }
                acc
            }).collect();
            return accs.into_iter().flatten().collect();
        }
        let iq = iq.expect("indexer query missing");
        let wt = wt.expect("indexer weight missing");
        let sc = 1.0 / ((hd * nih) as f32).sqrt();
        let nv = (pos + 1) / kp;
        let score: Vec<f32> = (0..nv)
            .into_par_iter()
            .map(|j| (0..nih).map(|h| iq[h * hd..(h + 1) * hd].iter().zip(&pooled[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>().max(0.0) * wt[h] * sc).sum())
            .collect();
        let mut order: Vec<usize> = (0..nv).collect();
        let top = cfg.idx_top_k / kp;
        if order.len() > top {
            order.select_nth_unstable_by(top - 1, |&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
            order.truncate(top);
        }
        order.sort_unstable();
        let rows: Vec<usize> = order.iter().flat_map(|&j| j * kp..(j + 1) * kp).chain(nv * kp..=pos).collect();
        let accs: Vec<Vec<f32>> = (0..nh).into_par_iter().map(|h| {
            let qa = &qabs[h * kl..(h + 1) * kl];
            let mut sc: Vec<f32> = rows.iter().map(|&i| cache[i].iter().zip(qa).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0.0f32;
            for s in sc.iter_mut() { *s = (*s - mx).exp(); z += *s; }
            let mut acc = vec![0f32; kl];
            for (s, &i) in sc.iter().zip(&rows) {
                let (p, r) = (s / z, &cache[i]);
                for j in 0..kl { acc[j] += p * r[j]; }
            }
            acc
        }).collect();
        accs.into_iter().flatten().collect()
    }

    /// Nope MLA with absorbed K/V over the latent cache. All previous tokens are visible (context <= idx_top_k).
    fn dsa(&mut self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let Mixer::Dsa(w) = &self.layers[il].mixer else { unreachable!() };
        let (nh, kd, kl) = (cfg.n_head, cfg.k_mla, cfg.kv_lora);
        let (hd, nih, kp) = (cfg.idx_head_dim, cfg.idx_n_head, cfg.kpool);
        let proj = matvec_many(&[w.q_a, w.kv_a, w.ix_k, w.ix_gate], cur, 0);
        let (o_kv, o_ik, o_ig) = (cfg.q_lora, cfg.q_lora + kl, cfg.q_lora + kl + hd);
        let qa = &proj[..cfg.q_lora];
        let mut qr = vec![0f32; cfg.q_lora];
        rms_norm_w(qa, &w.q_a_norm, cfg.eps, &mut qr);
        let mut q = vec![0f32; nh * kd];
        w.q_b.matvec(&qr, &mut q);
        let kv = &proj[o_kv..o_kv + kl];
        let mut lat = vec![0f32; kl];
        rms_norm_w(kv, &w.kv_a_norm, cfg.eps, &mut lat);
        self.tr("kv_cmpr", il as i32, &lat);
        let mut ik = proj[o_ik..o_ik + hd].to_vec();
        let mean = ik.iter().sum::<f32>() / hd as f32;
        let var = ik.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hd as f32;
        let inv = 1.0 / (var + cfg.kda_eps).sqrt();
        ik.iter_mut().enumerate().for_each(|(i, v)| *v = (*v - mean) * inv * w.ix_kn_w[i] + w.ix_kn_b[i]);
        let ig = &proj[o_ig..o_ig + hd];
        let pos = Self::dsa_push(&mut self.state[il], lat, &ik, ig, &w.ix_ape, hd, kp);
        let (iq, wt) = if pos >= cfg.idx_top_k {
            let (mut iq, mut wt) = (vec![0f32; nih * hd], vec![0f32; nih]);
            w.ix_qb.matvec(&qr, &mut iq);
            w.ix_proj.matvec(cur, &mut wt);
            (Some(iq), Some(wt))
        } else {
            (None, None)
        };
        let kb: Vec<Mat> = (0..nh).map(|h| w.k_b.group(h, nh)).collect();
        let qabs = matvec_many(&kb, &q, kd);
        let accs_flat = Self::dsa_attend_pos(&self.state[il].lat, &self.state[il].pooled, pos, &qabs, iq.as_deref(), wt.as_deref(), cfg);
        let vb: Vec<Mat> = (0..nh).map(|h| w.v_b.group(h, nh)).collect();
        let out = matvec_many(&vb, &accs_flat, kl);
        let mut res = vec![0f32; cfg.n_embd];
        w.wo.matvec(&out, &mut res);
        res
    }

    /// Batched DSA over a chunk of tokens: batches all input/output projections via GEMM and parallelizes per-position attention across the chunk.
    fn dsa_batch(&mut self, il: usize, nrms: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let nt = nrms.len();
        if nt <= 1 {
            return nrms.iter().map(|c| self.dsa(il, c)).collect();
        }
        let Mixer::Dsa(w) = &self.layers[il].mixer else { unreachable!() };
        let (n, nh, kd, kl, ql) = (cfg.n_embd, cfg.n_head, cfg.k_mla, cfg.kv_lora, cfg.q_lora);
        let (hd, nih, kp) = (cfg.idx_head_dim, cfg.idx_n_head, cfg.kpool);
        let vd = cfg.v_mla;
        let mut flat_nrm = Vec::with_capacity(nt * n);
        for c in nrms { flat_nrm.extend_from_slice(c); }
        let proj = matvec_rows_sets(&[(w.q_a, 0), (w.kv_a, 0), (w.ix_k, 0), (w.ix_gate, 0)], &flat_nrm, nt);
        let (o_kv, o_ik, o_ig) = (nt * ql, nt * (ql + kl), nt * (ql + kl + hd));
        let pre: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..nt).into_par_iter().map(|t| {
            let mut qr = vec![0f32; ql];
            rms_norm_w(&proj[t * ql..(t + 1) * ql], &w.q_a_norm, cfg.eps, &mut qr);
            let mut lat = vec![0f32; kl];
            rms_norm_w(&proj[o_kv + t * kl..o_kv + (t + 1) * kl], &w.kv_a_norm, cfg.eps, &mut lat);
            let mut ik = proj[o_ik + t * hd..o_ik + (t + 1) * hd].to_vec();
            let mean = ik.iter().sum::<f32>() / hd as f32;
            let var = ik.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hd as f32;
            let inv = 1.0 / (var + cfg.kda_eps).sqrt();
            ik.iter_mut().enumerate().for_each(|(i, v)| *v = (*v - mean) * inv * w.ix_kn_w[i] + w.ix_kn_b[i]);
            (qr, lat, ik)
        }).collect();
        let mut flat_qr = Vec::with_capacity(nt * ql);
        for (qr, _, _) in &pre { flat_qr.extend_from_slice(qr); }
        let pos0 = self.state[il].lat.len();
        let need_idx = pos0 + nt - 1 >= cfg.idx_top_k;
        let (qs, iqs, wts) = if need_idx {
            let qiq = matvec_rows_sets(&[(w.q_b, 0), (w.ix_qb, 0)], &flat_qr, nt);
            let (q, iq) = qiq.split_at(nt * nh * kd);
            let nrm_slices: Vec<&[f32]> = nrms.iter().map(|c| c.as_slice()).collect();
            let wt = matvec_rows(&w.ix_proj, &nrm_slices);
            (q.to_vec(), Some(iq.to_vec()), Some(wt))
        } else {
            let qr_slices: Vec<&[f32]> = pre.iter().map(|(qr, _, _)| qr.as_slice()).collect();
            (matvec_rows(&w.q_b, &qr_slices), None, None)
        };
        let mut qabs_tok = vec![0f32; nt * nh * kl];
        for h in 0..nh {
            let qh: Vec<&[f32]> = (0..nt).map(|t| &qs[t * nh * kd + h * kd..t * nh * kd + (h + 1) * kd]).collect();
            let yh = matvec_rows(&w.k_b.group(h, nh), &qh);
            for t in 0..nt {
                qabs_tok[t * nh * kl + h * kl..t * nh * kl + (h + 1) * kl].copy_from_slice(&yh[t * kl..(t + 1) * kl]);
            }
        }
        let st = &mut self.state[il];
        for (t, (_, lat, ik)) in pre.into_iter().enumerate() {
            let ig = &proj[o_ig + t * hd..o_ig + (t + 1) * hd];
            Self::dsa_push(st, lat, &ik, ig, &w.ix_ape, hd, kp);
        }
        let (cache, pooled) = (&st.lat, &st.pooled);
        let accs_tok: Vec<Vec<f32>> = (0..nt).into_par_iter().map(|t| {
            let pos = pos0 + t;
            Self::dsa_attend_pos(
                cache,
                pooled,
                pos,
                &qabs_tok[t * nh * kl..(t + 1) * nh * kl],
                iqs.as_ref().map(|v| &v[t * nih * hd..(t + 1) * nih * hd]),
                wts.as_ref().map(|v| &v[t * nih..(t + 1) * nih]),
                cfg,
            )
        }).collect();
        let mut out_tok = vec![0f32; nt * nh * vd];
        for h in 0..nh {
            let ah: Vec<&[f32]> = (0..nt).map(|t| &accs_tok[t][h * kl..(h + 1) * kl]).collect();
            let yh = matvec_rows(&w.v_b.group(h, nh), &ah);
            for t in 0..nt {
                out_tok[t * nh * vd + h * vd..t * nh * vd + (h + 1) * vd].copy_from_slice(&yh[t * vd..(t + 1) * vd]);
            }
        }
        let out_slices: Vec<&[f32]> = out_tok.chunks_exact(nh * vd).collect();
        let res = matvec_rows(&w.wo, &out_slices);
        res.chunks_exact(n).map(|r| r.to_vec()).collect()
    }

    fn ffn(&self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let mut out = vec![0f32; n];
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } => {
                let nf = cfg.n_ff;
                let gu = matvec_many(&[*gate, *up], cur, 0);
                let g: Vec<f32> = (0..nf).map(|j| silu(gu[j]) * gu[nf + j]).collect();
                down.matvec(&g, &mut out);
            }
            Ffn::Moe { gate_inp, bias, g: ge, u: ue, d: de, gsh, ush, dsh } => {
                let noprefetch = std::env::var_os("STRATA_DS_NOPREFETCH").is_some();
                let ahead: usize = if noprefetch { 0 } else { std::env::var("STRATA_GLM_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(1) };
                if ahead > 0 {
                    let routes = self.last_routes.borrow();
                    for j in 1..=ahead {
                        if let Some(prev) = routes.get(il + j) {
                            if !prev.is_empty() { self.prefetch_experts(il + j, prev); }
                        }
                    }
                }
                let mut logits = vec![0f32; cfg.n_expert];
                gate_inp.matvec(cur, &mut logits);
                self.tr("ffn_moe_logits", il as i32, &logits);
                let sel = route_sigmoid(&logits, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale);
                let ids: Vec<f32> = sel.iter().map(|s| s.0 as f32).collect();
                self.tr("ffn_moe_topk", il as i32, &ids);
                self.last_routes.borrow_mut()[il] = sel.iter().map(|s| s.0).collect();
                {
                    let mut counts = self.route_counts.borrow_mut();
                    for &(e, _) in &sel { counts[il * cfg.n_expert + e] += 1; }
                }
                if std::env::var_os("STRATA_GLM_ROUTE").is_some() {
                    let line: Vec<String> = sel.iter().map(|s| s.0.to_string()).collect();
                    eprintln!("ROUTE {il} {}", line.join(","));
                }
                if !noprefetch {
                    for &(e, _) in &sel {
                        for m in [ge, ue, de] { m.prefetch_expert(e, cfg.n_expert); }
                    }
                }
                let (ne, nf, lim) = (cfg.n_expert, cfg.n_ff_exp, cfg.clamp_exp[il]);
                let extra = ue.data.len() + de.data.len();
                let ex = |m: &Mat<'a>, e: usize, evict: bool| m.expert_opt_in(e, ne, evict, ge, extra);
                let (share, fixed) = self.share();
                let mats: Vec<[Mat<'a>; 3]> = sel.iter().map(|&(e, _)| [ge, ue, de].map(|m| ex(m, e, share == 0.0))).collect();
                let miss = |m: &[Mat<'a>; 3]| m.iter().any(|x| x.gpu.is_none());
                let n_miss = mats.iter().filter(|m| miss(m)).count();
                let mut left = (share * n_miss as f32).round() as usize;
                let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
                let tens = [ge, ue, de];
                for (m, &(e, w)) in mats.into_iter().zip(&sel) {
                    if miss(&m) && left > 0 {
                        left -= 1;
                        on_cpu.push((ge.expert_host(e, ne), ue.expert_host(e, ne), de.expert_host(e, ne), w));
                        continue;
                    }
                    let [g, u, d]: [Mat<'a>; 3] = std::array::from_fn(|i| {
                        if m[i].gpu.is_some() { return m[i]; }
                        let x = ex(tens[i], e, share == 0.0);
                        if x.gpu.is_some() { x } else { x.staged() }
                    });
                    on_gpu.push((g, u, d, w));
                }
                let gpu_side = || {
                    let t = std::time::Instant::now();
                    if on_gpu.is_empty() { return (vec![0f32; n], 0.0); }
                    let col = |i: usize| -> Vec<Mat<'a>> { on_gpu.iter().map(|x| [x.0, x.1, x.2][i]).collect() };
                    let dy = (lim > 0.0).then(|| swiglu_experts(&col(0), &col(1), &col(2), cur, 1, lim)).flatten();
                    let mix = match dy {
                        Some(dy) => {
                            let mut mix = vec![0f32; n];
                            for (x, d) in on_gpu.iter().zip(dy.chunks_exact(n)) {
                                for (m, v) in mix.iter_mut().zip(d) { *m += x.3 * v; }
                            }
                            mix
                        }
                        None => {
                            let k = on_gpu.len();
                            let gu_mats: Vec<Mat<'a>> = on_gpu.iter().flat_map(|x| [x.0, x.1]).collect();
                            let d_mats: Vec<Mat<'a>> = on_gpu.iter().map(|x| x.2).collect();
                            let gu_y = matvec_many(&gu_mats, cur, 0);
                            let mut acts = vec![0f32; k * nf];
                            for i in 0..k {
                                for j in 0..nf {
                                    acts[i * nf + j] = swiglu_clamp(gu_y[2 * i * nf + j], gu_y[(2 * i + 1) * nf + j], lim);
                                }
                            }
                            let dy = matvec_many(&d_mats, &acts, nf);
                            let mut mix = vec![0f32; n];
                            for (i, x) in on_gpu.iter().enumerate() {
                                for j in 0..n { mix[j] += x.3 * dy[i * n + j]; }
                            }
                            mix
                        }
                    };
                    (mix, t.elapsed().as_secs_f32())
                };
                let cpu_side = || {
                    let t = std::time::Instant::now();
                    if on_cpu.is_empty() { return (vec![0f32; n], 0.0); }
                    let mix = if lim > 1e-6 {
                        crate::hy4::forward::run_experts(&on_cpu, cur, lim, n)
                    } else {
                        let (mut g, mut u, mut d) = (vec![0f32; nf], vec![0f32; nf], vec![0f32; n]);
                        let mut mix = vec![0f32; n];
                        for &(ref gm, ref um, ref dm, w) in &on_cpu {
                            gm.matvec(cur, &mut g);
                            um.matvec(cur, &mut u);
                            for j in 0..nf { g[j] = swiglu_clamp(g[j], u[j], lim); }
                            dm.matvec(&g, &mut d);
                            for j in 0..n { mix[j] += w * d[j]; }
                        }
                        mix
                    };
                    (mix, t.elapsed().as_secs_f32())
                };
                let ((a, tg), (b, tc)) = if on_cpu.is_empty() || on_gpu.is_empty() {
                    (gpu_side(), cpu_side())
                } else {
                    rayon::join(gpu_side, cpu_side)
                };
                if !fixed && n_miss > 0 { self.balance(tg, tc); }
                for j in 0..n { out[j] += a[j] + b[j]; }
                self.tr("ffn_moe_out", il as i32, &out);
                // shared expert: plain silu (llama.cpp builds it with build_ffn, no clamp); batch gate + up in one round trip.
                let fs = nf * cfg.n_shared;
                let gu_s = matvec_many(&[*gsh, *ush], cur, 0);
                let g_s: Vec<f32> = (0..fs).map(|j| silu(gu_s[j]) * gu_s[fs + j]).collect();
                let mut d = vec![0f32; n];
                dsh.matvec(&g_s, &mut d);
                self.tr("ffn_shexp", il as i32, &d);
                for j in 0..n {
                    out[j] += d[j];
                }
            }
        }
        out
    }

    /// FFN for several tokens of one layer: each routed expert is loaded once and applied to every token that picked it,
    /// splitting misses adaptively between `swiglu_chunk` on GPU and parallel host execution on CPU.
    fn ffn_batch(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let batch = std::env::var("STRATA_GLM_BATCH").ok().as_deref() != Some("0");
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        let nt = curs.len();
        if let Ffn::Dense { gate, up, down } = &self.layers[il].ffn {
            if !batch {
                return curs.iter().map(|c| self.ffn(il, c)).collect();
            }
            let (n, nf) = (cfg.n_embd, cfg.n_ff);
            let mut flat = Vec::with_capacity(nt * n);
            for x in &xs { flat.extend_from_slice(x); }
            let gu = matvec_rows_sets(&[(*gate, 0), (*up, 0)], &flat, nt);
            let (gy, uy) = gu.split_at(nt * nf);
            let mut g = vec![0f32; nt * nf];
            for j in 0..g.len() { g[j] = silu(gy[j]) * uy[j]; }
            let gs: Vec<&[f32]> = g.chunks_exact(nf).collect();
            let dy = matvec_rows(down, &gs);
            return dy.chunks_exact(n).map(|r| r.to_vec()).collect();
        }
        let Ffn::Moe { gate_inp, bias, g: ge, u: ue, d: de, gsh, ush, dsh } = &self.layers[il].ffn else { unreachable!() };
        let (n, nf, ne, lim) = (cfg.n_embd, cfg.n_ff_exp, cfg.n_expert, cfg.clamp_exp[il]);
        let sels: Vec<Vec<(usize, f32)>> = if batch {
            let logits = matvec_rows(gate_inp, &xs);
            logits.chunks_exact(ne)
                .map(|row| route_sigmoid(row, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale))
                .collect()
        } else {
            curs.iter()
                .map(|c| {
                    let mut logits = vec![0f32; ne];
                    gate_inp.matvec(c, &mut logits);
                    route_sigmoid(&logits, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale)
                })
                .collect()
        };
        {
            let mut counts = self.route_counts.borrow_mut();
            for sel in &sels { for &(e, _) in sel { counts[il * ne + e] += 1; } }
        }
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() {
                by_e.entry(e).or_default().push((t, k));
            }
        }
        if std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            by_e.keys().collect::<Vec<_>>().par_iter().for_each(|&&e| {
                for m in [ge, ue, de] { m.prefetch_expert(e, ne); }
            });
        }
        if !batch {
            let mut ds: Vec<Vec<Vec<f32>>> = sels.iter().map(|s| vec![vec![]; s.len()]).collect();
            for (e, uses) in by_e {
                let (me_g, me_u, me_d) = (ge.expert(e, ne), ue.expert(e, ne), de.expert(e, ne));
                let (mut g, mut u) = (vec![0f32; nf], vec![0f32; nf]);
                for (t, k) in uses {
                    me_g.matvec(&curs[t], &mut g);
                    me_u.matvec(&curs[t], &mut u);
                    for j in 0..nf { g[j] = swiglu_clamp(g[j], u[j], lim); }
                    let mut d = vec![0f32; n];
                    me_d.matvec(&g, &mut d);
                    ds[t][k] = d;
                }
            }
            let fs = nf * cfg.n_shared;
            return curs.iter().enumerate().map(|(t, c)| {
                let mut out = vec![0f32; n];
                for (k, &(_, w)) in sels[t].iter().enumerate() {
                    for j in 0..n { out[j] += w * ds[t][k][j]; }
                }
                let (mut g, mut u) = (vec![0f32; fs], vec![0f32; fs]);
                gsh.matvec(c, &mut g);
                ush.matvec(c, &mut u);
                g.iter_mut().zip(&u).for_each(|(g, u)| *g = silu(*g) * u);
                let mut d = vec![0f32; n];
                dsh.matvec(&g, &mut d);
                for j in 0..n { out[j] += d[j]; }
                out
            }).collect();
        }
        let extra = ue.data.len() + de.data.len();
        let ex = |m: &Mat<'a>, e: usize, evict: bool| m.expert_opt_in(e, ne, evict, ge, extra);
        let tens = [ge, ue, de];
        let (share, fixed) = self.share();
        let mats: Vec<(usize, [Mat<'a>; 3])> = by_e.keys().map(|&e| (e, tens.map(|m| ex(m, e, share == 0.0)))).collect();
        let miss = |m: &[Mat<'a>; 3]| m.iter().any(|x| x.gpu.is_none());
        let n_miss = mats.iter().filter(|m| miss(&m.1)).count();
        let mut left = (share * n_miss as f32).round() as usize;
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for (e, m) in mats {
            if miss(&m) && left > 0 {
                left -= 1;
                on_cpu.push((e, tens.map(|t| t.expert_host(e, ne))));
                continue;
            }
            on_gpu.push((e, std::array::from_fn::<Mat<'a>, 3, _>(|i| {
                if m[i].gpu.is_some() { return m[i]; }
                let x = ex(tens[i], e, share == 0.0);
                if x.gpu.is_some() { x } else { x.staged() }
            })));
        }
        let rows_of = |e: usize| -> Vec<&[f32]> { by_e[&e].iter().map(|&(t, _)| xs[t]).collect() };
        let swiglu_rows_e = |g: &Mat<'a>, u: &Mat<'a>, d: &Mat<'a>, rxs: &[&[f32]]| -> Vec<f32> {
            let rn = rxs.len();
            let (gy, uy) = if g.gpu.is_some() && u.gpu.is_some() {
                let mut flat_r = Vec::with_capacity(rn * n);
                for r in rxs { flat_r.extend_from_slice(r); }
                let both = matvec_rows_sets(&[(*g, 0), (*u, 0)], &flat_r, rn);
                let (a, b) = both.split_at(rn * nf);
                (a.to_vec(), b.to_vec())
            } else {
                (matvec_rows(g, rxs), matvec_rows(u, rxs))
            };
            let mut act = vec![0f32; rn * nf];
            for j in 0..act.len() { act[j] = swiglu_clamp(gy[j], uy[j], lim); }
            let gs: Vec<&[f32]> = act.chunks_exact(nf).collect();
            matvec_rows(d, &gs)
        };
        let mut flat_xs = Vec::with_capacity(nt * n);
        for x in &xs { flat_xs.extend_from_slice(x); }
        let gpu = || {
            let t = std::time::Instant::now();
            if on_gpu.is_empty() { return (vec![], None, 0.0); }
            if lim > 0.0 {
                let col = |i: usize| -> Vec<Mat<'a>> { on_gpu.iter().map(|g| g.1[i]).collect() };
                let pairs: Vec<Vec<(usize, usize, f32)>> = on_gpu.iter().map(|(e, _)| by_e[e].iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                if let Some(sum) = swiglu_chunk(&col(0), &col(1), &col(2), &pairs, &flat_xs, cfg.n_used, lim) {
                    return (vec![], Some(sum), t.elapsed().as_secs_f32());
                }
            }
            let out: Vec<(usize, Vec<f32>)> = on_gpu.iter().map(|(e, [g, u, d])| (*e, swiglu_rows_e(g, u, d, &rows_of(*e)))).collect();
            (out, None, t.elapsed().as_secs_f32())
        };
        let cpu = || {
            let t = std::time::Instant::now();
            let out: Vec<(usize, Vec<f32>)> = on_cpu.par_iter().map(|(e, [g, u, d])| (*e, swiglu_rows_e(g, u, d, &rows_of(*e)))).collect();
            (out, t.elapsed().as_secs_f32())
        };
        let ((a, gsum, tg), (b, tc)) = if on_cpu.is_empty() || on_gpu.is_empty() {
            (gpu(), cpu())
        } else {
            rayon::join(gpu, cpu)
        };
        if !fixed && n_miss > 0 { self.balance(tg, tc); }
        let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
        for (e, dy) in a.iter().chain(&b) {
            for (&(t, k), d) in by_e[e].iter().zip(dy.chunks_exact(n)) { ds[t][k] = d; }
        }
        // Shared expert runs plain silu (no clamp), with gate and up batched via `matvec_rows_sets`.
        let fs = nf * cfg.n_shared;
        let sgu = matvec_rows_sets(&[(*gsh, 0), (*ush, 0)], &flat_xs, nt);
        let (sg, su) = sgu.split_at(nt * fs);
        let mut sg_act = vec![0f32; nt * fs];
        for j in 0..sg_act.len() { sg_act[j] = silu(sg[j]) * su[j]; }
        let sgs: Vec<&[f32]> = sg_act.chunks_exact(fs).collect();
        let shared = matvec_rows(dsh, &sgs);
        (0..nt).into_par_iter().map(|t| {
            let mut out = vec![0f32; n];
            if let Some(g) = &gsum {
                out.copy_from_slice(&g[t * n..(t + 1) * n]);
            }
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]).filter(|(d, _)| !d.is_empty()) {
                for j in 0..n { out[j] += w * d[j]; }
            }
            for j in 0..n { out[j] += shared[t * n + j]; }
            out
        }).collect()
    }

    /// Layer-major pass over a chunk of prompt tokens (no logits).
    fn prefill_chunk(&mut self, toks: &[u32]) {
        let n = self.cfg.n_embd;
        assert!(self.toks.len() + toks.len() <= max_ctx(&self.cfg), "GLM context is limited to {} tokens ", max_ctx(&self.cfg));
        self.toks.extend_from_slice(toks);
        let mut xs: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| {
                let mut emb = vec![0f32; n];
                self.tok_embd.row_into(t as usize, &mut emb);
                (0..4).flat_map(|_| emb.iter().cloned()).collect()
            })
            .collect();
        let batch = std::env::var("STRATA_GLM_BATCH").ok().as_deref() != Some("0");
        let (eps, nl) = (self.cfg.eps, self.cfg.n_layer);
        let t0 = std::time::Instant::now();
        for il in 0..nl {
            let as_ = if batch { self.hc_mix_batch(&self.layers[il].hc_attn, &xs) } else { xs.iter().map(|x| self.hc_mix(&self.layers[il].hc_attn, x)).collect() };
            let attn_norm = &self.layers[il].attn_norm;
            let nrms_a: Vec<Vec<f32>> = xs.par_iter().zip(&as_).map(|(x, a)| {
                let (mut cur, mut nrm) = (vec![0f32; n], vec![0f32; n]);
                hc_collapse(x, &a.pre, &mut cur);
                rms_norm_w(&cur, attn_norm, eps, &mut nrm);
                nrm
            }).collect();
            let atts = if batch && xs.len() > 1 {
                match self.cfg.kind[il] {
                    LayerKind::Kda => self.kda_batch(il, &nrms_a),
                    LayerKind::Dsa => self.dsa_batch(il, &nrms_a),
                }
            } else {
                nrms_a.iter().map(|nrm| match self.cfg.kind[il] {
                    LayerKind::Kda => self.kda(il, nrm),
                    LayerKind::Dsa => self.dsa(il, nrm),
                }).collect()
            };
            xs.par_iter_mut().zip(&as_).zip(&atts).for_each(|((x, a), att)| {
                let mut x2 = vec![0f32; 4 * n];
                hc_post(att, x, a, &mut x2);
                *x = x2;
            });
            let fs = if batch { self.hc_mix_batch(&self.layers[il].hc_ffn, &xs) } else { xs.iter().map(|x| self.hc_mix(&self.layers[il].hc_ffn, x)).collect() };
            let ffn_norm = &self.layers[il].ffn_norm;
            let nrms_f: Vec<Vec<f32>> = xs.par_iter().zip(&fs).map(|(x, f)| {
                let (mut cur, mut nrm) = (vec![0f32; n], vec![0f32; n]);
                hc_collapse(x, &f.pre, &mut cur);
                rms_norm_w(&cur, ffn_norm, eps, &mut nrm);
                nrm
            }).collect();
            let ffs = self.ffn_batch(il, &nrms_f);
            xs.par_iter_mut().zip(&fs).zip(&ffs).for_each(|((x, f), ff)| {
                let mut x2 = vec![0f32; 4 * n];
                hc_post(ff, x, f, &mut x2);
                *x = x2;
            });
        }
        if std::env::var_os("STRATA_GLM_PROF").is_some() {
            eprintln!("PROF chunk {} toks, now {} total {:.0}ms", toks.len(), self.toks.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// Feed one token at the next position; returns logits.
    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.step_opt(tok, true)
    }

    /// Feed prompt tokens; only the last one computes logits.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let chunk: usize = std::env::var("STRATA_GLM_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        if toks.is_empty() {
            return vec![];
        }
        let (head, last) = toks.split_at(toks.len() - 1);
        if chunk > 1 {
            for c in head.chunks(chunk) {
                self.prefill_chunk(c);
                crate::term::prefilled(c.len());
            }
        } else {
            for &t in head {
                self.step_opt(t, false);
            }
        }
        let out = self.step_opt(last[0], true);
        self.preload_hot();
        out
    }

    fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let n = self.cfg.n_embd;
        assert!(self.toks.len() < max_ctx(&self.cfg), "GLM context is limited to {} tokens ", max_ctx(&self.cfg));
        self.toks.push(tok);
        let mut emb = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut emb);
        let mut x: Vec<f32> = (0..4).flat_map(|_| emb.iter().cloned()).collect();
        self.tr("hc_init", -1, &x);
        let (mut cur, mut nrm) = (vec![0f32; n], vec![0f32; n]);
        let (mut prof, tstep) = ([0f64; 2], std::time::Instant::now());
        for il in 0..self.cfg.n_layer {
            let a = self.hc_mix(&self.layers[il].hc_attn, &x);
            hc_collapse(&x, &a.pre, &mut cur);
            self.tr("hc_attn_pre", il as i32, &cur);
            rms_norm_w(&cur, &self.layers[il].attn_norm, self.cfg.eps, &mut nrm);
            self.tr("attn_norm", il as i32, &nrm);
            let t0 = std::time::Instant::now();
            let att = match self.cfg.kind[il] {
                LayerKind::Kda => self.kda(il, &nrm),
                LayerKind::Dsa => self.dsa(il, &nrm),
            };
            prof[0] += t0.elapsed().as_secs_f64();
            self.tr("attn_out", il as i32, &att);
            let mut x2 = vec![0f32; 4 * n];
            hc_post(&att, &x, &a, &mut x2);
            x = x2;
            self.tr("hc_attn_post", il as i32, &x);
            let f = self.hc_mix(&self.layers[il].hc_ffn, &x);
            hc_collapse(&x, &f.pre, &mut cur);
            self.tr("hc_ffn_pre", il as i32, &cur);
            rms_norm_w(&cur, &self.layers[il].ffn_norm, self.cfg.eps, &mut nrm);
            self.tr("ffn_norm", il as i32, &nrm);
            let t1 = std::time::Instant::now();
            let ff = self.ffn(il, &nrm);
            prof[1] += t1.elapsed().as_secs_f64();
            self.tr("ffn_out", il as i32, &ff);
            let mut x2 = vec![0f32; 4 * n];
            hc_post(&ff, &x, &f, &mut x2);
            x = x2;
            self.tr("l_out", il as i32, &x);
        }
        if std::env::var_os("STRATA_GLM_PROF").is_some() {
            let l = &crate::deepseek::mat::EX_LOOKUPS;
            let (h, m) = (l[0].swap(0, std::sync::atomic::Ordering::Relaxed), l[1].swap(0, std::sync::atomic::Ordering::Relaxed));
            let di = crate::deepseek::mat::dev_info();
            eprintln!("PROF tok{} total {:.0}ms attn {:.0}ms ffn {:.0}ms expert-cache hit {h} miss {m} gpu {di:?}", self.toks.len(), tstep.elapsed().as_secs_f64() * 1e3, prof[0] * 1e3, prof[1] * 1e3);
        }
        if !want {
            return vec![];
        }
        hc_collapse(&x, &[0.25; 4], &mut cur);
        self.tr("hc_head", -1, &cur);
        rms_norm_w(&cur, &self.out_norm, self.cfg.eps, &mut nrm);
        self.tr("result_norm", -1, &nrm);
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.out_w.matvec(&nrm, &mut logits);
        self.tr("result_output", -1, &logits);
        logits
    }
}

/// Sigmoid router: probs = sigmoid(logit); pick top n_used by probs+bias (ties to the lower index);
/// weights = probs[sel], normalised by their sum (clamped like ggml), then scaled.
pub fn route_sigmoid(logits: &[f32], bias: &[f32], n_used: usize, norm: bool, scale: f32) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| (probs[b] + bias[b]).partial_cmp(&(probs[a] + bias[a])).unwrap().then(a.cmp(&b)));
    idx.truncate(n_used);
    let sum = idx.iter().map(|&i| probs[i]).sum::<f32>().max(6.103515625e-5);
    idx.into_iter().map(|i| (i, if norm { probs[i] / sum } else { probs[i] } * scale)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn host_f32<'a>(buf: &'a [u8], rows: usize, cols: usize, cpu: bool) -> Mat<'a> {
        assert_eq!(buf.len(), rows * cols * 4);
        Mat { data: buf, ty: GgmlType::F32, rows, cols, cpu, gpu: None, scale: 1.0 }
    }

    fn det_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|i| (((i * 37 + seed * 13 + 7) % 97) as f32 - 48.0) * scale).collect()
    }

    #[test]
    fn router_picks_by_bias_weights_by_prob() {
        let mut logits = vec![-5.0; 8];
        logits[2] = 2.0;
        logits[6] = 1.0;
        let mut bias = vec![0.0; 8];
        bias[4] = 5.0;
        let r = route_sigmoid(&logits, &bias, 3, true, 2.5);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![4, 2, 6]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 2.5).abs() < 1e-5);
        assert!(r[0].1 < r[1].1); // expert 4 won on bias only, its prob is tiny
    }

    #[test]
    fn l2_norm_unit_and_floor() {
        let mut v = vec![3.0, 4.0];
        l2_norm(&mut v, 1e-6);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
        let mut z = vec![0.0; 4];
        l2_norm(&mut z, 1e-6);
        assert_eq!(z, vec![0.0; 4]);
    }

    #[test]
    fn batched_kda_and_dsa_match_single_token_step() {
        let (n, nh, hd, ck) = (8, 2, 4, 2);
        let di = nh * hd;
        let (ql, kl, kd, vd) = (4, 4, 4, 4);
        let (nih, idx_hd, kpool, idx_top_k) = (2, 2, 2, 4);
        let (n_vocab, n_ff, n_exp, n_used, n_ff_exp) = (10, 6, 4, 2, 4);
        let cfg = GlmConfig {
            n_layer: 2,
            n_layer_file: 2,
            n_embd: n,
            n_head: nh,
            n_vocab,
            n_ff,
            n_dense: 1,
            eps: 1e-5,
            kda_eps: 1e-6,
            kind: vec![LayerKind::Kda, LayerKind::Dsa],
            conv_k: ck,
            kda_head_dim: hd,
            gate_lower_bound: -5.0,
            q_lora: ql,
            kv_lora: kl,
            k_mla: kd,
            v_mla: vd,
            idx_n_head: nih,
            idx_head_dim: idx_hd,
            idx_top_k,
            n_ctx_train: 64,
            kpool,
            hc_n: 4,
            hc_eps: 1e-5,
            hc_iters: 2,
            n_expert: n_exp,
            n_used,
            n_ff_exp,
            n_ff_shexp: n_ff_exp,
            n_shared: 1,
            weights_norm: true,
            weights_scale: 2.5,
            clamp_exp: vec![7.0, 7.0],
            clamp_shexp: vec![0.0, 0.0],
            n_nextn: 0,
        };
        let blobs: Vec<Vec<u8>> = (0..32).map(|s| f32_bytes(&det_vec(1024, s + 1, 0.03))).collect();
        let make_hc = |s: usize| Hcw {
            f: host_f32(&blobs[s][..24 * (4 * n) * 4], 24, 4 * n, false),
            base: det_vec(24, s + 100, 0.02),
            scale: vec![0.1, 0.1, 0.1],
        };
        let make_model = || {
            let l0 = Layer {
                attn_norm: vec![1.0; n],
                ffn_norm: vec![1.0; n],
                hc_attn: make_hc(0),
                hc_ffn: make_hc(1),
                mixer: Mixer::Kda(Kda {
                    wq: host_f32(&blobs[2][..di * n * 4], di, n, false),
                    wk: host_f32(&blobs[3][..di * n * 4], di, n, false),
                    wv: host_f32(&blobs[4][..di * n * 4], di, n, false),
                    wo: host_f32(&blobs[5][..n * di * 4], n, di, false),
                    conv: [det_vec(di * ck, 6, 0.05), det_vec(di * ck, 7, 0.05), det_vec(di * ck, 8, 0.05)],
                    dt_b: det_vec(di, 9, 0.02),
                    a: vec![0.5; nh],
                    beta: host_f32(&blobs[6][..nh * n * 4], nh, n, false),
                    f_a: host_f32(&blobs[7][..hd * n * 4], hd, n, false),
                    f_b: host_f32(&blobs[8][..di * hd * 4], di, hd, false),
                    g_a: host_f32(&blobs[9][..hd * n * 4], hd, n, false),
                    g_b: host_f32(&blobs[10][..di * hd * 4], di, hd, false),
                    norm: vec![1.0; hd],
                }),
                ffn: Ffn::Dense {
                    gate: host_f32(&blobs[11][..n_ff * n * 4], n_ff, n, false),
                    up: host_f32(&blobs[12][..n_ff * n * 4], n_ff, n, false),
                    down: host_f32(&blobs[13][..n * n_ff * 4], n, n_ff, false),
                },
            };
            let l1 = Layer {
                attn_norm: vec![1.0; n],
                ffn_norm: vec![1.0; n],
                hc_attn: make_hc(14),
                hc_ffn: make_hc(15),
                mixer: Mixer::Dsa(Dsa {
                    q_a: host_f32(&blobs[16][..ql * n * 4], ql, n, false),
                    q_a_norm: vec![1.0; ql],
                    q_b: host_f32(&blobs[17][..(nh * kd) * ql * 4], nh * kd, ql, false),
                    kv_a: host_f32(&blobs[18][..kl * n * 4], kl, n, false),
                    kv_a_norm: vec![1.0; kl],
                    k_b: host_f32(&blobs[19][..(nh * kl) * kd * 4], nh * kl, kd, false),
                    v_b: host_f32(&blobs[20][..(nh * vd) * kl * 4], nh * vd, kl, false),
                    wo: host_f32(&blobs[21][..n * (nh * vd) * 4], n, nh * vd, false),
                    ix_k: host_f32(&blobs[22][..idx_hd * n * 4], idx_hd, n, false),
                    ix_qb: host_f32(&blobs[23][..(nih * idx_hd) * ql * 4], nih * idx_hd, ql, false),
                    ix_proj: host_f32(&blobs[24][..nih * n * 4], nih, n, false),
                    ix_gate: host_f32(&blobs[25][..idx_hd * n * 4], idx_hd, n, false),
                    ix_kn_w: vec![1.0; idx_hd],
                    ix_kn_b: vec![0.0; idx_hd],
                    ix_ape: det_vec(kpool * idx_hd, 26, 0.03),
                }),
                ffn: Ffn::Moe {
                    gate_inp: host_f32(&blobs[27][..n_exp * n * 4], n_exp, n, false),
                    bias: det_vec(n_exp, 28, 0.01),
                    g: host_f32(&blobs[29][..(n_exp * n_ff_exp) * n * 4], n_exp * n_ff_exp, n, true),
                    u: host_f32(&blobs[30][..(n_exp * n_ff_exp) * n * 4], n_exp * n_ff_exp, n, true),
                    d: host_f32(&blobs[31][..(n_exp * n) * n_ff_exp * 4], n_exp * n, n_ff_exp, true),
                    gsh: host_f32(&blobs[29][..n_ff_exp * n * 4], n_ff_exp, n, false),
                    ush: host_f32(&blobs[30][..n_ff_exp * n * 4], n_ff_exp, n, false),
                    dsh: host_f32(&blobs[31][..n * n_ff_exp * 4], n, n_ff_exp, false),
                },
            };
            GlmModel {
                cfg: cfg.clone(),
                tok_embd: host_f32(&blobs[0][..n_vocab * n * 4], n_vocab, n, false),
                out_norm: vec![1.0; n],
                out_w: host_f32(&blobs[1][..n_vocab * n * 4], n_vocab, n, false),
                layers: vec![l0, l1],
                state: vec![State::default(), State::default()],
                toks: vec![],
                trace: false,
                last_routes: std::cell::RefCell::new(vec![vec![]; 2]),
                route_counts: std::cell::RefCell::new(vec![0; 2 * n_exp]),
                cpu_share: std::cell::Cell::new(0.5),
            }
        };
        let prompt = [1u32, 3, 5, 2, 7, 4, 6]; // 7 tokens: crosses idx_top_k=4 with kpool=2
        let mut batched = make_model();
        batched.prefill_chunk(&prompt[..prompt.len() - 1]);
        let l_batched = batched.step_opt(*prompt.last().unwrap(), true);

        let mut serial = make_model();
        for &t in &prompt[..prompt.len() - 1] {
            serial.step_opt(t, false);
        }
        let l_serial = serial.step_opt(*prompt.last().unwrap(), true);

        assert_eq!(l_batched.len(), l_serial.len());
        for (i, (a, b)) in l_batched.iter().zip(&l_serial).enumerate() {
            assert!((a - b).abs() < 1e-5, "logit[{i}] mismatch: batched={a} vs serial={b}");
        }
        assert_eq!(batched.state[0].s.len(), serial.state[0].s.len());
        for (i, (a, b)) in batched.state[0].s.iter().zip(&serial.state[0].s).enumerate() {
            assert!((a - b).abs() < 1e-6, "kda state[{i}] mismatch: {a} vs {b}");
        }
        batched.balance(0.8, 0.2);
        assert!(batched.cpu_share.get() > 0.5);
    }
}
