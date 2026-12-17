//! Context-lookup speculative decoding (port of `llama.cpp` `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`,
//! `ngram-mod`, and `ngram-cache` with static/dynamic lookup caches).
//!
//! All drafting runs on the CPU in microseconds with zero VRAM overhead, producing draft token sequences that
//! `GpuModel::ngram_spec_step` verifies in a single batched forward pass on the GPU.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub const LLAMA_TOKEN_NULL: i32 = -1;
pub const LLAMA_NGRAM_MIN: usize = 1;
pub const LLAMA_NGRAM_MAX: usize = 4;
pub const LLAMA_NGRAM_STATIC: usize = 2;

const LCG_FACTOR: u32 = 2654435761;
const COMMON_NGRAM_MAX_VALUES: usize = 4;
const COMMON_NGRAM_HASH_MAP_SIZE: usize = 262_144;
const COMMON_NGRAM_MAX_VALUE_COUNT: u16 = 16_380;

const DRAFT_MIN_SAMPLE_SIZE_LAX: [i32; LLAMA_NGRAM_MAX] = [2, 2, 1, 1];
const DRAFT_MIN_PERCENT_LAX: [i32; LLAMA_NGRAM_MAX] = [66, 50, 50, 50];
const DRAFT_MIN_SAMPLE_SIZE_STRICT: [i32; LLAMA_NGRAM_MAX] = [4, 3, 2, 2];
const DRAFT_MIN_PERCENT_STRICT: [i32; LLAMA_NGRAM_MAX] = [75, 66, 66, 66];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecType {
    None,
    Suffix,
    NgramSimple,
    NgramMapK,
    NgramMapK4v,
    NgramMod,
    NgramCache,
}

impl SpecType {
    pub fn parse_list(s: &str) -> anyhow::Result<Vec<SpecType>> {
        let mut out = Vec::new();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let ty = match part {
                "none" => return Ok(vec![]),
                "suffix" => SpecType::Suffix,
                "ngram-simple" => SpecType::NgramSimple,
                "ngram-map-k" => SpecType::NgramMapK,
                "ngram-map-k4v" => SpecType::NgramMapK4v,
                "ngram-mod" => SpecType::NgramMod,
                "ngram-cache" => SpecType::NgramCache,
                other => anyhow::bail!(
                    "unknown --spec-type {other:?} (expected: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache)"
                ),
            };
            if !out.contains(&ty) {
                out.push(ty);
            }
        }
        Ok(out)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SpecType::None => "none",
            SpecType::Suffix => "suffix",
            SpecType::NgramSimple => "ngram-simple",
            SpecType::NgramMapK => "ngram-map-k",
            SpecType::NgramMapK4v => "ngram-map-k4v",
            SpecType::NgramMod => "ngram-mod",
            SpecType::NgramCache => "ngram-cache",
        }
    }
}

#[derive(Debug, Clone)]
pub struct NgramConfig {
    pub types: Vec<SpecType>,
    pub draft_max: usize,
    pub size_n: usize,
    pub size_m: usize,
    pub min_hits: u16,
    pub mod_n_match: usize,
    pub mod_n_min: usize,
    pub lookup_cache_static: Option<PathBuf>,
    pub lookup_cache_dynamic: Option<PathBuf>,
    /// Target model vocabulary size (0 = unchecked). Tokens >= `n_vocab` are filtered from caches and drafts.
    pub n_vocab: usize,
}

impl Default for NgramConfig {
    fn default() -> Self {
        Self {
            types: Vec::new(),
            draft_max: 16,
            size_n: 12,
            size_m: 48,
            min_hits: 1,
            mod_n_match: 24,
            mod_n_min: 4,
            lookup_cache_static: None,
            lookup_cache_dynamic: None,
            n_vocab: 0,
        }
    }
}

impl NgramConfig {
    pub fn is_enabled(&self) -> bool {
        !self.types.is_empty() && self.draft_max > 0
    }
}

// ---------------------------------------------------------------------------
// 1. N-gram Simple (`common_ngram_simple_draft` in `llama.cpp`)
// ---------------------------------------------------------------------------

pub fn ngram_simple_draft(tokens: &[u32], sampled: u32, size_n: usize, size_m: usize, draft_max: usize) -> Vec<u32> {
    ngram_simple_draft_eos(tokens, sampled, size_n, size_m, draft_max, &[])
}

pub fn ngram_simple_draft_eos(
    tokens: &[u32],
    sampled: u32,
    size_n: usize,
    size_m: usize,
    draft_max: usize,
    eos: &[u32],
) -> Vec<u32> {
    let cur_len = tokens.len();
    let n = size_n.max(1);
    let m = size_m.max(1);
    if cur_len <= n + 1 || draft_max == 0 {
        return Vec::new();
    }
    let pat_prefix = &tokens[cur_len + 1 - n..cur_len];
    let first_tok = if n == 1 { sampled } else { pat_prefix[0] };

    // Search backwards from `cur_len - n - 1` down to `1` (matching llama.cpp's `j > 0` loop).
    // If a candidate window crosses an EOS/turn token (such as `<|im_end|>` at the end of a user turn),
    // remember it as a fallback and keep searching for an earlier clean match.
    let Some(start_j) = cur_len.checked_sub(n + 1) else {
        return Vec::new();
    };
    let mut match_pos = 0usize;
    let mut fallback_pos = 0usize;
    for j in (1..=start_j).rev() {
        if tokens[j + n - 1] == sampled && tokens[j] == first_tok && tokens[j..j + n - 1] == *pat_prefix {
            let avail = cur_len.saturating_sub(j + n);
            let take = m.min(avail).min(draft_max);
            if !eos.is_empty() && tokens[j + n..j + n + take].iter().any(|t| eos.contains(t)) {
                if fallback_pos == 0 {
                    fallback_pos = j;
                }
                continue;
            }
            match_pos = j;
            break;
        }
    }
    if match_pos == 0 {
        match_pos = fallback_pos;
    }
    if match_pos == 0 {
        return Vec::new();
    }
    let avail = cur_len.saturating_sub(match_pos + n);
    let copy_max = m.min(avail);
    if copy_max < n.min(draft_max) {
        return Vec::new();
    }
    let take = copy_max.min(draft_max);
    tokens[match_pos + n..match_pos + n + take].to_vec()
}

/// Multi-order rolling suffix matcher (n = 16 -> 4, plus unanimous-repeat n = 3) returning `(draft, matched_n)`.
pub fn suffix_draft_with_order(tokens: &[u32], sampled: u32, max_draft: usize, eos: &[u32]) -> (Vec<u32>, usize) {
    let cur_len = tokens.len();
    if max_draft == 0 || cur_len < 6 { return (Vec::new(), 0); }
    const ORDERS: [usize; 5] = [16, 12, 8, 6, 4];
    let p1 = tokens[cur_len - 1];
    let p2 = tokens[cur_len - 2];
    let mut clean: [Option<(usize, usize, usize)>; 5] = [None; 5];
    let mut fallback: [Option<(usize, usize, usize)>; 5] = [None; 5];
    let mut hits3 = [0usize; 2];
    let mut nh3 = 0usize;
    let check_hit3 = cur_len > 10 && max_draft >= 4;

    // Single backward scan replacing 6 full scans across n = [16, 12, 8, 6, 4] and n = 3:
    // every order >= 3 shares the 3-token suffix [p2, p1, sampled].
    for end in (3..=cur_len - 2).rev() {
        if tokens[end] != sampled || tokens[end - 1] != p1 || tokens[end - 2] != p2 { continue; }
        if check_hit3 && end <= cur_len - 5 && nh3 < 2 {
            hits3[nh3] = end + 1;
            nh3 += 1;
        }
        let max_d = 16.min(end).min(cur_len);
        let mut ml = 3usize;
        while ml < max_d && tokens[end - ml] == tokens[cur_len - ml] {
            ml += 1;
        }
        if ml < 4 { continue; }
        let avail = cur_len - 1 - end;
        let copy_max = 48.min(avail);
        let take = copy_max.min(max_draft);
        for (idx, &n) in ORDERS.iter().enumerate() {
            if ml < n || end < n || cur_len <= n + 1 { continue; }
            if clean[idx].is_some() { continue; }
            if !eos.is_empty() && tokens[end + 1..end + 1 + take].iter().any(|t| eos.contains(t)) {
                if fallback[idx].is_none() {
                    fallback[idx] = Some((end, take, copy_max));
                }
            } else {
                clean[idx] = Some((end, take, copy_max));
            }
        }
        if clean[0].is_some() { break; }
    }

    for (idx, &n) in ORDERS.iter().enumerate() {
        if cur_len <= n + 1 { continue; }
        if let Some((end, take, copy_max)) = clean[idx].or(fallback[idx]) {
            if copy_max >= n.min(max_draft) && take >= n.min(4).min(max_draft) {
                return (tokens[end + 1..end + 1 + take].to_vec(), n);
            }
        }
    }
    if check_hit3 && nh3 == 2 && hits3[0] + 4 <= cur_len && hits3[1] + 4 <= cur_len {
        let avail = (cur_len - hits3[0]).min(cur_len - hits3[1]).min(max_draft);
        let same = (0..avail).take_while(|&i| tokens[hits3[0] + i] == tokens[hits3[1] + i]).count();
        if same >= 4 {
            return (tokens[hits3[0]..hits3[0] + same].to_vec(), 3);
        }
    }
    (Vec::new(), 0)
}

// ---------------------------------------------------------------------------
// 2. N-gram Map (`common_ngram_map` in `llama.cpp`: `ngram-map-k` & `ngram-map-k4v`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct NgramMapValue {
    value_idx: usize,
    value_num: u16,
    n_accepted: i16,
}

#[derive(Debug, Clone)]
struct NgramMapKey {
    key_idx: usize,
    stat_idx: usize,
    key_num: u16,
    values: [NgramMapValue; COMMON_NGRAM_MAX_VALUES],
}

#[derive(Debug, Clone)]
pub struct NgramMap {
    size_key: usize,
    size_value: usize,
    key_only: bool,
    min_hits: u16,
    keys: Vec<NgramMapKey>,
    size_last_begin: usize,
    last_draft_created: bool,
    last_draft_key_idx: usize,
    last_draft_value_idx: usize,
    idx_last_check: usize,
    key_map: Vec<u32>,
    key_map_last_idx: usize,
}

fn ngram_map_hash(tokens: &[u32]) -> u32 {
    let mut hash = 0u32;
    for &t in tokens {
        hash = hash.wrapping_mul(LCG_FACTOR).wrapping_add(t);
    }
    hash
}

impl NgramMap {
    pub fn new(size_key: usize, size_value: usize, key_only: bool, min_hits: u16) -> Self {
        Self {
            size_key: size_key.max(1),
            size_value: size_value.max(1),
            key_only,
            min_hits: min_hits.max(1),
            keys: Vec::new(),
            size_last_begin: 0,
            last_draft_created: false,
            last_draft_key_idx: 0,
            last_draft_value_idx: 0,
            idx_last_check: 0,
            key_map: vec![0; COMMON_NGRAM_HASH_MAP_SIZE],
            key_map_last_idx: 0,
        }
    }

    pub fn begin(&mut self, tokens: &[u32]) {
        let size_begin = tokens.len();
        let mut idx_begin_cleanup = self.size_last_begin;
        if idx_begin_cleanup > size_begin {
            idx_begin_cleanup = size_begin.saturating_sub(self.size_key + self.size_value);
        }
        if !self.key_map.is_empty() && size_begin < self.idx_last_check {
            for entry in &mut self.key_map {
                if *entry != 0 && (*entry as usize) >= idx_begin_cleanup {
                    *entry = 0;
                }
            }
            self.key_map_last_idx = idx_begin_cleanup.saturating_sub(1);
        }
        if size_begin < self.idx_last_check && !self.keys.is_empty() {
            let key_only = self.key_only;
            self.keys.retain_mut(|key| {
                if key.key_idx >= idx_begin_cleanup {
                    return false;
                }
                if key_only {
                    return true;
                }
                for j in (0..COMMON_NGRAM_MAX_VALUES).rev() {
                    if key.values[j].value_idx != 0 && key.values[j].value_idx >= idx_begin_cleanup {
                        for k in j..COMMON_NGRAM_MAX_VALUES - 1 {
                            key.values[k] = key.values[k + 1];
                        }
                        key.values[COMMON_NGRAM_MAX_VALUES - 1] = NgramMapValue::default();
                    }
                }
                key.values[0].value_idx != 0
            });
        }
        self.idx_last_check = size_begin;
        self.size_last_begin = size_begin;
    }

    pub fn draft(&mut self, inp: &[u32], sampled: u32, draft_max: usize) -> Vec<u32> {
        self.last_draft_created = false;
        self.last_draft_key_idx = 0;
        self.last_draft_value_idx = 0;

        let cur_len = inp.len();
        let n = self.size_key;
        let m = self.size_value;
        if cur_len < 2 * n + m || draft_max == 0 {
            return Vec::new();
        }
        if self.idx_last_check > cur_len || self.size_last_begin > cur_len {
            self.begin(inp);
        }
        self.idx_last_check = cur_len;

        let mut key_tokens = Vec::with_capacity(n);
        key_tokens.extend_from_slice(&inp[cur_len + 1 - n..cur_len]);
        key_tokens.push(sampled);

        let mut match_pos = 0usize;
        if !self.key_map.is_empty() {
            let idx_hash = (ngram_map_hash(&key_tokens) as usize) % self.key_map.len();
            let idx_key = self.key_map[idx_hash] as usize;
            if idx_key != 0 && idx_key + n + m + 1 < cur_len && inp[idx_key..idx_key + n] == key_tokens[..] {
                match_pos = idx_key;
            }
        }
        if match_pos == 0 && self.size_last_begin > n + m + 1 {
            let hi = self.size_last_begin - n - m - 1;
            for j in (self.key_map_last_idx + 1..=hi).rev() {
                if inp[j..j + n] == key_tokens[..] {
                    match_pos = j;
                    break;
                }
            }
        }
        if match_pos == 0 && cur_len > n + m + 1 {
            let hi = cur_len - n - m - 1;
            let lo = self.size_last_begin.max(self.key_map_last_idx);
            if hi > lo {
                for j in (lo + 1..=hi).rev() {
                    if inp[j..j + n] == key_tokens[..] {
                        match_pos = j;
                        break;
                    }
                }
            }
        }

        if !self.key_map.is_empty() {
            if self.size_last_begin > n + m + 1 {
                let hi = self.size_last_begin - n - m - 1;
                for j in (self.key_map_last_idx + 1..=hi).rev() {
                    let idx_hash = (ngram_map_hash(&inp[j..j + n]) as usize) % self.key_map.len();
                    if self.key_map[idx_hash] == 0 {
                        self.key_map[idx_hash] = j as u32;
                    }
                }
            }
            if cur_len > n + m + 1 {
                let hi = cur_len - n - m - 1;
                let lo = self.size_last_begin.max(self.key_map_last_idx);
                if hi > lo {
                    for j in (lo + 1..=hi).rev() {
                        let idx_hash = (ngram_map_hash(&inp[j..j + n]) as usize) % self.key_map.len();
                        if self.key_map[idx_hash] == 0 {
                            self.key_map[idx_hash] = j as u32;
                        }
                    }
                }
                self.key_map_last_idx = self.key_map_last_idx.max(hi);
            }
        }

        if match_pos == 0 {
            return Vec::new();
        }

        let mut key_offset = self.keys.len();
        for (i, k) in self.keys.iter().enumerate() {
            if k.key_idx + n <= inp.len() && inp[k.key_idx..k.key_idx + n] == key_tokens[..] {
                key_offset = i;
                break;
            }
        }
        if key_offset == self.keys.len() {
            let mut values = [NgramMapValue::default(); COMMON_NGRAM_MAX_VALUES];
            for v in &mut values {
                v.n_accepted = m as i16;
            }
            self.keys.push(NgramMapKey {
                key_idx: match_pos,
                stat_idx: 0,
                key_num: 0,
                values,
            });
        }

        let curr_key = &mut self.keys[key_offset];
        curr_key.key_num = (curr_key.key_num + 1).min(COMMON_NGRAM_MAX_VALUE_COUNT);

        if self.key_only {
            let n_draft = m
                .min(curr_key.values[0].n_accepted.max(0) as usize)
                .min(draft_max)
                .min(cur_len.saturating_sub(match_pos + n));
            self.last_draft_created = n_draft > 0;
            self.last_draft_key_idx = key_offset;
            self.last_draft_value_idx = 0;
            return inp[match_pos + n..match_pos + n + n_draft].to_vec();
        }

        if curr_key.key_num < self.min_hits {
            return Vec::new();
        }

        for i in curr_key.stat_idx..=match_pos {
            if i + n + m > cur_len || inp[i..i + n] != key_tokens[..] {
                continue;
            }
            let idx_begin_value_key = i + n;
            let mut idx_value = None;
            for v in 0..COMMON_NGRAM_MAX_VALUES {
                let idx_v = curr_key.values[v].value_idx;
                if idx_v == 0 {
                    curr_key.values[v].value_idx = idx_begin_value_key;
                    curr_key.values[v].value_num = 0;
                    curr_key.values[v].n_accepted = m as i16;
                    idx_value = Some(v);
                    break;
                }
                if idx_v + m <= cur_len && inp[idx_begin_value_key..idx_begin_value_key + m] == inp[idx_v..idx_v + m] {
                    idx_value = Some(v);
                    break;
                }
            }
            if let Some(v) = idx_value {
                curr_key.values[v].value_num = (curr_key.values[v].value_num + 1).min(COMMON_NGRAM_MAX_VALUE_COUNT);
            }
        }
        curr_key.stat_idx = match_pos;

        let mut max_occur = 0u16;
        let mut slot_max = 0usize;
        for v in 0..COMMON_NGRAM_MAX_VALUES {
            if curr_key.values[v].value_num > max_occur {
                max_occur = curr_key.values[v].value_num;
                slot_max = v;
            }
        }
        let sum_occur: u32 = (0..COMMON_NGRAM_MAX_VALUES)
            .filter(|&v| v != slot_max)
            .map(|v| curr_key.values[v].value_num as u32)
            .sum();
        if sum_occur > 0 && (max_occur as u32) < 2 * sum_occur {
            return Vec::new();
        }

        let n_draft = m
            .min(curr_key.values[slot_max].n_accepted.max(0) as usize)
            .min(draft_max)
            .min(cur_len.saturating_sub(match_pos + n));
        self.last_draft_created = n_draft > 0;
        self.last_draft_key_idx = key_offset;
        self.last_draft_value_idx = slot_max;
        inp[match_pos + n..match_pos + n + n_draft].to_vec()
    }

    pub fn accept(&mut self, n_accepted: usize) {
        if !self.last_draft_created {
            return;
        }
        if let Some(key) = self.keys.get_mut(self.last_draft_key_idx) {
            if let Some(val) = key.values.get_mut(self.last_draft_value_idx) {
                val.n_accepted = n_accepted as i16;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. N-gram Mod (`common_ngram_mod` in `llama.cpp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct NgramMod {
    n: usize,
    n_min: usize,
    n_max: usize,
    entries: Vec<i32>,
    used: usize,
    i_last: usize,
    n_draft_last: usize,
    n_low: usize,
}

impl NgramMod {
    pub const EMPTY: i32 = -1;
    pub const DEFAULT_SIZE: usize = 4 * 1024 * 1024;

    pub fn new(n: usize, n_min: usize, n_max: usize) -> Self {
        Self {
            n: n.max(1),
            n_min,
            n_max,
            entries: vec![Self::EMPTY; Self::DEFAULT_SIZE],
            used: 0,
            i_last: 0,
            n_draft_last: 0,
            n_low: 0,
        }
    }

    fn idx(&self, tokens: &[u32]) -> usize {
        let mut res = 0u64;
        for &t in &tokens[..self.n] {
            res = res.wrapping_mul(6364136223846793005u64).wrapping_add(t as u64);
        }
        (res as usize) % self.entries.len()
    }

    fn add(&mut self, window: &[u32]) {
        let i = self.idx(window);
        if self.entries[i] == Self::EMPTY {
            self.used += 1;
        }
        self.entries[i] = window[self.n] as i32;
    }

    fn get(&self, window: &[u32]) -> i32 {
        self.entries[self.idx(window)]
    }

    pub fn reset_table(&mut self) {
        self.entries.fill(Self::EMPTY);
        self.used = 0;
    }

    pub fn begin(&mut self, prompt: &[u32]) {
        self.i_last = 0;
        self.n_draft_last = 0;
        let n = self.n;
        if prompt.len() <= n {
            return;
        }
        for i in 0..prompt.len() - n {
            self.add(&prompt[i..=i + n]);
        }
        self.i_last = prompt.len() - n;
        if (self.used as f64) / (self.entries.len() as f64) > 0.25 {
            self.reset_table();
        }
    }

    pub fn draft(&mut self, prompt: &[u32], sampled: u32, draft_max: usize) -> Vec<u32> {
        self.n_draft_last = 0;
        let cur_len = prompt.len();
        let n = self.n;
        let max_len = self.n_max.min(draft_max);
        if cur_len < n || max_len == 0 {
            return Vec::new();
        }
        if self.i_last + 32 < cur_len && cur_len > n {
            for i in self.i_last..cur_len - n {
                self.add(&prompt[i..=i + n]);
            }
            self.i_last = cur_len - n;
        }
        let mut buf = Vec::with_capacity(n + max_len);
        buf.extend_from_slice(&prompt[cur_len + 1 - n..cur_len]);
        buf.push(sampled);
        for i in 0..max_len {
            let tok = self.get(&buf[i..i + n]);
            if tok == Self::EMPTY {
                if i < self.n_min.min(max_len) {
                    return Vec::new();
                }
                break;
            }
            buf.push(tok as u32);
        }
        let out = buf[n..].to_vec();
        self.n_draft_last = out.len();
        out
    }

    pub fn accept(&mut self, n_accepted: usize) {
        if self.n_draft_last > 0 {
            let f_acc = (n_accepted as f64) / (self.n_draft_last as f64);
            if f_acc < 0.25 {
                self.n_low += 1;
                if self.n_low >= 5 {
                    self.reset_table();
                    self.n_low = 0;
                    self.i_last = 0;
                }
            } else {
                self.n_low = 0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. N-gram Cache (`common_ngram_cache` in `llama.cpp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramKey(pub [i32; LLAMA_NGRAM_MAX]);

impl Default for NgramKey {
    fn default() -> Self {
        Self([LLAMA_TOKEN_NULL; LLAMA_NGRAM_MAX])
    }
}

impl NgramKey {
    pub fn from_slice(tokens: &[u32]) -> Self {
        let mut k = [LLAMA_TOKEN_NULL; LLAMA_NGRAM_MAX];
        for (i, &t) in tokens.iter().take(LLAMA_NGRAM_MAX).enumerate() {
            k[i] = t as i32;
        }
        Self(k)
    }
}

impl std::hash::Hash for NgramKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let mut h = (self.0[0] as u64).wrapping_mul(11400714819323198485u64);
        for i in 1..LLAMA_NGRAM_MAX {
            h ^= (self.0[i] as u64).wrapping_mul(11400714819323198485u64);
        }
        state.write_u64(h);
    }
}

pub type NgramCachePart = HashMap<u32, i32>;
pub type NgramCacheMap = HashMap<NgramKey, NgramCachePart>;

pub fn ngram_cache_update(cache: &mut NgramCacheMap, ngram_min: usize, ngram_max: usize, inp: &[u32], nnew: usize) {
    let inp_size = inp.len();
    if inp_size < 2 || nnew == 0 {
        return;
    }
    let nmin = ngram_min.clamp(1, LLAMA_NGRAM_MAX);
    let nmax = ngram_max.clamp(nmin, LLAMA_NGRAM_MAX);
    for ngram_size in nmin..=nmax {
        let i_start = inp_size.saturating_sub(nnew).max(ngram_size);
        for i in i_start..inp_size {
            let ngram = NgramKey::from_slice(&inp[i - ngram_size..i]);
            let token = inp[i];
            let part = cache.entry(ngram).or_default();
            *part.entry(token).or_insert(0) += 1;
        }
    }
}

fn get_seq_token(inp: &[u32], draft: &[u32], i: usize) -> u32 {
    if i < inp.len() {
        inp[i]
    } else {
        draft[1 + i - inp.len()]
    }
}

fn try_draft_static(nc_static: &NgramCacheMap, ngram_static: NgramKey) -> Option<u32> {
    let part = nc_static.get(&ngram_static)?;
    let mut max_count = 0i32;
    let mut sum_count = 0i32;
    let mut max_token = None;
    for (&tok, &cnt) in part {
        if cnt > max_count {
            max_count = cnt;
            max_token = Some(tok);
        }
        sum_count += cnt;
    }
    if sum_count < DRAFT_MIN_SAMPLE_SIZE_LAX[LLAMA_NGRAM_STATIC - 1] {
        return None;
    }
    if 100 * max_count < DRAFT_MIN_PERCENT_LAX[LLAMA_NGRAM_STATIC - 1] * sum_count {
        return None;
    }
    max_token
}

fn try_draft_primary(
    nc_primary: &NgramCacheMap,
    ngrams_primary: &[NgramKey],
    part_static: Option<&NgramCachePart>,
    min_sample_size: &[i32; LLAMA_NGRAM_MAX],
    min_percent: &[i32; LLAMA_NGRAM_MAX],
) -> Option<u32> {
    for &ngram in ngrams_primary.iter().rev() {
        let Some(part_primary) = nc_primary.get(&ngram) else {
            continue;
        };
        let idx = ngram
            .0
            .iter()
            .take_while(|&&t| t != LLAMA_TOKEN_NULL)
            .count()
            .saturating_sub(1)
            .min(LLAMA_NGRAM_MAX - 1);
        let mut max_count_primary = 0i64;
        let mut max_count_static = 0i64;
        let mut sum_count_primary = 0i32;
        let mut max_token = None;

        for (&token, &count_primary) in part_primary {
            let count_static = part_static
                .and_then(|ps| ps.get(&token))
                .map_or(1i64, |&c| 100 * (c as i64));
            let cp = count_primary as i64;
            if cp * count_static > max_count_primary * max_count_static {
                max_token = Some(token);
                max_count_primary = cp;
                max_count_static = count_static;
            }
            sum_count_primary += count_primary;
        }
        if sum_count_primary < min_sample_size[idx] {
            continue;
        }
        if 100 * (max_count_primary as i32) < min_percent[idx] * sum_count_primary {
            continue;
        }
        if max_token.is_some() {
            return max_token;
        }
    }
    None
}

pub fn ngram_cache_draft(
    inp: &[u32],
    sampled: u32,
    n_draft: usize,
    ngram_min: usize,
    ngram_max: usize,
    nc_context: &NgramCacheMap,
    nc_dynamic: &NgramCacheMap,
    nc_static: &NgramCacheMap,
) -> Vec<u32> {
    if inp.len() + 1 < LLAMA_NGRAM_STATIC || n_draft == 0 {
        return Vec::new();
    }
    let mut full_inp = Vec::with_capacity(inp.len() + 1);
    full_inp.extend_from_slice(inp);
    full_inp.push(sampled);
    let inp_size = full_inp.len();

    let mut draft = vec![sampled];
    let nmin = ngram_min.clamp(1, LLAMA_NGRAM_MAX);
    let nmax = ngram_max.clamp(nmin, LLAMA_NGRAM_MAX);

    while draft.len() - 1 < n_draft {
        let total_len = inp_size + draft.len() - 1;
        let ngram_static = if total_len >= LLAMA_NGRAM_STATIC {
            let ngram_start_static = total_len - LLAMA_NGRAM_STATIC;
            let mut k = NgramKey::default();
            for j in 0..LLAMA_NGRAM_STATIC {
                k.0[j] = get_seq_token(&full_inp, &draft, ngram_start_static + j) as i32;
            }
            Some(k)
        } else {
            None
        };
        let part_static = ngram_static.as_ref().and_then(|k| nc_static.get(k));

        let mut ngrams_cd = Vec::with_capacity(nmax - nmin + 1);
        for ngram_size_cd in nmin..=nmax {
            if total_len < ngram_size_cd {
                break;
            }
            let start_cd = total_len - ngram_size_cd;
            let mut key = NgramKey::default();
            for j in 0..ngram_size_cd {
                key.0[j] = get_seq_token(&full_inp, &draft, start_cd + j) as i32;
            }
            ngrams_cd.push(key);
        }

        let drafted = try_draft_primary(
            nc_context,
            &ngrams_cd,
            part_static,
            &DRAFT_MIN_SAMPLE_SIZE_LAX,
            &DRAFT_MIN_PERCENT_LAX,
        )
        .or_else(|| {
            try_draft_primary(
                nc_dynamic,
                &ngrams_cd,
                part_static,
                &DRAFT_MIN_SAMPLE_SIZE_STRICT,
                &DRAFT_MIN_PERCENT_STRICT,
            )
        })
        .or_else(|| ngram_static.and_then(|k| try_draft_static(nc_static, k)));

        match drafted {
            Some(tok) => draft.push(tok),
            None => break,
        }
    }
    draft.into_iter().skip(1).collect()
}

pub fn ngram_cache_merge(target: &mut NgramCacheMap, add: &NgramCacheMap) {
    for (&ngram, part) in add {
        let dst = target.entry(ngram).or_default();
        for (&tok, &cnt) in part {
            *dst.entry(tok).or_insert(0) += cnt;
        }
    }
}

/// Save `cache` in `llama.cpp`'s `common_ngram_cache_save` binary format.
pub fn ngram_cache_save(cache: &NgramCacheMap, path: &Path) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::new(File::create(path)?);
    for (ngram, part) in cache {
        if part.is_empty() {
            continue;
        }
        for &t in &ngram.0 {
            out.write_all(&t.to_le_bytes())?;
        }
        let ntokens = part.len() as i32;
        out.write_all(&ntokens.to_le_bytes())?;
        for (&tok, &cnt) in part {
            out.write_all(&(tok as i32).to_le_bytes())?;
            out.write_all(&cnt.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Load a lookup cache in `llama.cpp`'s binary format (`common_ngram_cache_load`).
pub fn ngram_cache_load_binary(bytes: &[u8]) -> anyhow::Result<NgramCacheMap> {
    let mut r = std::io::Cursor::new(bytes);
    let mut cache = NgramCacheMap::new();
    let mut buf4 = [0u8; 4];
    while (r.position() as usize) < bytes.len() {
        let mut key = [LLAMA_TOKEN_NULL; LLAMA_NGRAM_MAX];
        for k in &mut key {
            r.read_exact(&mut buf4)?;
            *k = i32::from_le_bytes(buf4);
        }
        r.read_exact(&mut buf4)?;
        let ntokens = i32::from_le_bytes(buf4);
        anyhow::ensure!(ntokens > 0 && ntokens <= 1_000_000, "invalid ntokens {ntokens} in binary ngram cache");
        let mut part = NgramCachePart::with_capacity(ntokens as usize);
        for _ in 0..ntokens {
            r.read_exact(&mut buf4)?;
            let tok = i32::from_le_bytes(buf4);
            r.read_exact(&mut buf4)?;
            let cnt = i32::from_le_bytes(buf4);
            anyhow::ensure!(tok >= 0 && cnt > 0, "invalid token/count ({tok}, {cnt}) in binary ngram cache");
            part.insert(tok as u32, cnt);
        }
        cache.insert(NgramKey(key), part);
    }
    Ok(cache)
}

/// Load a lookup cache from `path`: tries `llama.cpp` binary format first, or if the file is valid UTF-8 text and a
/// tokenizer is supplied, tokenizes the text corpus and extracts 1..=4 n-grams into the cache.
pub fn ngram_cache_load(path: &Path, tok: Option<&crate::tokenizer::Tokenizer>) -> anyhow::Result<NgramCacheMap> {
    let bytes = std::fs::read(path)?;
    if bytes.is_empty() {
        return Ok(NgramCacheMap::new());
    }
    if let Ok(cache) = ngram_cache_load_binary(&bytes) && !cache.is_empty() {
        return Ok(cache);
    }
    if let (Ok(text), Some(tok)) = (std::str::from_utf8(&bytes), tok) {
        let ids = tok.encode(text)?;
        let mut cache = NgramCacheMap::new();
        ngram_cache_update(&mut cache, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &ids, ids.len());
        return Ok(cache);
    }
    ngram_cache_load_binary(&bytes)
}

/// Drop cache entries whose key or candidate tokens exceed `n_vocab` (e.g. a cache saved by a larger-vocab model).
pub fn ngram_cache_filter_vocab(cache: &mut NgramCacheMap, n_vocab: usize) -> usize {
    if n_vocab == 0 {
        return 0;
    }
    let mut pruned = 0usize;
    cache.retain(|key, part| {
        let key_ok = key.0.iter().all(|&t| t == LLAMA_TOKEN_NULL || (t >= 0 && (t as usize) < n_vocab));
        if !key_ok {
            pruned += part.len().max(1);
            return false;
        }
        let before = part.len();
        part.retain(|&tok, _| (tok as usize) < n_vocab);
        pruned += before - part.len();
        !part.is_empty()
    });
    pruned
}

// ---------------------------------------------------------------------------
// Unified Drafter (`NgramDrafter`) owned by `GpuModel`
// ---------------------------------------------------------------------------

/// Codec interface used by `ApexDtc` to map token IDs <-> UTF-8 text spans for identifier-rename drafting.
pub trait DtcCodec: Send + Sync {
    fn piece(&self, id: u32) -> &[u8];
    fn encode(&self, text: &str) -> Vec<u32>;
}

impl DtcCodec for crate::tokenizer::DtcTok {
    fn piece(&self, id: u32) -> &[u8] { crate::tokenizer::DtcTok::piece(self, id).as_bytes() }
    fn encode(&self, text: &str) -> Vec<u32> { crate::tokenizer::DtcTok::encode(self, text) }
}

/// Veltra `ApexDtc`: online diff-tracking source cursor + whole-word identifier rename synthesizer.
/// Only affects proposed speculative drafts; target verification remains 100% lossless.
pub struct ApexDtc {
    codec: Option<std::sync::Arc<dyn DtcCodec>>,
    done: usize,
    start: usize,
    cur: isize,
    run: usize,
    vrun: usize,
    prerun: usize,
    div: bool,
    ds: usize,
    doff: usize,
    fol: Option<std::sync::Arc<DtcOcc>>,
    fk: usize,
    fsi: usize,
    foi: usize,
    fam: std::collections::BTreeMap<(Vec<u8>, Vec<u8>), usize>,
    fams: Vec<DtcFam>,
    occ: std::collections::HashMap<usize, std::sync::Arc<DtcOcc>>,
}

struct DtcFam {
    old_w: Vec<u8>,
    seen: i32,
    fail: i32,
    need: i32,
    bad: std::collections::HashSet<usize>,
}

struct DtcOcc {
    old: Vec<u32>,
    nw: Vec<u32>,
    right: Option<u32>,
    fam_idx: usize,
}

impl ApexDtc {
    const K_G: usize = 3;
    const K_W: usize = 48;
    const K_MIN_RUN: usize = 8;
    const K_RUN: usize = 3;
    const K_ACQ: usize = 8;
    const K_KEEP: usize = 8;
    const K_RATIO: i32 = 2;
    const K_MIN_WORD: usize = 3;
    const K_MAX_OLD: usize = 48;
    const K_MAX_NEW: usize = 64;
    const K_MAX_FAM: usize = 64;

    pub fn new(codec: Option<std::sync::Arc<dyn DtcCodec>>, start: usize) -> Self {
        Self {
            codec,
            done: start,
            start,
            cur: -1,
            run: 0,
            vrun: 0,
            prerun: 0,
            div: false,
            ds: 0,
            doff: 0,
            fol: None,
            fk: 0,
            fsi: 0,
            foi: 0,
            fam: std::collections::BTreeMap::new(),
            fams: Vec::new(),
            occ: std::collections::HashMap::new(),
        }
    }

    pub fn reset(&mut self, start: usize) {
        self.done = start;
        self.start = start;
        self.cur = -1;
        self.run = 0;
        self.vrun = 0;
        self.prerun = 0;
        self.div = false;
        self.ds = 0;
        self.doff = 0;
        self.fol = None;
        self.fk = 0;
        self.fsi = 0;
        self.foi = 0;
        self.fam.clear();
        self.fams.clear();
        self.occ.clear();
    }

    pub fn feed(&mut self, ctx: &[u32]) {
        while self.done < ctx.len() {
            let q = self.done;
            self.done += 1;
            self.step(ctx, q);
        }
    }

    /// Anchor cursor onto a suffix match of `m` tokens whose continuation starts at `src`.
    pub fn anchor(&mut self, m: usize, src: usize) {
        if self.fol.is_some() { return; }
        let srci = src as isize;
        if m >= Self::K_ACQ && (self.cur < 0 || self.div || (m > self.run && srci != self.cur)) {
            self.cur = srci;
            self.run = m;
            self.vrun = m.min(8);
            self.div = false;
        } else if srci == self.cur && !self.div && m > self.run {
            self.run = m;
        }
    }

    pub fn usable(&self) -> bool { self.cur >= 0 && !self.div && self.run >= Self::K_RUN }

    fn lookup(&self, ctx: &[u32], i: usize) -> Option<std::sync::Arc<DtcOcc>> {
        if i >= ctx.len() { return None; }
        let o = self.occ.get(&i)?;
        let n = o.old.len();
        if i + n > ctx.len() || &ctx[i..i + n] != o.old.as_slice() { return None; }
        if n == 0 && o.right != Some(ctx[i]) { return None; }
        let f = self.fams.get(o.fam_idx)?;
        (f.seen >= f.need && f.seen > Self::K_RATIO * f.fail).then(|| std::sync::Arc::clone(o))
    }

    fn kept(&mut self, ctx: &[u32], end: usize) {
        if end == 0 { return; }
        let last = ctx[end - 1];
        let max_n = self.vrun.min(8);
        for n in 0..=max_n {
            let pos = if n > 0 { if end < n { continue; } end - n } else { end - 1 };
            let Some(o) = self.occ.get(&pos) else { continue };
            if o.old.len() != n { continue; }
            if n > 0 {
                if pos + n > ctx.len() || &ctx[pos..pos + n] != o.old.as_slice() { continue; }
            } else if o.right != Some(last) {
                continue;
            }
            if let Some(f) = self.fams.get_mut(o.fam_idx) {
                if f.bad.insert(pos) { f.fail += 1; }
            }
        }
    }

    fn step(&mut self, ctx: &[u32], q: usize) {
        let t = ctx[q];
        if let Some(r) = self.fol.clone() {
            if self.fk < r.nw.len() && t == r.nw[self.fk] {
                self.fk += 1;
                self.run += 1;
                if self.fk == r.nw.len() {
                    self.cur = (self.fsi + r.old.len()) as isize;
                    self.fol = None;
                    self.vrun = 0;
                    if let Some(f) = self.fams.get_mut(r.fam_idx) { f.seen += 1; }
                }
                return;
            }
            if let Some(f) = self.fams.get_mut(r.fam_idx) { f.fail += 1; }
            self.fol = None;
            self.div = true;
            self.ds = self.fsi;
            self.doff = self.foi;
            self.prerun = self.run.saturating_sub(self.fk);
            self.run = 0;
        }
        if self.cur >= 0 && !self.div {
            let cu = self.cur as usize;
            if let Some(r) = self.lookup(&ctx[..q], cu) {
                let valid = !(r.old.is_empty() && !r.nw.is_empty() && t != r.nw[0]);
                if valid && !r.nw.is_empty() && t == r.nw[0] {
                    self.fk = 1;
                    self.fsi = cu;
                    self.foi = q;
                    self.run += 1;
                    if r.nw.len() == 1 {
                        self.cur = (cu + r.old.len()) as isize;
                        self.fol = None;
                        self.vrun = 0;
                        if let Some(f) = self.fams.get_mut(r.fam_idx) { f.seen += 1; }
                    } else {
                        self.fol = Some(r);
                    }
                    return;
                }
                if r.nw.is_empty() {
                    let n = r.old.len();
                    if cu + n < q && ctx[cu + n] == t {
                        if let Some(f) = self.fams.get_mut(r.fam_idx) { f.seen += 1; }
                        self.cur = (cu + n + 1) as isize;
                        self.run += 1;
                        self.vrun = 1;
                        return;
                    }
                }
            }
            if cu < q && ctx[cu] == t {
                self.cur = (cu + 1) as isize;
                self.run += 1;
                self.vrun += 1;
                if !self.occ.is_empty() { self.kept(ctx, cu + 1); }
                return;
            }
            if cu >= q {
                self.cur = -1;
                self.run = 0;
                return;
            }
            self.div = true;
            self.ds = cu;
            self.doff = q;
            self.prerun = self.run;
            self.run = 0;
        }
        if !self.div { return; }
        let oe = q + 1;
        if oe >= self.doff + Self::K_G && self.doff >= Self::K_G {
            let max_j = (self.ds + Self::K_W).min(self.doff - Self::K_G);
            let needle = &ctx[oe - Self::K_G..oe];
            if self.ds <= max_j {
                for j in self.ds..=max_j {
                    if &ctx[j..j + Self::K_G] != needle { continue; }
                    let (no, nn) = (j - self.ds, (oe - Self::K_G) - self.doff);
                    let mut a = 0usize;
                    while a < no && a < nn && ctx[self.ds + a] == ctx[self.doff + a] { a += 1; }
                    let mut b = 0usize;
                    while b < no - a && b < nn - a && ctx[j - 1 - b] == ctx[oe - Self::K_G - 1 - b] { b += 1; }
                    if (no > a + b || nn > a + b) && self.prerun >= Self::K_MIN_RUN {
                        self.textlearn(ctx, self.ds + a, no - a - b, self.doff + a, nn - a - b);
                    }
                    self.cur = (j + Self::K_G) as isize;
                    self.run = if self.prerun >= Self::K_MIN_RUN { Self::K_KEEP + Self::K_G } else { Self::K_G };
                    self.vrun = Self::K_G;
                    self.div = false;
                    break;
                }
            }
        }
        if self.div && oe > self.doff + Self::K_W + Self::K_G {
            self.div = false;
            self.cur = -1;
            self.run = 0;
        }
    }

    fn isw(b: u8) -> bool { b >= 0x80 || b.is_ascii_alphanumeric() || b == b'_' }

    fn bytes_of(&self, ids: &[u32]) -> Vec<u8> {
        let Some(c) = &self.codec else { return Vec::new(); };
        let mut out = Vec::new();
        for &id in ids { out.extend_from_slice(c.piece(id)); }
        out
    }

    fn findw(data: &[u8], w: &[u8], mut frm: usize) -> Option<usize> {
        if w.is_empty() || frm + w.len() > data.len() { return None; }
        while let Some(rel) = data[frm..].windows(w.len()).position(|win| win == w) {
            let b = frm + rel;
            let e = b + w.len();
            let wl = b == 0 || !Self::isw(data[b - 1]) || !Self::isw(w[0]);
            let wr = e == data.len() || !Self::isw(data[e]) || !Self::isw(w[w.len() - 1]);
            if wl && wr { return Some(b); }
            frm = b + 1;
            if frm + w.len() > data.len() { break; }
        }
        None
    }

    fn textlearn(&mut self, ctx: &[u32], x: usize, no: usize, y: usize, nn: usize) {
        if self.codec.is_none() || self.fams.len() >= Self::K_MAX_FAM { return; }
        let c = 3usize.min(x).min(y);
        let r = 2usize.min(ctx.len().saturating_sub(y + nn)).min(y.saturating_sub(x + no));
        let s_bytes = self.bytes_of(&ctx[x - c..x + no + r]);
        let mut d_ids = ctx[y - c..y + nn].to_vec();
        d_ids.extend_from_slice(&ctx[x + no..x + no + r]);
        let d_bytes = self.bytes_of(&d_ids);
        let (ls, ld) = (s_bytes.len(), d_bytes.len());
        let mut p = 0usize;
        while p < ls && p < ld && s_bytes[p] == d_bytes[p] { p += 1; }
        let mut q = 0usize;
        while q < ls - p && q < ld - p && s_bytes[ls - 1 - q] == d_bytes[ld - 1 - q] { q += 1; }
        while p > 0 && Self::isw(s_bytes[p - 1]) && ((p < ls && Self::isw(s_bytes[p])) || (p < ld && Self::isw(d_bytes[p]))) { p -= 1; }
        while q > 0 && Self::isw(s_bytes[ls - q]) && ((ls > q && Self::isw(s_bytes[ls - q - 1])) || (ld > q && Self::isw(d_bytes[ld - q - 1]))) { q -= 1; }
        if ls <= p + q || ld <= p + q { return; }
        let wo = &s_bytes[p..ls - q];
        let wn = &d_bytes[p..ld - q];
        if wo.len() < Self::K_MIN_WORD || wo.len() > Self::K_MAX_OLD || wn.len() > Self::K_MAX_NEW { return; }
        if !Self::isw(wo[0]) || !Self::isw(wo[wo.len() - 1]) { return; }
        if !wo.iter().any(|&ch| ch.is_ascii_alphabetic() || ch == b'.' || ch >= 0x80) { return; }
        let key = (wo.to_vec(), wn.to_vec());
        if let Some(&idx) = self.fam.get(&key) {
            self.fams[idx].seen += 1;
            return;
        }
        for f in &mut self.fams {
            if f.old_w.as_slice() == wo { f.fail += 1; }
        }
        let out_bytes = if y >= self.start { self.bytes_of(&ctx[self.start..y]) } else { Vec::new() };
        let need = if Self::findw(&out_bytes, wo, 0).is_some() { 2 } else { 1 };
        let fam_idx = self.fams.len();
        self.fams.push(DtcFam { old_w: key.0.clone(), seen: 1, fail: 0, need, bad: std::collections::HashSet::new() });
        self.fam.insert(key.clone(), fam_idx);
        self.synth(ctx, fam_idx, &key.0, &key.1);
    }

    fn synth(&mut self, ctx: &[u32], fam_idx: usize, wo: &[u8], wn: &[u8]) {
        let Some(codec) = self.codec.clone() else { return; };
        let mut off = Vec::with_capacity(ctx.len() + 1);
        let mut data = Vec::new();
        for &t in ctx {
            off.push(data.len());
            data.extend_from_slice(codec.piece(t));
        }
        off.push(data.len());
        let mut pos = 0usize;
        while let Some(b) = Self::findw(&data, wo, pos) {
            let e = b + wo.len();
            let x = off.partition_point(|&o| o <= b).saturating_sub(1);
            let y = off.partition_point(|&o| o < e);
            if y <= x || y > ctx.len() { break; }
            let old = &ctx[x..y];
            let mut merged = Vec::with_capacity((b - off[x]) + wn.len() + (off[y] - e));
            merged.extend_from_slice(&data[off[x]..b]);
            merged.extend_from_slice(wn);
            merged.extend_from_slice(&data[e..off[y]]);
            if let Ok(text) = std::str::from_utf8(&merged) {
                let nw = codec.encode(text);
                let (no, nn) = (old.len(), nw.len());
                let mut a = 0usize;
                while a < no && a < nn && old[a] == nw[a] { a += 1; }
                let mut c = 0usize;
                while c < no - a && c < nn - a && old[no - 1 - c] == nw[nn - 1 - c] { c += 1; }
                if (no > a + c || nn > a + c) && x + a < ctx.len() {
                    let old_s = old[a..no - c].to_vec();
                    let right = old_s.is_empty().then_some(ctx[x + a]);
                    self.occ.insert(x + a, std::sync::Arc::new(DtcOcc {
                        old: old_s,
                        nw: nw[a..nn - c].to_vec(),
                        right,
                        fam_idx,
                    }));
                }
            }
            pos = b + wo.len();
        }
    }

    pub fn draft(&self, ctx: &[u32], k: usize, probe: usize) -> Vec<u32> {
        if !self.usable() || k == 0 || ctx.is_empty() { return Vec::new(); }
        let from = self.cur as usize;
        if from >= ctx.len() { return Vec::new(); }
        let mut out = Vec::with_capacity(k);
        let mut i = from;
        let mut period = ctx.len() - from;
        let mut ins: Option<usize> = None;
        let mut cut: Option<usize> = None;
        if let Some(r) = &self.fol {
            if from == self.cur as usize && self.fk < r.nw.len() {
                out.extend_from_slice(&r.nw[self.fk..]);
                i += r.old.len();
                period = ctx.len().saturating_sub(i);
                if r.old.is_empty() { ins = Some(i); }
            }
        }
        if period == 0 { period = ctx.len() - from; }
        while out.len() < k {
            if i >= ctx.len() {
                out.push(ctx[from + (i - from) % period]);
                i += 1;
                continue;
            }
            if let Some(r) = self.lookup(ctx, i) {
                if !r.old.is_empty() || ins != Some(i) {
                    out.extend_from_slice(&r.nw);
                    if cut.is_none() && self.fams.get(r.fam_idx).is_some_and(|f| f.seen < 2) {
                        cut = Some(out.len() + probe);
                    }
                    if !r.old.is_empty() { i += r.old.len(); } else { ins = Some(i); }
                    continue;
                }
            }
            out.push(ctx[i]);
            i += 1;
        }
        if let Some(c) = cut { out.truncate(k.min(c)); } else { out.truncate(k); }
        out
    }
}

/// Locate the most recent end index (after `order` matching tokens ending with `sampled`) in `history`.
fn find_suffix_src_end(history: &[u32], sampled: u32, order: usize) -> Option<usize> {
    if order < 2 || history.len() < order { return None; }
    let tail = &history[history.len() - (order - 1)..];
    let limit = history.len() - (order - 1);
    (0..limit).rev().find(|&p| {
        history[p..p + order - 1] == *tail && history.get(p + order - 1) == Some(&sampled)
    }).map(|p| p + order)
}

const SUFFIX_HASH_BITS: usize = 16;
const SUFFIX_HASH_SIZE: usize = 1 << SUFFIX_HASH_BITS;
const SUFFIX_HASH_MASK: usize = SUFFIX_HASH_SIZE - 1;
const SUFFIX_EMPTY: u32 = u32::MAX;
const CORPUS_SEP: u32 = u32::MAX;

#[inline(always)]
fn trigram_bucket(a: u32, b: u32, c: u32) -> usize {
    let mut h = a.wrapping_mul(LCG_FACTOR);
    h = (h ^ b).wrapping_mul(2246822519);
    h = (h ^ c).wrapping_mul(3266489917);
    ((h ^ (h >> 16)) as usize) & SUFFIX_HASH_MASK
}

/// Incremental O(1) trigram reverse-chain index over `history`: maps `(t[i-2], t[i-1], t[i])` to a linked list of
/// positions `i` in strictly descending order so long-context suffix lookups stay ~1 us even at 128K tokens.
struct SuffixIndex {
    head: Vec<u32>,
    prev: Vec<u32>,
    indexed: usize,
}

impl SuffixIndex {
    fn new() -> Self {
        Self { head: Vec::new(), prev: Vec::new(), indexed: 0 }
    }

    fn ensure_alloc(&mut self) {
        if self.head.is_empty() {
            self.head.resize(SUFFIX_HASH_SIZE, SUFFIX_EMPTY);
        }
    }

    fn clear(&mut self) {
        if !self.head.is_empty() { self.head.fill(SUFFIX_EMPTY); }
        self.prev.clear();
        self.indexed = 0;
    }

    fn sync(&mut self, tokens: &[u32]) {
        if tokens.len() < self.indexed {
            self.clear();
        }
        if tokens.len() <= self.indexed { return; }
        self.ensure_alloc();
        self.prev.resize(tokens.len(), SUFFIX_EMPTY);
        let start = self.indexed.max(2);
        for i in start..tokens.len() {
            let b = trigram_bucket(tokens[i - 2], tokens[i - 1], tokens[i]);
            self.prev[i] = self.head[b];
            self.head[b] = i as u32;
        }
        self.indexed = tokens.len();
    }

    /// O(1)-amortized equivalent of `suffix_draft_with_order` walking only the trigram hash chain in descending order.
    fn draft(&self, tokens: &[u32], sampled: u32, max_draft: usize, eos: &[u32]) -> (Vec<u32>, usize) {
        let cur_len = tokens.len();
        if max_draft == 0 || cur_len < 6 || self.head.is_empty() { return (Vec::new(), 0); }
        const ORDERS: [usize; 5] = [16, 12, 8, 6, 4];
        const MAX_CHAIN: usize = 64;
        let p1 = tokens[cur_len - 1];
        let p2 = tokens[cur_len - 2];
        let mut clean: [Option<(usize, usize, usize)>; 5] = [None; 5];
        let mut fallback: [Option<(usize, usize, usize)>; 5] = [None; 5];
        let mut hits3 = [0usize; 2];
        let mut nh3 = 0usize;
        let check_hit3 = cur_len > 10 && max_draft >= 4;

        let mut cur = self.head[trigram_bucket(p2, p1, sampled)];
        let mut steps = 0usize;
        while cur != SUFFIX_EMPTY && steps < MAX_CHAIN {
            let end = cur as usize;
            cur = self.prev.get(end).copied().unwrap_or(SUFFIX_EMPTY);
            if end > cur_len - 2 { continue; }
            if end < 3 { break; }
            if tokens[end] != sampled || tokens[end - 1] != p1 || tokens[end - 2] != p2 { continue; }
            steps += 1;
            if check_hit3 && end <= cur_len - 5 && nh3 < 2 {
                hits3[nh3] = end + 1;
                nh3 += 1;
            }
            let max_d = 16.min(end).min(cur_len);
            let mut ml = 3usize;
            while ml < max_d && tokens[end - ml] == tokens[cur_len - ml] {
                ml += 1;
            }
            if ml < 4 { continue; }
            let avail = cur_len - 1 - end;
            let copy_max = 48.min(avail);
            let take = copy_max.min(max_draft);
            for (idx, &n) in ORDERS.iter().enumerate() {
                if ml < n || end < n || cur_len <= n + 1 { continue; }
                if clean[idx].is_some() { continue; }
                if !eos.is_empty() && tokens[end + 1..end + 1 + take].iter().any(|t| eos.contains(t)) {
                    if fallback[idx].is_none() {
                        fallback[idx] = Some((end, take, copy_max));
                    }
                } else {
                    clean[idx] = Some((end, take, copy_max));
                }
            }
            if clean[0].is_some() { break; }
        }

        for (idx, &n) in ORDERS.iter().enumerate() {
            if cur_len <= n + 1 { continue; }
            if let Some((end, take, copy_max)) = clean[idx].or(fallback[idx]) {
                if copy_max >= n.min(max_draft) && take >= n.min(4).min(max_draft) {
                    return (tokens[end + 1..end + 1 + take].to_vec(), n);
                }
            }
        }
        if check_hit3 && nh3 == 2 && hits3[0] + 4 <= cur_len && hits3[1] + 4 <= cur_len {
            let avail = (cur_len - hits3[0]).min(cur_len - hits3[1]).min(max_draft);
            let same = (0..avail).take_while(|&i| tokens[hits3[0] + i] == tokens[hits3[1] + i]).count();
            if same >= 4 {
                return (tokens[hits3[0]..hits3[0] + same].to_vec(), 3);
            }
        }
        (Vec::new(), 0)
    }
}

/// Cross-request SuffixDecoding corpus (NeurIPS 2025): bounded token pool of prior responses indexed by 3-grams,
/// partitioned by `n_vocab` so router model switches never mix foreign token IDs. Controlled by `STRATA_SUFFIX_CORPUS`
/// (default 262144 tokens ~2.3 MiB RAM; `0` disables).
struct GlobalSuffixCorpus {
    n_vocab: usize,
    cap: usize,
    tokens: Vec<u32>,
    head: Vec<u32>,
    prev: Vec<u32>,
}

impl GlobalSuffixCorpus {
    fn new(cap: usize) -> Self {
        Self { n_vocab: 0, cap, tokens: Vec::new(), head: Vec::new(), prev: Vec::new() }
    }

    fn reset(&mut self, n_vocab: usize) {
        self.n_vocab = n_vocab;
        self.tokens.clear();
        self.prev.clear();
        if !self.head.is_empty() { self.head.fill(SUFFIX_EMPTY); }
    }

    fn rebuild_index(&mut self) {
        if self.head.is_empty() { self.head.resize(SUFFIX_HASH_SIZE, SUFFIX_EMPTY); }
        else { self.head.fill(SUFFIX_EMPTY); }
        self.prev.clear();
        self.prev.resize(self.tokens.len(), SUFFIX_EMPTY);
        for i in 2..self.tokens.len() {
            let (a, b, c) = (self.tokens[i - 2], self.tokens[i - 1], self.tokens[i]);
            if a == CORPUS_SEP || b == CORPUS_SEP || c == CORPUS_SEP { continue; }
            let bk = trigram_bucket(a, b, c);
            self.prev[i] = self.head[bk];
            self.head[bk] = i as u32;
        }
    }

    fn append(&mut self, n_vocab: usize, seq: &[u32]) {
        if self.cap == 0 || n_vocab == 0 || seq.len() < 6 { return; }
        if self.n_vocab != n_vocab { self.reset(n_vocab); }
        let take = seq.len().min(self.cap / 2);
        let slice = &seq[seq.len() - take..];
        let need = self.tokens.len() + slice.len() + 1;
        if need > self.cap {
            // Keep the newest half of the corpus and rebuild the trigram index once (amortized O(1)).
            let keep = self.cap / 2;
            let drop_n = self.tokens.len().saturating_sub(keep.saturating_sub(slice.len() + 1));
            self.tokens.drain(..drop_n);
            if !self.tokens.is_empty() && self.tokens.last() != Some(&CORPUS_SEP) {
                self.tokens.push(CORPUS_SEP);
            }
            self.tokens.extend(slice.iter().copied().filter(|&t| (t as usize) < n_vocab));
            self.tokens.push(CORPUS_SEP);
            self.rebuild_index();
            return;
        }
        if self.head.is_empty() { self.head.resize(SUFFIX_HASH_SIZE, SUFFIX_EMPTY); }
        let start = self.tokens.len();
        if start > 0 && self.tokens[start - 1] != CORPUS_SEP {
            self.tokens.push(CORPUS_SEP);
        }
        let seq_start = self.tokens.len();
        self.tokens.extend(slice.iter().copied().filter(|&t| (t as usize) < n_vocab));
        self.tokens.push(CORPUS_SEP);
        self.prev.resize(self.tokens.len(), SUFFIX_EMPTY);
        for i in seq_start.saturating_add(2)..self.tokens.len() - 1 {
            let (a, b, c) = (self.tokens[i - 2], self.tokens[i - 1], self.tokens[i]);
            if a == CORPUS_SEP || b == CORPUS_SEP || c == CORPUS_SEP { continue; }
            let bk = trigram_bucket(a, b, c);
            self.prev[i] = self.head[bk];
            self.head[bk] = i as u32;
        }
    }

    /// Frequency-weighted cross-request suffix lookup: scans up to 32 recent trigram hits, requires `ml >= 4`,
    /// votes by continuation token frequency weighted by match length, and stops at `CORPUS_SEP` or `eos`.
    fn draft(&self, n_vocab: usize, history: &[u32], sampled: u32, max_draft: usize, eos: &[u32]) -> (Vec<u32>, usize) {
        let cur_len = history.len();
        if self.cap == 0 || n_vocab == 0 || self.n_vocab != n_vocab || max_draft == 0 || cur_len < 4 || self.head.is_empty() {
            return (Vec::new(), 0);
        }
        let p1 = history[cur_len - 1];
        let p2 = history[cur_len - 2];
        let mut cur = self.head[trigram_bucket(p2, p1, sampled)];
        // Stack-allocated candidate vote table: (next_tok, score, best_ml, most_recent_end).
        let mut votes = [(0u32, 0u32, 0usize, 0usize); 16];
        let mut n_votes = 0usize;
        let mut hits = 0usize;
        while cur != SUFFIX_EMPTY && hits < 32 {
            let end = cur as usize;
            cur = self.prev.get(end).copied().unwrap_or(SUFFIX_EMPTY);
            if end < 3 || end + 1 >= self.tokens.len() { continue; }
            if self.tokens[end] != sampled || self.tokens[end - 1] != p1 || self.tokens[end - 2] != p2 { continue; }
            let next_tok = self.tokens[end + 1];
            if next_tok == CORPUS_SEP || (next_tok as usize) >= n_vocab || eos.contains(&next_tok) { continue; }
            let max_d = 16.min(end + 1).min(cur_len + 1);
            let mut ml = 3usize;
            while ml < max_d && self.tokens[end - ml] != CORPUS_SEP && self.tokens[end - ml] == history[cur_len - ml] {
                ml += 1;
            }
            if ml < 4 { continue; }
            hits += 1;
            let weight = (ml * ml) as u32;
            if let Some(v) = votes[..n_votes].iter_mut().find(|v| v.0 == next_tok) {
                v.1 = v.1.saturating_add(weight);
                if ml > v.2 { v.2 = ml; v.3 = end; }
            } else if n_votes < votes.len() {
                votes[n_votes] = (next_tok, weight, ml, end);
                n_votes += 1;
            }
        }
        if n_votes == 0 { return (Vec::new(), 0); }
        let &(_, _, best_ml, best_end) = votes[..n_votes].iter().max_by_key(|v| (v.1, v.2, v.3)).unwrap();
        let mut out = Vec::with_capacity(max_draft.min(16));
        let limit = (best_end + 1 + max_draft).min(self.tokens.len());
        for &tok in &self.tokens[best_end + 1..limit] {
            if tok == CORPUS_SEP || (tok as usize) >= n_vocab { break; }
            out.push(tok);
            if eos.contains(&tok) { break; }
        }
        if out.len() < best_ml.min(4).min(max_draft) { return (Vec::new(), 0); }
        (out, best_ml)
    }
}

fn global_suffix_corpus() -> &'static std::sync::RwLock<GlobalSuffixCorpus> {
    static CORPUS: std::sync::OnceLock<std::sync::RwLock<GlobalSuffixCorpus>> = std::sync::OnceLock::new();
    CORPUS.get_or_init(|| {
        let cap = std::env::var("STRATA_SUFFIX_CORPUS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(262_144);
        std::sync::RwLock::new(GlobalSuffixCorpus::new(cap))
    })
}

pub struct NgramDrafter {
    pub cfg: NgramConfig,
    pub history: Vec<u32>,
    eos: Vec<u32>,
    suffix_idx: SuffixIndex,
    corpus_flushed: usize,
    map_k: Option<NgramMap>,
    map_k4v: Option<NgramMap>,
    mod_state: Option<NgramMod>,
    cache_size: usize,
    nc_context: NgramCacheMap,
    nc_dynamic: NgramCacheMap,
    nc_static: NgramCacheMap,
    last_used: Option<SpecType>,
    last_draft_len: usize,
    last_matched_n: usize,
    short_cooldown: usize,
    // Veltra ApexChain + ApexCalib: 7-bucket acceptance (m <= 2, 3, 4-5, 6-8, 9-16, 17-32, 33+) and online cost[T].
    apex_acc: [f64; 7],
    apex_w: [f64; 7],
    apex_cost: [f64; 17],
    apex_ms1: f64,
    apex_last: Vec<u32>,
    dtc: Option<ApexDtc>,
}

const APEX_COST_DEFAULT: [f64; 17] = [
    0.0, 1.00, 1.37, 1.69, 2.06, 2.46, 2.91, 3.37, 3.64,
    4.08, 4.46, 4.95, 5.28, 5.75, 6.06, 6.66, 7.10,
];

fn apex_bucket(m: usize) -> usize {
    match m {
        0..=2 => 0,
        3 => 1,
        4..=5 => 2,
        6..=8 => 3,
        9..=16 => 4,
        17..=32 => 5,
        _ => 6,
    }
}

impl NgramDrafter {
    pub fn new(cfg: NgramConfig, tok: Option<&crate::tokenizer::Tokenizer>) -> anyhow::Result<Self> {
        let eos = tok.map(|t| t.eos_ids()).unwrap_or_default();
        let mut nc_static = match &cfg.lookup_cache_static {
            Some(p) => ngram_cache_load(p, tok)?,
            None => NgramCacheMap::new(),
        };
        let mut nc_dynamic = match &cfg.lookup_cache_dynamic {
            Some(p) if p.exists() => ngram_cache_load(p, tok).unwrap_or_default(),
            _ => NgramCacheMap::new(),
        };
        let pruned = ngram_cache_filter_vocab(&mut nc_static, cfg.n_vocab)
            + ngram_cache_filter_vocab(&mut nc_dynamic, cfg.n_vocab);
        if pruned > 0 {
            crate::say!(
                "note: pruned {pruned} out-of-vocabulary entries (n_vocab={}) from ngram lookup cache",
                cfg.n_vocab
            );
        }
        let map_k = cfg
            .types
            .contains(&SpecType::NgramMapK)
            .then(|| NgramMap::new(cfg.size_n, cfg.size_m, true, cfg.min_hits));
        let map_k4v = cfg
            .types
            .contains(&SpecType::NgramMapK4v)
            .then(|| NgramMap::new(cfg.size_n, cfg.size_m, false, cfg.min_hits));
        let mod_state = cfg
            .types
            .contains(&SpecType::NgramMod)
            .then(|| NgramMod::new(cfg.mod_n_match, cfg.mod_n_min, cfg.draft_max));
        let dtc_on = std::env::var_os("STRATA_APEX_DTC").is_none_or(|v| v != "0");
        let codec: Option<std::sync::Arc<dyn DtcCodec>> = tok.map(|t| std::sync::Arc::new(t.dtc_tok()) as std::sync::Arc<dyn DtcCodec>);
        let dtc = dtc_on.then(|| ApexDtc::new(codec, 0));

        Ok(Self {
            cfg,
            history: Vec::new(),
            eos,
            suffix_idx: SuffixIndex::new(),
            corpus_flushed: 0,
            map_k,
            map_k4v,
            mod_state,
            cache_size: 0,
            nc_context: NgramCacheMap::new(),
            nc_dynamic,
            nc_static,
            last_used: None,
            last_draft_len: 0,
            last_matched_n: 0,
            short_cooldown: 0,
            apex_acc: [0.30, 0.45, 0.60, 0.72, 0.82, 0.90, 0.95],
            apex_w: [4.0; 7],
            apex_cost: APEX_COST_DEFAULT,
            apex_ms1: 0.0,
            apex_last: Vec::new(),
            dtc,
        })
    }

    fn flush_dynamic_context(&mut self) {
        if self.cfg.n_vocab > 0 && self.history.len() > self.corpus_flushed + 5 {
            if let Ok(mut c) = global_suffix_corpus().write() {
                c.append(self.cfg.n_vocab, &self.history[self.corpus_flushed..]);
            }
            self.corpus_flushed = self.history.len();
        }
        if self.cfg.lookup_cache_dynamic.is_some() {
            if self.cache_size < self.history.len() {
                let nnew = self.history.len() - self.cache_size;
                ngram_cache_update(&mut self.nc_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &self.history, nnew);
                self.cache_size = self.history.len();
            }
            if !self.nc_context.is_empty() {
                ngram_cache_merge(&mut self.nc_dynamic, &self.nc_context);
            }
        }
    }

    pub fn reset(&mut self) {
        self.flush_dynamic_context();
        self.history.clear();
        self.suffix_idx.clear();
        self.corpus_flushed = 0;
        self.nc_context.clear();
        self.cache_size = 0;
        self.last_used = None;
        self.last_draft_len = 0;
        self.last_matched_n = 0;
        self.short_cooldown = 0;
        if let Some(m) = &mut self.map_k {
            m.begin(&[]);
        }
        if let Some(m) = &mut self.map_k4v {
            m.begin(&[]);
        }
        if let Some(d) = &mut self.dtc {
            d.reset(0);
        }
    }

    /// Initialize or replace history with `prompt` (called by `prefill` and `prefill_cached`).
    pub fn begin(&mut self, prompt: &[u32]) {
        let fresh = !prompt.starts_with(&self.history);
        if fresh {
            self.flush_dynamic_context();
            self.nc_context.clear();
            self.cache_size = 0;
            self.suffix_idx.clear();
        }
        self.history.clear();
        self.history.extend_from_slice(prompt);
        self.corpus_flushed = self.history.len();
        if self.cfg.types.contains(&SpecType::Suffix) {
            self.suffix_idx.sync(&self.history);
        }
        self.last_used = None;
        self.last_draft_len = 0;
        self.last_matched_n = 0;
        self.short_cooldown = 0;
        if let Some(d) = &mut self.dtc {
            if fresh { d.reset(prompt.len()); }
            d.feed(&self.history);
        }
        if let Some(m) = &mut self.map_k {
            m.begin(&self.history);
        }
        if let Some(m) = &mut self.map_k4v {
            m.begin(&self.history);
        }
        if let Some(m) = &mut self.mod_state {
            m.begin(&self.history);
        }
    }

    /// Like `draft`, also returning the matched prefix order (`0` for non-suffix drafters).
    pub fn draft_with_order(&mut self, sampled: u32, max_draft: usize) -> (Vec<u32>, usize) {
        let d = self.draft(sampled, max_draft);
        let n = if d.is_empty() { 0 } else { self.last_matched_n };
        (d, n)
    }

    /// Observe elapsed time of a `T`-token verify step to calibrate `apex_cost[T] = t(T) / t(1)`.
    pub fn observe_verify_cost(&mut self, nt: usize, ms: f64) {
        if ms <= 0.0 || nt == 0 || nt >= self.apex_cost.len() { return; }
        if nt == 1 {
            self.apex_ms1 = if self.apex_ms1 > 0.0 { 0.9 * self.apex_ms1 + 0.1 * ms } else { ms };
            return;
        }
        if self.apex_ms1 <= 0.0 { return; }
        let ratio = (ms / self.apex_ms1).clamp(0.7 * self.apex_cost[nt], 1.4 * self.apex_cost[nt]);
        self.apex_cost[nt] = (0.92 * self.apex_cost[nt] + 0.08 * ratio).max(1.0);
    }

    fn apex_choose_len(&self, m: usize, max_len: usize) -> usize {
        if m == 0 || max_len == 0 { return max_len; }
        let mut prod = 1.0;
        let mut e = 1.0;
        let mut best_g = 1.0 / self.apex_cost[1];
        let mut best_k = 0usize;
        let hi = max_len.min(self.apex_cost.len() - 2);
        for k in 1..=hi {
            prod *= self.apex_acc[apex_bucket(m + k - 1)];
            e += prod;
            let g = e / self.apex_cost[k + 1];
            if g > best_g * 1.0001 {
                best_g = g;
                best_k = k;
            }
        }
        // Keep >= 1 when matched so short matches can still warm up and test acceptance cleanly.
        best_k.max(1)
    }

    /// Propose up to `max_draft` tokens following `sampled` (which is not yet in `self.history`).
    pub fn draft(&mut self, sampled: u32, max_draft: usize) -> Vec<u32> {
        let cap = max_draft.min(self.cfg.draft_max);
        self.last_used = None;
        self.last_draft_len = 0;
        self.last_matched_n = 0;
        if cap == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &ty in &self.cfg.types {
            let (res, mn) = match ty {
                SpecType::None => (Vec::new(), 0),
                SpecType::Suffix => {
                    if self.short_cooldown == 0 {
                        self.suffix_idx.sync(&self.history);
                        let (r, mn) = self.suffix_idx.draft(&self.history, sampled, cap, &self.eos);
                        if !r.is_empty() {
                            (r, mn)
                        } else if self.cfg.n_vocab > 0 {
                            global_suffix_corpus()
                                .read()
                                .map(|c| c.draft(self.cfg.n_vocab, &self.history, sampled, cap, &self.eos))
                                .unwrap_or_else(|_| (Vec::new(), 0))
                        } else {
                            (Vec::new(), 0)
                        }
                    } else {
                        (Vec::new(), 0)
                    }
                }
                SpecType::NgramSimple => {
                    let mut r = ngram_simple_draft_eos(&self.history, sampled, self.cfg.size_n, self.cfg.size_m, cap, &self.eos);
                    let mut mn = if r.is_empty() { 0 } else { self.cfg.size_n };
                    if r.is_empty() && self.short_cooldown == 0 {
                        if self.cfg.size_n > 6 {
                            r = ngram_simple_draft_eos(&self.history, sampled, 6, self.cfg.size_m, cap, &self.eos);
                            if !r.is_empty() { mn = 6; }
                        }
                        if r.is_empty() && self.cfg.size_n > 4 {
                            r = ngram_simple_draft_eos(&self.history, sampled, 4, self.cfg.size_m, cap.min(8), &self.eos);
                            if !r.is_empty() { mn = 4; }
                        }
                    }
                    (r, mn)
                }
                SpecType::NgramMapK => (self.map_k.as_mut().map_or_else(Vec::new, |m| m.draft(&self.history, sampled, cap)), 0),
                SpecType::NgramMapK4v => (self.map_k4v.as_mut().map_or_else(Vec::new, |m| m.draft(&self.history, sampled, cap)), 0),
                SpecType::NgramMod => (self.mod_state.as_mut().map_or_else(Vec::new, |m| m.draft(&self.history, sampled, cap)), 0),
                SpecType::NgramCache => {
                    self.history.push(sampled);
                    if self.cache_size < self.history.len() {
                        let nnew = self.history.len() - self.cache_size;
                        ngram_cache_update(&mut self.nc_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &self.history, nnew);
                        self.cache_size = self.history.len();
                    }
                    self.history.pop();
                    let exact = if self.short_cooldown == 0 {
                        ngram_simple_draft_eos(&self.history, sampled, 6, self.cfg.size_m, cap, &self.eos)
                    } else {
                        Vec::new()
                    };
                    if !exact.is_empty() {
                        (exact, 6)
                    } else if self.short_cooldown == 0 || !self.nc_static.is_empty() || !self.nc_dynamic.is_empty() {
                        let cache_cap = if self.nc_static.is_empty() && self.nc_dynamic.is_empty() {
                            cap.min(6)
                        } else {
                            cap
                        };
                        (ngram_cache_draft(
                            &self.history,
                            sampled,
                            cache_cap,
                            2,
                            LLAMA_NGRAM_MAX,
                            &self.nc_context,
                            &self.nc_dynamic,
                            &self.nc_static,
                        ), 0)
                    } else {
                        (Vec::new(), 0)
                    }
                }
            };
            if !res.is_empty() {
                self.last_used = Some(ty);
                self.last_matched_n = mn;
                out = res;
                break;
            }
        }
        if out.is_empty()
            && !self.cfg.types.contains(&SpecType::NgramCache)
            && (!self.nc_static.is_empty() || !self.nc_dynamic.is_empty())
        {
            let res = ngram_cache_draft(
                &self.history,
                sampled,
                cap,
                3,
                LLAMA_NGRAM_MAX,
                &NgramCacheMap::new(),
                &self.nc_dynamic,
                &self.nc_static,
            );
            if !res.is_empty() {
                self.last_used = Some(SpecType::NgramCache);
                out = res;
            }
        }
        if let Some(pos) = out.iter().position(|t| self.eos.contains(t)) {
            out.truncate(pos + 1);
        }
        if let Some(dtc) = self.dtc.as_mut() {
            dtc.feed(&self.history);
            if self.last_matched_n >= 8 {
                if let Some(src_end) = find_suffix_src_end(&self.history, sampled, self.last_matched_n) {
                    dtc.anchor(self.last_matched_n, src_end);
                }
            }
            if out.is_empty() && dtc.usable() {
                self.history.push(sampled);
                dtc.feed(&self.history);
                let dtc_draft = dtc.draft(&self.history, cap, 4);
                self.history.pop();
                if !dtc_draft.is_empty() {
                    self.last_used = Some(SpecType::Suffix);
                    self.last_matched_n = dtc.run.min(16);
                    out = dtc_draft;
                }
            }
        }
        if self.cfg.n_vocab > 0 {
            if let Some(pos) = out.iter().position(|&t| (t as usize) >= self.cfg.n_vocab) {
                out.truncate(pos);
            }
        }
        self.last_draft_len = out.len();
        if self.last_matched_n > 0 && out.len() > 1 {
            let opt_k = self.apex_choose_len(self.last_matched_n, out.len());
            out.truncate(opt_k);
            self.last_draft_len = out.len();
        }
        self.apex_last.clear();
        self.apex_last.extend_from_slice(&out);
        out
    }

    /// The draft returned by the last `draft`/`draft_with_order` will not be verified as-is (grammar pruned it, or
    /// another drafter took over): drop its pending statistics so `accept` does not score foreign tokens or put the
    /// N-gram drafter on a cooldown for tokens the sampler was not allowed to pick. `accept` still records history.
    pub fn abandon_draft(&mut self) {
        self.apex_last.clear();
        self.last_matched_n = 0;
        self.last_used = None;
        self.last_draft_len = 0;
    }

    /// Record the tokens accepted in this step (`[sampled, accepted_drafts..]`) and notify the active drafter.
    pub fn accept(&mut self, accepted_tokens: &[u32]) {
        let n_accepted_drafts = accepted_tokens.len().saturating_sub(1);
        if self.last_matched_n > 0 && !self.apex_last.is_empty() {
            for (j, &pred) in self.apex_last.iter().enumerate() {
                let b = apex_bucket(self.last_matched_n + j);
                let hit = j < n_accepted_drafts && accepted_tokens.get(j + 1) == Some(&pred);
                self.apex_w[b] = (self.apex_w[b] + 1.0).min(32.0);
                self.apex_acc[b] += ((if hit { 1.0 } else { 0.0 }) - self.apex_acc[b]) / self.apex_w[b];
                if !hit { break; }
            }
        }
        self.apex_last.clear();
        if self.short_cooldown > 0 {
            self.short_cooldown -= 1;
        }
        if self.last_draft_len > 0 && n_accepted_drafts == 0 {
            self.short_cooldown = 8;
        }
        match self.last_used {
            Some(SpecType::NgramMapK) => {
                if let Some(m) = &mut self.map_k {
                    m.accept(n_accepted_drafts);
                }
            }
            Some(SpecType::NgramMapK4v) => {
                if let Some(m) = &mut self.map_k4v {
                    m.accept(n_accepted_drafts);
                }
            }
            Some(SpecType::NgramMod) => {
                if let Some(m) = &mut self.mod_state {
                    m.accept(n_accepted_drafts);
                }
            }
            _ => {}
        }
        self.history.extend_from_slice(accepted_tokens);
        if self.cfg.types.contains(&SpecType::Suffix) {
            self.suffix_idx.sync(&self.history);
        }
        if let Some(dtc) = self.dtc.as_mut() {
            dtc.feed(&self.history);
        }
    }

    /// Persist the dynamic lookup cache to disk if configured.
    pub fn save_dynamic(&mut self) -> anyhow::Result<()> {
        self.flush_dynamic_context();
        let Some(path) = &self.cfg.lookup_cache_dynamic else {
            return Ok(());
        };
        if !self.nc_dynamic.is_empty() {
            ngram_cache_save(&self.nc_dynamic, path)?;
        }
        Ok(())
    }
}

impl Drop for NgramDrafter {
    fn drop(&mut self) {
        let _ = self.save_dynamic();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_simple_finds_exact_match_and_respects_draft_max() {
        // Build a 100-token sequence with a repeated 30-token block.
        let mut tokens: Vec<u32> = (1..=80).collect();
        // Repeat tokens 20..32 (12 tokens) at the end: 20..31 in history, 31 as `sampled`.
        tokens.extend(20..31);
        let draft = ngram_simple_draft(&tokens, 31, 12, 48, 16);
        assert_eq!(draft, (32..48).collect::<Vec<u32>>());
    }

    #[test]
    fn ngram_map_k_and_k4v_draft_and_adapt_acceptance() {
        let mut tokens: Vec<u32> = (1..=100).collect();
        tokens.extend(10..21);
        let mut map = NgramMap::new(12, 16, true, 1);
        map.begin(&tokens);
        let d1 = map.draft(&tokens, 21, 16);
        assert_eq!(d1, (22..38).collect::<Vec<u32>>());
        map.accept(5);
        let d2 = map.draft(&tokens, 21, 16);
        assert_eq!(d2.len(), 5);
    }

    #[test]
    fn ngram_mod_hashes_and_drafts_long_sequences() {
        let mut mod_drafter = NgramMod::new(8, 2, 16);
        let prompt: Vec<u32> = (100..200).collect();
        mod_drafter.begin(&prompt);
        let mut ctx = prompt.clone();
        ctx.extend_from_slice(&prompt[10..17]);
        let draft = mod_drafter.draft(&ctx, prompt[17], 12);
        assert_eq!(draft, prompt[18..30].to_vec());
    }

    #[test]
    fn ngram_cache_roundtrip_and_draft() {
        let mut cache = NgramCacheMap::new();
        let seq = vec![10u32, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        ngram_cache_update(&mut cache, 1, 4, &seq, seq.len());
        let tmp = std::env::temp_dir().join("strata_test_ngram_cache.bin");
        ngram_cache_save(&cache, &tmp).unwrap();
        let loaded = ngram_cache_load(&tmp, None).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(cache.len(), loaded.len());
        let draft = ngram_cache_draft(&[10, 20], 30, 4, 1, 4, &loaded, &NgramCacheMap::new(), &NgramCacheMap::new());
        assert_eq!(draft, vec![40, 50, 10, 20]);
    }

    #[test]
    fn test_ngram_cache_draft_short_history() {
        let empty = NgramCacheMap::new();
        let draft = ngram_cache_draft(&[], 42, 4, 1, 4, &empty, &empty, &empty);
        assert!(draft.is_empty());
        let mut c = NgramCacheMap::new();
        ngram_cache_update(&mut c, 1, 4, &[], 1);
        ngram_cache_update(&mut c, 1, 4, &[42], 1);
        assert!(c.is_empty());
    }

    #[test]
    fn test_ngram_cache_vocab_filter() {
        let mut cache = NgramCacheMap::new();
        // Token ID 231622 comes from a 248320-vocab model; target is 151936-vocab Qwen3-30B-A3B.
        let cross_seq = vec![10u32, 20, 231_622, 10, 20, 231_622, 10, 20, 231_622];
        ngram_cache_update(&mut cache, 1, 4, &cross_seq, cross_seq.len());
        let valid_seq = vec![10u32, 20, 30, 10, 20, 30, 10, 20, 30];
        ngram_cache_update(&mut cache, 1, 4, &valid_seq, valid_seq.len());
        let tmp = std::env::temp_dir().join("strata_test_ngram_vocab_filter.bin");
        ngram_cache_save(&cache, &tmp).unwrap();
        let cfg = NgramConfig {
            types: vec![SpecType::NgramCache],
            n_vocab: 151_936,
            lookup_cache_static: Some(tmp.clone()),
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        let _ = std::fs::remove_file(&tmp);
        drafter.begin(&[10]);
        let drafted = drafter.draft(20, 8);
        assert!(drafted.iter().all(|&t| (t as usize) < 151_936));
        assert_eq!(drafted.first().copied(), Some(30));
    }

    #[test]
    fn test_ngram_cache_try_draft_primary_indexes_by_ngram_len() {
        let mut cache = NgramCacheMap::new();
        // Single occurrence of [10, 20, 30] -> 40. With nmin=2, a 3-token context key must consult
        // DRAFT_MIN_SAMPLE_SIZE_LAX[2] (= 1), not index [1] (= 2).
        let seq = vec![10u32, 20, 30, 40];
        ngram_cache_update(&mut cache, 2, 4, &seq, seq.len());
        let draft = ngram_cache_draft(&[10, 20], 30, 2, 2, 4, &cache, &NgramCacheMap::new(), &NgramCacheMap::new());
        assert_eq!(draft, vec![40]);
    }

    #[test]
    fn apex_chain_calibrates_and_trims_short_low_acc_drafts() {
        let cfg = NgramConfig { types: vec![SpecType::NgramSimple], size_n: 4, draft_max: 16, ..Default::default() };
        let mut d = NgramDrafter::new(cfg, None).unwrap();
        d.observe_verify_cost(1, 10.0);
        d.observe_verify_cost(8, 36.0);
        let mut hist: Vec<u32> = (1..=30).collect();
        hist.extend_from_slice(&[5, 6, 7]);
        for _ in 0..10 {
            d.begin(&hist);
            let p = d.draft(8, 12);
            assert!(!p.is_empty());
            // Accept first draft token (9), reject the rest -> drops higher buckets while keeping m=4 positive.
            d.accept(&[8, p[0]]);
        }
        d.begin(&hist);
        let trimmed = d.draft(8, 12);
        assert!(trimmed.len() < 12, "expected ApexChain cost-aware trim below 12, got {}", trimmed.len());
    }

    #[test]
    fn apex_dtc_bridges_inline_edit_and_synthesizes_rename() {
        struct WordTok(Vec<String>);
        impl DtcCodec for WordTok {
            fn piece(&self, id: u32) -> &[u8] {
                self.0.get(id as usize).map_or(b"", String::as_bytes)
            }
            fn encode(&self, text: &str) -> Vec<u32> {
                text.split(' ')
                    .filter(|s| !s.is_empty())
                    .filter_map(|w| {
                        let key = format!(" {w}");
                        self.0.iter().position(|v| v == &key).map(|i| i as u32)
                    })
                    .collect()
            }
        }
        let mut vocab: Vec<String> = (0..21).map(|i| format!(" w{i}")).collect();
        vocab.push(" parcel_price".into()); // 21
        vocab.push(" quote_parcel".into()); // 22
        let codec = std::sync::Arc::new(WordTok(vocab));
        let mut prompt: Vec<u32> = (1..=10).collect();
        prompt.push(21);
        prompt.extend([11, 12, 13, 21, 14, 15, 16, 17, 18]);

        let mut dtc = ApexDtc::new(Some(codec), prompt.len());
        dtc.feed(&prompt);
        let mut ctx = prompt.clone();
        ctx.extend(1..=10);
        dtc.feed(&ctx);
        dtc.anchor(10, 10);
        assert!(dtc.usable());
        ctx.extend([22, 11, 12, 13]);
        dtc.feed(&ctx);
        assert!(dtc.usable());
        let d = dtc.draft(&ctx, 4, 4);
        assert_eq!(d.first().copied(), Some(22), "ApexDtc must synthesize rename quote_parcel (22) at second occurrence, got {d:?}");
    }

    #[test]
    fn suffix_single_pass_matches_multipass_reference() {
        fn ref_multi(tokens: &[u32], sampled: u32, max_draft: usize, eos: &[u32]) -> (Vec<u32>, usize) {
            let cur_len = tokens.len();
            if max_draft == 0 || cur_len < 6 { return (Vec::new(), 0); }
            for n in [16usize, 12, 8, 6, 4] {
                if cur_len <= n + 1 { continue; }
                let d = ngram_simple_draft_eos(tokens, sampled, n, 48, max_draft, eos);
                if d.len() >= n.min(4).min(max_draft) { return (d, n); }
            }
            if cur_len > 10 && max_draft >= 4 {
                let p = &tokens[cur_len - 2..cur_len];
                let mut hits = [0usize; 2];
                let mut nh = 0usize;
                for j in (1..=cur_len - 7).rev() {
                    if tokens[j] == p[0] && tokens[j + 1] == p[1] && tokens[j + 2] == sampled {
                        hits[nh] = j + 3;
                        nh += 1;
                        if nh == 2 { break; }
                    }
                }
                if nh == 2 && hits[0] + 4 <= cur_len && hits[1] + 4 <= cur_len {
                    let avail = (cur_len - hits[0]).min(cur_len - hits[1]).min(max_draft);
                    let same = (0..avail).take_while(|&i| tokens[hits[0] + i] == tokens[hits[1] + i]).count();
                    if same >= 4 { return (tokens[hits[0]..hits[0] + same].to_vec(), 3); }
                }
            }
            (Vec::new(), 0)
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed as u32) % 9
        };
        for case in 0..80 {
            let len = 5 + (case % 90);
            let toks: Vec<u32> = (0..len).map(|_| next_u32()).collect();
            let sampled = next_u32();
            let max_d = 1 + (case % 16);
            let eos = if case % 3 == 0 { [8u32].as_slice() } else { &[] };
            assert_eq!(suffix_draft_with_order(&toks, sampled, max_d, eos), ref_multi(&toks, sampled, max_d, eos), "case {case}");
            let mut idx = SuffixIndex::new();
            idx.sync(&toks);
            assert_eq!(idx.draft(&toks, sampled, max_d, eos), ref_multi(&toks, sampled, max_d, eos), "indexed case {case}");
        }
    }

    #[test]
    fn global_suffix_corpus_votes_by_frequency_and_isolates_vocabs_and_requests() {
        let mut corpus = GlobalSuffixCorpus::new(4096);
        // Request 1 & 2 share suffix [10, 11, 12, 13] -> [20, 21, 22, 23, 24] twice; Request 3 diverges once -> [90, 91, 92, 93].
        corpus.append(1000, &[1, 2, 10, 11, 12, 13, 20, 21, 22, 23, 24]);
        corpus.append(1000, &[3, 4, 10, 11, 12, 13, 90, 91, 92, 93]);
        corpus.append(1000, &[5, 6, 10, 11, 12, 13, 20, 21, 22, 23, 24]);
        let (draft, ml) = corpus.draft(1000, &[50, 10, 11, 12], 13, 8, &[]);
        assert_eq!(ml, 4);
        assert_eq!(draft, vec![20, 21, 22, 23, 24]);
        // Must not cross request separator or leak across different vocab sizes.
        assert_eq!(corpus.draft(2000, &[50, 10, 11, 12], 13, 8, &[]).0, Vec::<u32>::new());
        // Appending under new vocab resets cleanly.
        corpus.append(2000, &[100, 101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(corpus.draft(1000, &[50, 10, 11, 12], 13, 8, &[]).0, Vec::<u32>::new());
        assert_eq!(corpus.draft(2000, &[99, 100, 101, 102], 103, 4, &[]).0, vec![104, 105, 106, 107]);
    }
}
