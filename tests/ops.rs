use rusting_strata::ops::*;

#[test]
fn rms() {
    let mut o = [0f32; 2];
    rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.0, &mut o);
    let s = 12.5f32.sqrt();
    assert!((o[0] - 3.0 / s).abs() < 1e-6 && (o[1] - 8.0 / s).abs() < 1e-6);
}
#[test]
fn l2() {
    let mut x = [3.0, 4.0];
    l2_norm(&mut x, 1e-6);
    assert!((x[0] - 0.6).abs() < 1e-6);
}
#[test]
fn softplus_values() {
    assert!((softplus(30.0) - 30.0).abs() < 1e-5);
    assert!((softplus(0.0) - 2f32.ln()).abs() < 1e-6);
}
#[test]
fn rope_pos0_identity() {
    let mut x: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let y = x.clone();
    rope_neox(&mut x, 4, 0, 1e7);
    assert_eq!(x, y);
}
#[test]
fn rope_rotates_pairs() {
    let mut x = vec![1.0, 0.0, 0.0, 0.0, 9.0]; // n_rot 4: pairs (0,2), (1,3)
    rope_neox(&mut x, 4, 1, 10000.0); // theta0 = 1 rad
    assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6 && x[4] == 9.0);
}
#[test]
fn topk() { assert_eq!(top_k(&[0.1, 0.5, 0.2, 0.5], 2), vec![1, 3]); }
#[test]
fn attention_sink_is_an_extra_softmax_logit() {
    let mut x = [0f32, 0.0];
    softmax_sink(&mut x, None);
    assert_eq!(x, [0.5, 0.5]);
    let mut x = [0f32, 0.0];
    softmax_sink(&mut x, Some(0.0));
    assert!((x[0] - 1.0 / 3.0).abs() < 1e-6 && (x[1] - 1.0 / 3.0).abs() < 1e-6);
    let mut x = [0f32];
    softmax_sink(&mut x, Some(-100.0));
    assert_eq!(x, [1.0]);
}
#[test]
fn softmax_sums_to_one() {
    let mut x = [1.0, 2.0, 3.0];
    softmax(&mut x);
    assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6 && x[2] > x[1]);
}
#[test]
fn sampler_cuts_and_matches_softmax() {
    let l = [2.0f32.ln(), 1.0f32.ln(), 1.0f32.ln(), -50.0]; // probabilities 1/2, 1/4, 1/4, ~0
    assert_eq!(Sampler::greedy().pick(&l).unwrap(), 0);
    let mut s = Sampler { temp: 1.0, top_k: 0, top_p: 1.0, rng: 7, ..Sampler::greedy() };
    let mut n = [0usize; 4];
    for _ in 0..20000 { n[s.pick(&l).unwrap()] += 1; }
    assert!(n[3] == 0 && (n[0] as f32 / 20000.0 - 0.5).abs() < 0.02 && (n[1] as f32 / 20000.0 - 0.25).abs() < 0.02, "{n:?}");
    let mut s = Sampler { temp: 1.0, top_k: 0, top_p: 0.5, rng: 7, ..Sampler::greedy() };
    assert!((0..100).all(|_| s.pick(&l).unwrap() == 0));
    let mut s = Sampler { temp: 1.0, top_k: 2, top_p: 1.0, rng: 7, ..Sampler::greedy() };
    assert!((0..100).all(|_| s.pick(&l).unwrap() < 2));
    // A temperature so small that m - 21 * temp rounds to m must still keep the best token.
    let mut s = Sampler { temp: 1e-9, top_k: 0, top_p: 1.0, rng: 7, ..Sampler::greedy() };
    assert_eq!(s.pick(&[1.0, 10.0, 3.0]).unwrap(), 1);
    // Logits with no finite value are an error, not a panic, sampled or greedy.
    let bad = [f32::NAN, f32::INFINITY, f32::NAN];
    assert!(s.pick(&bad).is_err() && s.accept(&bad, 0).is_err() && Sampler::greedy().pick(&bad).is_err());
}
#[test]
fn sampler_accept_keeps_the_distribution() {
    // Keeping draft d with its probability, else drawing from the rest, must give the probabilities of `pick`, for a
    // likely draft, an unlikely one and one outside the candidates.
    let l = [2.0f32.ln(), 1.0f32.ln(), 1.0f32.ln(), -50.0]; // 1/2, 1/4, 1/4, ~0
    for d in [0, 1, 3] {
        let mut s = Sampler { temp: 1.0, top_k: 0, top_p: 1.0, rng: 7, ..Sampler::greedy() };
        let mut n = [0usize; 4];
        for _ in 0..40000 { n[s.accept(&l, d).unwrap().unwrap_or(d)] += 1; }
        let f = |i: usize| n[i] as f32 / 40000.0;
        assert!(n[3] == 0 && (f(0) - 0.5).abs() < 0.015 && (f(1) - 0.25).abs() < 0.015, "d {d}: {n:?}");
    }
}

#[test]
fn sampler_accept_dist_keeps_the_distribution() {
    // Leviathan rejection sampling (`draft_dist` + `accept_dist`) must preserve the exact target distribution
    // regardless of the draft logit distribution (uniform, aligned, anti-aligned) and under top_k / top_p truncation.
    let target = [2.0f32.ln(), 1.0f32.ln(), 1.0f32.ln(), -50.0]; // 1/2, 1/4, 1/4, ~0
    let drafts = [
        [0.0f32, 0.0, 0.0, 0.0],              // uniform draft
        [4.0, 2.0, 1.0, -10.0],               // aligned peaked draft
        [-2.0, 0.0, 3.0, 1.0],                // anti-aligned draft putting mass on low-prob tokens
    ];
    for q_logits in drafts {
        let mut s = Sampler { temp: 1.0, rng: 17, ..Sampler::greedy() };
        let mut n = [0usize; 4];
        for _ in 0..40000 {
            let (d, q) = s.draft_dist(&q_logits).unwrap();
            let out = s.accept_dist(&target, d as usize, &q).unwrap().unwrap_or(d as usize);
            n[out] += 1;
        }
        let f = |i: usize| n[i] as f32 / 40000.0;
        assert!(
            n[3] == 0 && (f(0) - 0.5).abs() < 0.018 && (f(1) - 0.25).abs() < 0.018 && (f(2) - 0.25).abs() < 0.018,
            "draft {q_logits:?}: {n:?}"
        );
    }
    let mut s = Sampler { temp: 1.0, top_k: 2, top_p: 0.9, rng: 9, ..Sampler::greedy() };
    for _ in 0..2000 {
        let (d, q) = s.draft_dist(&[0.0, 0.0, 5.0, 5.0]).unwrap();
        let out = s.accept_dist(&target, d as usize, &q).unwrap().unwrap_or(d as usize);
        assert!(out < 2, "top_k=2 violated: {out}");
    }
}

#[test]
fn repeat_penalty_looks_at_the_last_tokens_only() {
    let picks = |s: &mut Sampler, l: &[f32], n: usize| (0..n).map(|_| s.pick(l).unwrap()).collect::<Vec<_>>();
    // A positive logit in the window is divided by the penalty. With a window of 1, token 0 is free again after
    // one other token; with 2, the third pick must leave both.
    let l = [2.0f32, 1.8, 1.5];
    assert_eq!(picks(&mut Sampler { repeat: 2.0, last_n: 1, ..Sampler::greedy() }, &l, 4), [0, 1, 0, 1]);
    assert_eq!(picks(&mut Sampler { repeat: 2.0, last_n: 2, ..Sampler::greedy() }, &l, 4), [0, 1, 2, 0]);
    // A negative logit is multiplied (dividing would raise it).
    assert_eq!(picks(&mut Sampler { repeat: 2.0, ..Sampler::greedy() }, &[-1.0, -1.5], 2), [0, 1]);
    // Token 0 is 70 tokens back: outside the default window of 64, inside the whole reply (-1); 0 is off.
    for (last_n, want) in [(64, 0), (-1, 1), (0, 0)] {
        let mut s = Sampler { repeat: 2.0, last_n, ..Sampler::greedy() };
        s.note(0);
        for _ in 0..70 { s.note(2); }
        assert_eq!(s.pick(&l).unwrap(), want, "penalty_last_n {last_n}");
    }
    // The default (1) changes nothing.
    assert_eq!(picks(&mut Sampler::greedy(), &l, 3), [0, 0, 0]);
}

#[test]
fn penalties_push_away_from_returned_tokens() {
    // Token 0 is a bit more likely; a presence penalty larger than the gap makes the sampler leave it after once.
    let l = [1.0f32, 0.5, -10.0];
    let mut s = Sampler { presence: 2.0, ..Sampler::greedy() };
    assert_eq!(s.pick(&l).unwrap(), 0);
    assert_eq!(s.pick(&l).unwrap(), 1);
    let mut s = Sampler { temp: 1e-3, top_k: 0, top_p: 1.0, rng: 7, frequency: 0.3, ..Sampler::greedy() };
    let picks: Vec<_> = (0..4).map(|_| s.pick(&l).unwrap()).collect();
    assert_eq!(picks, [0, 0, 1, 0]);
    // A rejected draft draws from the rest, and that draw counts too.
    let mut s = Sampler { temp: 1e-3, presence: 5.0, ..Sampler::greedy() };
    s.hist.push(0);
    assert_eq!(s.accept(&l, 0).unwrap(), Some(1));
    assert_eq!(s.hist, [0, 1]);
    // The same with a draft distribution (DFlash and external draft models).
    let mut s = Sampler { temp: 1e-3, presence: 5.0, ..Sampler::greedy() };
    s.hist.push(0);
    assert_eq!(s.accept_dist(&l, 0, &[(0, 1.0)]).unwrap(), Some(1));
    assert_eq!(s.hist, [0, 1]);
}

/// Issue 175: presence and frequency count only the last `last_n` tokens, as in llama.cpp; a token said 500 times
/// over a long reply loses at most `presence + frequency * last_n`.
#[test]
fn frequency_penalty_has_a_window() {
    let l = [1.0f32, 0.0];
    let mut s = Sampler { frequency: 0.2, presence: 0.1, ..Sampler::greedy() };
    s.hist = vec![0; 500];
    assert_eq!(s.pick(&l).unwrap(), 1);  // 0 still loses 0.1 + 0.2 * 64
    s.last_n = 2;
    s.hist.extend([1, 1]);
    assert_eq!(s.pick(&l).unwrap(), 0);  // only 1 1 counted now
    s.last_n = 0;
    s.hist = vec![0; 10];
    assert_eq!(s.pick(&l).unwrap(), 0);  // 0 turns every penalty off
}

#[test]
fn dry_penalizes_extending_a_repeat() {
    // The reply so far is 1 2 3 4 1 2 3: after "1 2 3" came 4 before, so 4 loses 0.8 * 1.75^(3-2).
    let l = [-10.0f32, -10.0, -10.0, -10.0, 1.0, 0.0];
    let mut s = Sampler { dry_mult: 0.8, ..Sampler::greedy() };
    s.hist = vec![1, 2, 3, 4, 1, 2, 3];
    let p = s.dry_penalties();
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].0, 4);
    assert!((p[0].1 - 1.4).abs() < 1e-5);
    assert_eq!(s.pick(&l).unwrap(), 5);
    // A breaker inside the match cuts it to 1 token, below the allowed length: no penalty.
    let mut s = Sampler { dry_mult: 0.8, dry_breakers: std::sync::Arc::new(vec![false, false, true, false, false, false]), ..Sampler::greedy() };
    s.hist = vec![1, 2, 3, 4, 1, 2, 3];
    assert!(s.dry_penalties().is_empty());
    assert_eq!(s.pick(&l).unwrap(), 4);
}

#[test]
fn no_penalties_inside_tool_calls() {
    let l = [1.0f32, 0.5, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0];
    let mut s = Sampler { presence: 5.0, tool_tags: Some((8, 9)), ..Sampler::greedy() };
    assert_eq!(s.pick(&l).unwrap(), 0);
    assert_eq!(s.pick(&l).unwrap(), 1);  // 0 is penalized outside a tool call
    s.note(8);
    assert!(s.in_tool);
    assert_eq!(s.pick(&l).unwrap(), 0);  // inside: the plain logits
    s.note(9);
    assert!(!s.in_tool);
    assert_eq!(s.hist, vec![0, 1]);
}

#[test]
fn think_guard_blocks_eos_until_exit_and_supports_spec_prefix() {
    use rusting_strata::ops::ThinkGuard;
    // Token ids: 0=word, 1=</think>, 2=<tool_call>, 3=eos
    let mut s = Sampler::greedy();
    s.set_think_guard(vec![3], vec![1, 2]);
    let l = [1.0f32, 2.0, 0.5, 10.0]; // eos=3 has highest logit
    assert_eq!(s.pick(&l).unwrap(), 1); // masked eos -> picks </think>=1, which exits guard
    assert!(!s.think_guard_active());
    assert_eq!(s.pick(&l).unwrap(), 3); // now eos is allowed

    // Tool call also exits think guard; sampling with temp > 0 respects mask too.
    let mut s2 = Sampler { temp: 1.0, rng: 42, ..Sampler::greedy() };
    s2.set_think_guard(vec![3], vec![1, 2]);
    for _ in 0..8 {
        assert_ne!(s2.pick(&l).unwrap(), 3);
        if !s2.think_guard_active() { break; }
    }
    s2.set_think_guard(vec![3], vec![1, 2]);
    assert!(s2.accept(&l, 3).unwrap().is_some(), "speculative accept must reject masked eos");

    // Verify ThinkGuard greedy prefix logic across accepted tokens and exits.
    let g = ThinkGuard::new(vec![3], vec![1, 2]).unwrap();
    // draft=[0, 1(</think>), 3(eos)], am=[0, 1, 3, 0] -> exits at pos 1, so eos at pos 2 is accepted!
    assert_eq!(g.count_greedy_prefix(&[0, 1, 3], &[0, 1, 3, 0]), (3, false));
    // draft=[0, 3(eos)], am=[0, 3, 0] -> eos while active is stopped BEFORE pos 1!
    assert_eq!(g.count_greedy_prefix(&[0, 3], &[0, 3, 0]), (1, true));

    // Multi-token exit markers: a tokenizer may split "</think>" into [7, 8]. The guard must stay armed after a
    // partial match (7), disarm only after 8, and block eos in between.
    let mut s3 = Sampler::greedy();
    s3.set_think_guard_seqs(vec![3], vec![vec![7, 8], vec![2]]);
    let l7 = [1.0f32, 0.5, 0.5, 10.0, 0.5, 0.5, 0.5, 9.0, 8.0];
    let l8 = [1.0f32, 0.5, 0.5, 10.0, 0.5, 0.5, 0.5, 8.0, 9.0];
    assert_eq!(s3.pick(&l7).unwrap(), 7, "partial exit token chosen, guard stays active");
    assert!(s3.think_guard_active());
    assert_eq!(s3.pick(&l8).unwrap(), 8, "second exit token completes the sequence");
    assert!(!s3.think_guard_active());
    assert_eq!(s3.pick(&l8).unwrap(), 3, "eos allowed after the multi-token exit");

    let g2 = ThinkGuard::new_seqs(vec![3], vec![vec![7, 8]]).unwrap();
    assert_eq!(g2.count_greedy_prefix(&[7, 8, 3], &[7, 8, 3]), (3, false));
    assert_eq!(g2.count_greedy_prefix(&[7, 3], &[7, 3]), (1, true));
}
