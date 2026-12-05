//! Sampling, on the CPU over the best candidates of the GPU's logits: temperature, top-k, top-p, seed.
const std = @import("std");
const Cand = @import("model.zig").Cand;

/// Candidates read back per token: the widest top-k there is.
pub const max_cands = 64;

pub const Sampler = struct {
    temperature: f32,
    /// 0: every candidate.
    top_k: usize,
    top_p: f32,
    rng: std.Random.DefaultPrng,

    /// Which of `cands` (best first) to emit.
    pub fn pick(self: *Sampler, cands: []const Cand) usize {
        if (self.temperature <= 0) return 0;
        const n = if (self.top_k == 0) cands.len else @min(cands.len, self.top_k);
        var weight: [max_cands]f32 = undefined;
        var total: f32 = 0;
        for (cands[0..n], weight[0..n]) |c, *w| {
            w.* = @exp((c.logit - cands[0].logit) / self.temperature);
            total += w.*;
        }
        // top-p: the fewest candidates holding that share of the mass.
        var keep: usize = 0;
        var mass: f32 = 0;
        while (keep < n and mass < self.top_p * total) : (keep += 1) mass += weight[keep];
        var left = self.rng.random().float(f32) * mass;
        for (weight[0..keep], 0..) |w, i| {
            left -= w;
            if (left < 0) return i;
        }
        return keep -| 1;
    }
};
