//! Pure-Rust IVF-Flat approximate nearest-neighbor index.
//!
//! No external dependencies by default (deterministic k-means over a SplitMix64
//! PRNG), so the extension builds fully offline. This is the self-contained
//! core; the quack-rs binding layer (`lib.rs`) moves data in and out via the
//! C-API and keeps built indexes in a process-global registry keyed by name.
//!
//! Opt-in `rayon` feature: a bit-exact data-parallel twin of the k-means
//! assignment phase (see [`Ivf::train_par`]). Default builds stay serial and
//! dependency-free.
//!
//! IVF-Flat ("inverted file, flat vectors"):
//!   * train: k-means places `nlist` centroids in the vector space; every stored
//!     vector is assigned to its nearest centroid and appended to that list.
//!   * search: the query is matched against all centroids; the `nprobe` nearest
//!     centroids' lists are scanned exactly, and the top-k are returned.
//!
//! With `nprobe == nlist` the search is exhaustive (recall 1.0); smaller `nprobe`
//! trades recall for speed. Distances are inner product over (optionally
//! L2-normalized) vectors, i.e. cosine similarity — the same convention the
//! evaluation harness (bge-m3, L2-normalized) uses.

// ─────────────────────────────────────────────────────────────────────────────
// Deterministic RNG (SplitMix64) — no `rand` dependency, offline-buildable.
// ─────────────────────────────────────────────────────────────────────────────

struct SplitMix64(u64);
impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform float in [0, 1).
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0f32 / 16_777_216.0)
    }
    /// Uniform integer in [0, n).
    fn next_u32_range(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// IVF index
// ─────────────────────────────────────────────────────────────────────────────

/// A trained IVF-Flat index.
pub struct Ivf {
    pub dim: usize,
    pub n: usize,
    pub nlist: usize,
    /// Centroids, row-major `[nlist * dim]`.
    pub centroids: Vec<f32>,
    /// For each vector, the centroid (list) it was assigned to.
    pub list_of: Vec<usize>,
    /// Per-list vector ids (row-major order preserved within a list).
    pub lists: Vec<Vec<usize>>,
    /// All stored vectors, row-major `[n * dim]`, addressed by dense index.
    pub data: Vec<f32>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Nearest centroid for one vector: returns `(best, best_score)`.
/// Pure read-only computation — identical result regardless of which thread
/// runs it (same operand order inside `dot()`, deterministic `>` chain).
#[inline]
fn nearest_centroid(row: &[f32], centroids: &[f32], nlist: usize, dim: usize) -> (usize, f32) {
    let mut best = 0usize;
    let mut best_s = f32::NEG_INFINITY;
    for c in 0..nlist {
        let s = dot(row, &centroids[c * dim..(c + 1) * dim]);
        if s > best_s {
            best_s = s;
            best = c;
        }
    }
    (best, best_s)
}

fn serial_assign(data: &[f32], centroids: &[f32], nlist: usize, dim: usize, out: &mut [usize]) {
    for (i, slot) in out.iter_mut().enumerate() {
        let row = &data[i * dim..(i + 1) * dim];
        let (best, _) = nearest_centroid(row, centroids, nlist, dim);
        *slot = best;
    }
}

/// One k-means assignment+update iteration.
///
/// Bit-exact contract: `assign` fills `assignment`; the centroid sums then
/// accumulate in ascending vector order exactly like the original serial loop,
/// so both modes produce identical centroids bit-for-bit.
fn kmeans_iter(
    data: &[f32],
    dim: usize,
    nlist: usize,
    centroids: &mut [f32],
    assignment: &mut [usize],
    normalize: bool,
    rng: &mut SplitMix64,
    assign: impl Fn(&[f32], &[f32], usize, usize, &mut [usize]),
) {
    let n = assignment.len();
    let mut counts = vec![0usize; nlist];
    let mut sums: Vec<f32> = vec![0.0; nlist * dim];
    assign(data, centroids, nlist, dim, assignment);
    for i in 0..n {
        let row = &data[i * dim..(i + 1) * dim];
        counts[assignment[i]] += 1;
        let dst = &mut sums[assignment[i] * dim..(assignment[i] + 1) * dim];
        for (d, x) in dst.iter_mut().zip(row.iter()) {
            *d += x;
        }
    }
    // Update non-empty centroids; re-seed empty ones (deterministic pick).
    for c in 0..nlist {
        if counts[c] > 0 {
            for (d, x) in centroids[c * dim..(c + 1) * dim].iter_mut().enumerate() {
                *x = sums[c * dim + d] / counts[c] as f32;
            }
            if normalize {
                l2_normalize(&mut centroids[c * dim..(c + 1) * dim]);
            }
        } else {
            let pick = rng.next_u32_range(n);
            centroids[c * dim..(c + 1) * dim].copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
        }
    }
}

/// The full k-means loop. Returns `(assignment, final_centroids)`.
fn kmeans_run(
    data: &[f32],
    dim: usize,
    n: usize,
    nlist: usize,
    niter: usize,
    normalize: bool,
    rng: &mut SplitMix64,
    parallel: bool,
) -> (Vec<usize>, Vec<f32>) {
    let mut centroids = vec![0.0f32; nlist * dim];
    for c in 0..nlist {
        let pick = (c as f64 * n as f64 / nlist as f64) as usize;
        let pick = pick % n;
        centroids[c * dim..(c + 1) * dim].copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
    }
    let mut assignment = vec![0usize; n];
    for _it in 0..niter.max(1) {
        #[cfg(feature = "rayon")]
        {
            if parallel {
                // Assignment is read-only per vector → embarrassingly parallel
                // and bit-exact: each dot() uses the same operand order no
                // matter which thread runs it; `>` selection is deterministic.
                // Centroid sums below still accumulate in serial i-order.
                use rayon::prelude::*;
                let centroids_shared = &centroids;
                assignment.par_iter_mut().enumerate().for_each(|(i, slot)| {
                    let row = &data[i * dim..(i + 1) * dim];
                    let (best, _) = nearest_centroid(row, centroids_shared, nlist, dim);
                    *slot = best;
                });
                // Accumulate in serial i-order (bit-exact contract) — O(n·dim)
                // adds vs O(n·nlist·dim) mults for assignment, the minor term.
                kmeans_iter(
                    data,
                    dim,
                    nlist,
                    &mut centroids,
                    &mut assignment,
                    normalize,
                    rng,
                    |_, _, _, _, _| {},
                );
            } else {
                kmeans_iter(
                    data,
                    dim,
                    nlist,
                    &mut centroids,
                    &mut assignment,
                    normalize,
                    rng,
                    serial_assign,
                );
            }
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = parallel; // no-rayon build: always serial
            kmeans_iter(
                data,
                dim,
                nlist,
                &mut centroids,
                &mut assignment,
                normalize,
                rng,
                serial_assign,
            );
        }
    }
    (assignment, centroids)
}

impl Ivf {
    /// Train an IVF index from `n` row-major vectors of dimension `dim`.
    ///
    /// * `nlist` is clamped to `[1, n]`; `niter` is the k-means iteration cap.
    /// * `normalize=true` L2-normalizes every vector (cosine/inner-product search);
    ///   when false, vectors are used as-is (plain inner product).
    pub fn train(
        data: &[f32],
        dim: usize,
        nlist: usize,
        niter: usize,
        normalize: bool,
        seed: u64,
    ) -> Result<Self, String> {
        Self::train_impl(data, dim, nlist, niter, normalize, seed, false)
    }

    /// Bit-exact data-parallel twin of [`Ivf::train`] (opt-in `rayon` feature).
    ///
    /// Only the per-vector nearest-centroid search runs in parallel — it is
    /// read-only, so every `dot()` keeps its operand order and the `>` selection
    /// stays deterministic. Centroid sums still accumulate in ascending vector
    /// order, so centroids/assignments/lists are bit-identical to `train`.
    /// (Intentionally NOT rayon-parallelizing the sums accumulation: chunk-local
    /// float sums merged out of order would change bits, and this repo's contract
    /// is deterministic, reproducible indexes.)
    #[cfg(feature = "rayon")]
    pub fn train_par(
        data: &[f32],
        dim: usize,
        nlist: usize,
        niter: usize,
        normalize: bool,
        seed: u64,
    ) -> Result<Self, String> {
        Self::train_impl(data, dim, nlist, niter, normalize, seed, true)
    }

    fn train_impl(
        data: &[f32],
        dim: usize,
        nlist: usize,
        niter: usize,
        normalize: bool,
        seed: u64,
        parallel: bool,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("ivf: dim must be > 0".into());
        }
        let n = data.len() / dim;
        if data.len() != n * dim {
            return Err(format!(
                "ivf: data len {} is not a multiple of dim {}",
                data.len(),
                dim
            ));
        }
        if n == 0 {
            return Err("ivf: no vectors to index".into());
        }
        let nlist = nlist.clamp(1, n);

        let mut data = data.to_vec();
        if normalize {
            #[cfg(feature = "rayon")]
            {
                if parallel {
                    use rayon::prelude::*;
                    // Per-row independent math → bit-exact under parallelism.
                    data.par_chunks_exact_mut(dim).for_each(l2_normalize);
                } else {
                    for row in data.chunks_exact_mut(dim) {
                        l2_normalize(row);
                    }
                }
            }
            #[cfg(not(feature = "rayon"))]
            for row in data.chunks_exact_mut(dim) {
                l2_normalize(row);
            }
        }

        // k-means: init centroids by spread sampling, then iterate.
        let mut rng = SplitMix64::new(seed);
        let (assignment, centroids) =
            kmeans_run(&data, dim, n, nlist, niter, normalize, &mut rng, parallel);

        // Build inverted lists from the final assignment.
        let mut lists: Vec<Vec<usize>> = vec![Vec::new(); nlist];
        for i in 0..n {
            lists[assignment[i]].push(i);
        }

        Ok(Ivf {
            dim,
            n,
            nlist,
            centroids,
            list_of: assignment,
            lists,
            data,
        })
    }

    /// Reconstruct an index from a previously `save`d state — NO retraining.
    /// `lists` is rebuilt deterministically from `list_of`, so the search results
    /// are bit-identical to the trained index.
    pub fn load_from(
        dim: usize,
        n: usize,
        nlist: usize,
        centroids: Vec<f32>,
        list_of: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<Self, String> {
        if dim == 0 || n == 0 || nlist == 0 {
            return Err("ivf: dim/n/nlist must be > 0".into());
        }
        if data.len() != n * dim {
            return Err(format!("ivf: data len {} != n*dim {}", data.len(), n * dim));
        }
        if centroids.len() != nlist * dim {
            return Err(format!(
                "ivf: centroids len {} != nlist*dim {}",
                centroids.len(),
                nlist * dim
            ));
        }
        if list_of.len() != n {
            return Err(format!("ivf: list_of len {} != n {}", list_of.len(), n));
        }
        let mut lists: Vec<Vec<usize>> = vec![Vec::new(); nlist];
        for (i, &c) in list_of.iter().enumerate() {
            if c >= nlist {
                return Err(format!(
                    "ivf: list_of[{i}]={c} out of range (nlist={nlist})"
                ));
            }
            lists[c].push(i);
        }
        Ok(Ivf {
            dim,
            n,
            nlist,
            centroids,
            list_of,
            lists,
            data,
        })
    }

    /// Exact inner-product search over all stored vectors (recall reference /
    /// also usable as the brute force when nlist is 1).
    pub fn search_exact(&self, query: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut scored: Vec<(usize, f32)> = (0..self.n)
            .map(|i| (i, dot(query, &self.data[i * self.dim..(i + 1) * self.dim])))
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }

    /// Approximate search: probe the `nprobe` nearest centroids.
    pub fn search(&self, query: &[f32], k: usize, nprobe: usize) -> Vec<(usize, f32)> {
        let nprobe = nprobe.clamp(1, self.nlist);
        // Nearest centroids by inner product.
        let mut cents: Vec<(usize, f32)> = (0..self.nlist)
            .map(|c| {
                (
                    c,
                    dot(query, &self.centroids[c * self.dim..(c + 1) * self.dim]),
                )
            })
            .collect();
        cents.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        cents.truncate(nprobe);

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(k);
        for (c, _) in cents {
            for &i in self.lists[c].iter() {
                scored.push((i, dot(query, &self.data[i * self.dim..(i + 1) * self.dim])));
            }
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-data: values in a fixed pattern (no rand dep).
    fn synth(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        (0..n * dim)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) as f32)
            .collect()
    }

    fn assert_bit_exact(a: &Ivf, b: &Ivf, ctx: &str) {
        assert_eq!(a.dim, b.dim, "{ctx}: dim");
        assert_eq!(a.nlist, b.nlist, "{ctx}: nlist");
        // Bit-exact centroids: every f32 must match exactly (no epsilon).
        assert_eq!(a.centroids.len(), b.centroids.len(), "{ctx}: centroids len");
        for (i, (x, y)) in a.centroids.iter().zip(b.centroids.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{ctx}: centroids[{i}] differs bit-wise"
            );
        }
        assert_eq!(a.list_of, b.list_of, "{ctx}: list_of");
        assert_eq!(a.lists, b.lists, "{ctx}: lists");
        // Search results bit-identical too.
        let query = synth(1, a.dim, 999);
        let qa = a.search(&query, 10, 8);
        let qb = b.search(&query, 10, 8);
        assert_eq!(qa.len(), qb.len(), "{ctx}: search len");
        for ((ia, sa), (ib, sb)) in qa.iter().zip(qb.iter()) {
            assert_eq!(ia, ib, "{ctx}: search id");
            assert_eq!(sa.to_bits(), sb.to_bits(), "{ctx}: search score bits");
        }
    }

    fn roundtrip_case(
        n: usize,
        dim: usize,
        nlist: usize,
        niter: usize,
        normalize: bool,
        seed: u64,
    ) {
        let data = synth(n, dim, seed);
        let serial = Ivf::train(&data, dim, nlist, niter, normalize, seed).unwrap();
        #[cfg(feature = "rayon")]
        {
            let par = Ivf::train_par(&data, dim, nlist, niter, normalize, seed).unwrap();
            assert_bit_exact(
                &serial,
                &par,
                &format!(
                    "n={n} dim={dim} nlist={nlist} niter={niter} normalize={normalize} seed={seed}"
                ),
            );
        }
        #[cfg(not(feature = "rayon"))]
        {
            let _ = (&serial, n, dim, nlist, niter, normalize, seed); // regression-only build
        }
    }

    /// The ORIGINAL serial k-means, kept verbatim as an oracle: proves the
    /// refactor (kmeans_iter/kmeans_run extraction) did not change default-
    /// build behavior by one bit.
    fn reference_train(
        data: &[f32],
        dim: usize,
        nlist: usize,
        niter: usize,
        normalize: bool,
        seed: u64,
    ) -> (Vec<f32>, Vec<usize>) {
        let n = data.len() / dim;
        let nlist = nlist.clamp(1, n);
        let mut data = data.to_vec();
        if normalize {
            for row in data.chunks_exact_mut(dim) {
                l2_normalize(row);
            }
        }
        let mut rng = SplitMix64::new(seed);
        let mut centroids = vec![0.0f32; nlist * dim];
        for c in 0..nlist {
            let pick = (c as f64 * n as f64 / nlist as f64) as usize;
            let pick = pick % n;
            centroids[c * dim..(c + 1) * dim].copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
        }
        let mut assignment = vec![0usize; n];
        for _it in 0..niter.max(1) {
            let mut counts = vec![0usize; nlist];
            let mut sums: Vec<f32> = vec![0.0; nlist * dim];
            for i in 0..n {
                let row = &data[i * dim..(i + 1) * dim];
                let mut best = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for c in 0..nlist {
                    let s = dot(row, &centroids[c * dim..(c + 1) * dim]);
                    if s > best_s {
                        best_s = s;
                        best = c;
                    }
                }
                assignment[i] = best;
                counts[best] += 1;
                let dst = &mut sums[best * dim..(best + 1) * dim];
                for (d, x) in dst.iter_mut().zip(row.iter()) {
                    *d += x;
                }
            }
            for c in 0..nlist {
                if counts[c] > 0 {
                    for (d, x) in centroids[c * dim..(c + 1) * dim].iter_mut().enumerate() {
                        *x = sums[c * dim + d] / counts[c] as f32;
                    }
                    if normalize {
                        l2_normalize(&mut centroids[c * dim..(c + 1) * dim]);
                    }
                } else {
                    let pick = rng.next_u32_range(n);
                    centroids[c * dim..(c + 1) * dim]
                        .copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
                }
            }
        }
        (centroids, assignment)
    }

    fn assert_matches_reference(
        n: usize,
        dim: usize,
        nlist: usize,
        niter: usize,
        normalize: bool,
        seed: u64,
    ) {
        let data = synth(n, dim, seed);
        let ivf = Ivf::train(&data, dim, nlist, niter, normalize, seed).unwrap();
        let (ref_centroids, ref_assignment) =
            reference_train(&data, dim, nlist, niter, normalize, seed);
        assert_eq!(ivf.centroids.len(), ref_centroids.len());
        for (i, (a, b)) in ivf.centroids.iter().zip(ref_centroids.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "centroids[{i}] drifted from the original serial loop"
            );
        }
        assert_eq!(
            ivf.list_of, ref_assignment,
            "assignment drifted from the original serial loop"
        );
        // Inverted lists must partition 0..n exactly.
        let mut seen = vec![false; ivf.n];
        for list in &ivf.lists {
            for &i in list {
                assert!(!seen[i], "vector {i} appears in two lists");
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "some vectors are in no list");
    }

    #[test]
    fn train_smoke() {
        // Default-build regression: refactor must be bit-identical to the
        // original serial k-means on every shape.
        assert_matches_reference(64, 8, 8, 4, true, 1);
        assert_matches_reference(64, 8, 8, 4, false, 1);
        assert_matches_reference(500, 32, 22, 12, true, 7);
        assert_matches_reference(300, 64, 200, 6, true, 3); // empty clusters
        assert_matches_reference(1, 4, 1, 3, true, 9); // n=1
        assert_matches_reference(17, 4, 3, 0, false, 11); // niter=0 → 1 iteration
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn par_bit_exact_shapes() {
        // Small/deterministic shapes incl. empty-cluster territory (nlist close
        // to n) and multi-iteration re-seeding paths.
        roundtrip_case(100, 16, 10, 8, true, 42);
        roundtrip_case(100, 16, 10, 8, false, 42);
        roundtrip_case(500, 32, 22, 12, true, 7);
        roundtrip_case(300, 64, 200, 6, true, 3); // nlist>n/2 → empty clusters
        roundtrip_case(1000, 128, 31, 16, true, 123456789);
        roundtrip_case(1000, 128, 31, 1, true, 5); // single iteration
        roundtrip_case(17, 4, 3, 5, false, 11); // tiny, ragged division
    }

    /// A/B timing: `cargo test --lib --release --features rayon -- --ignored --nocapture`
    /// BGE-M3 embedding width (dim=1024), nlist≈√n; medium-sized local A/B.
    #[cfg(feature = "rayon")]
    #[test]
    #[ignore = "A/B timing bench — run explicitly"]
    fn ab_timing_bge_m3_shape() {
        let env_usize = |k: &str, d: usize| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(d)
        };
        let n = env_usize("IVF_BENCH_N", 4_096);
        let dim = env_usize("IVF_BENCH_DIM", 1024);
        let niter = env_usize("IVF_BENCH_ITER", 8);
        let nlist = (n as f64).sqrt() as usize; // 181, the lib.rs default
        let data = synth(n, dim, 2026);

        let mut t_ser = Vec::new();
        let mut t_par = Vec::new();
        for rep in 0..5 {
            let t = std::time::Instant::now();
            let a = Ivf::train(&data, dim, nlist, niter, true, 42).unwrap();
            if rep >= 2 {
                t_ser.push(t.elapsed());
            }
            let t = std::time::Instant::now();
            let b = Ivf::train_par(&data, dim, nlist, niter, true, 42).unwrap();
            if rep >= 2 {
                t_par.push(t.elapsed());
            }
            // Every rep must be bit-exact, not just the first.
            assert_eq!(a.centroids.len(), b.centroids.len());
            for (x, y) in a.centroids.iter().zip(b.centroids.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            assert_eq!(a.list_of, b.list_of);
        }
        let med = |v: &Vec<std::time::Duration>| {
            let mut v = v.clone();
            v.sort();
            v[v.len() / 2]
        };
        let (s, p) = (med(&t_ser), med(&t_par));
        println!("\n=== IVF k-means A/B (n={n} dim={dim} nlist={nlist} niter={niter}) ===");
        println!("serial   median: {:>10.1?}  (reps: {:?})", s, t_ser);
        println!("parallel median: {:>10.1?}  (reps: {:?})", p, t_par);
        println!(
            "speedup: {:.2}x  (rayon threads: {})",
            s.as_secs_f64() / p.as_secs_f64(),
            rayon::current_num_threads()
        );
    }
}
