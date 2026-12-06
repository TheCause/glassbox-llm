use std::fmt::Write as _;

use crate::runtime::{max_abs_diff, Buffer};
use crate::schedule::ScheduledLabReport;
use crate::shape::Shape;
use crate::tensor::{Builder, Tensor};

/// Contexte de couche passé aux points de greffe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerCtx {
    pub layer_idx: usize,
    pub is_full: bool,
}

/// Tenseurs auxiliaires injectés par une brique (ex. matrice de Hadamard pour TurboQuant,
/// ou masque de fenêtre glissante). Équivalent d'un store de fixtures auxiliaires.
#[derive(Debug, Clone, Default)]
pub struct BrickAux {
    pub tensors: Vec<Tensor>,
}

/// Contrat d'une brique greffable sur le moteur invariant (transposition Rust de `comptime Brick`).
/// Chaque point de greffe a une implémentation identité par défaut (YAGNI strict).
pub trait Brick {
    fn name(&self) -> String;

    /// Déclare les paramètres auxiliaires (constantes/matrices/masques) requis par la brique.
    /// Par défaut : aucun paramètre ajouté (garantit Gate E1 byte-identique).
    fn prepare_aux(
        &self,
        _b: &Builder,
        _q_shape: &Shape,
        _kv_shape: &Shape,
    ) -> (BrickAux, Vec<Buffer>) {
        (BrickAux::default(), Vec::new())
    }

    /// Point de greffe après normalisation de V (point E1/E2).
    fn post_v_norm(&self, _b: &Builder, v: Tensor, _aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        v
    }

    /// Point de greffe après RoPE sur K.
    fn post_k_rope(&self, _b: &Builder, k: Tensor, _aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        k
    }

    /// Point de greffe sur les scores d'attention avant softmax.
    fn post_scores(&self, _b: &Builder, scores: Tensor, _aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        scores
    }

    /// Empreinte théorique moyenne du cache KV en octets par élément scalaire (K + V).
    /// Par défaut : FP32 = 4.0 octets/élément.
    fn kv_bytes_per_elem(&self) -> f32 {
        4.0
    }
}

/// Brique vide = identité pure.
/// Sert d'oracle de non-régression gratuit (Gate E1 : graphe UOp + code C byte-identiques).
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityBrick;

impl Brick for IdentityBrick {
    fn name(&self) -> String {
        "IdentityBrick (FP32 baseline)".to_string()
    }
}

/// Quantification symétrique par vecteur le long de `axis` (`round(x / scale) * scale`).
pub fn symmetric_quant_along(b: &Builder, x: &Tensor, axis: &str, bits: u32) -> Tensor {
    let qmax = ((1u32 << (bits - 1)) - 1) as f32;
    let eps = b.scalar(1e-6);
    let max_abs = x.abs().max_reduce(axis).add(&eps);
    let scale = max_abs.div(&b.scalar(qmax));
    x.div(&scale).round().clamp(-qmax, qmax).mul(&scale)
}

/// Brique 1 : quantification symétrique par vecteur (`axis="dim"`) sur V uniquement.
#[derive(Debug, Clone, Copy)]
pub struct QuantVBrick {
    pub bits: u32,
}

impl QuantVBrick {
    pub fn new(bits: u32) -> Self {
        assert!((2..=8).contains(&bits), "bits doit être dans [2, 8]");
        Self { bits }
    }
}

impl Brick for QuantVBrick {
    fn name(&self) -> String {
        format!("QuantVBrick (V symétrique {} bits)", self.bits)
    }

    fn post_v_norm(&self, b: &Builder, v: Tensor, _aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        symmetric_quant_along(b, &v, "dim", self.bits)
    }

    fn kv_bytes_per_elem(&self) -> f32 {
        (4.0 + (self.bits as f32) / 8.0) / 2.0
    }
}

/// Brique 2 : quantification symétrique sur K et V (`k_bits` et `v_bits` indépendants).
#[derive(Debug, Clone, Copy)]
pub struct QuantKVBrick {
    pub k_bits: u32,
    pub v_bits: u32,
}

impl QuantKVBrick {
    pub fn new(k_bits: u32, v_bits: u32) -> Self {
        assert!((2..=8).contains(&k_bits), "k_bits doit être dans [2, 8]");
        assert!((2..=8).contains(&v_bits), "v_bits doit être dans [2, 8]");
        Self { k_bits, v_bits }
    }
}

impl Brick for QuantKVBrick {
    fn name(&self) -> String {
        format!(
            "QuantKVBrick (K {}b + V {}b symétrique)",
            self.k_bits, self.v_bits
        )
    }

    fn post_k_rope(&self, b: &Builder, k: Tensor, _aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        symmetric_quant_along(b, &k, "dim", self.k_bits)
    }

    fn post_v_norm(&self, b: &Builder, v: Tensor, _aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        symmetric_quant_along(b, &v, "dim", self.v_bits)
    }

    fn kv_bytes_per_elem(&self) -> f32 {
        ((self.k_bits as f32) / 8.0 + (self.v_bits as f32) / 8.0) / 2.0
    }
}

/// Génère une matrice de Hadamard orthogonale normalisée `H_n` (`H * H^T = I`)
/// pour `n` puissance de 2 (construction récursive de Sylvester).
pub fn hadamard_matrix(n: usize) -> Vec<f32> {
    assert!(
        n > 0 && n.is_power_of_two(),
        "Hadamard exige une dimension puissance de 2 (reçu {n})"
    );
    let mut h = vec![1.0f32];
    let mut size = 1usize;
    while size < n {
        let next = size * 2;
        let mut h2 = vec![0.0f32; next * next];
        for r in 0..size {
            for c in 0..size {
                let v = h[r * size + c];
                h2[r * next + c] = v;
                h2[r * next + (c + size)] = v;
                h2[(r + size) * next + c] = v;
                h2[(r + size) * next + (c + size)] = -v;
            }
        }
        h = h2;
        size = next;
    }
    let norm = 1.0 / (n as f32).sqrt();
    for x in &mut h {
        *x *= norm;
    }
    h
}

/// Brique 3 : prototype **TurboQuant** sur V — rotation orthogonale de Hadamard (`H * V`)
/// pour disperser les outliers entre canaux, quantification scalaire symétrique dans l'espace
/// tourné (`axis="rot"`), puis rotation inverse (`H^T * V_q`).
#[derive(Debug, Clone, Copy)]
pub struct TurboQuantVBrick {
    pub bits: u32,
}

impl TurboQuantVBrick {
    pub fn new(bits: u32) -> Self {
        assert!((2..=8).contains(&bits), "bits doit être dans [2, 8]");
        Self { bits }
    }
}

impl Brick for TurboQuantVBrick {
    fn name(&self) -> String {
        format!("TurboQuantVBrick (Hadamard + {} bits sur V)", self.bits)
    }

    fn prepare_aux(
        &self,
        b: &Builder,
        _q_shape: &Shape,
        kv_shape: &Shape,
    ) -> (BrickAux, Vec<Buffer>) {
        let dim = kv_shape
            .axis_size("dim")
            .expect("kv_shape doit contenir 'dim'");
        let h_data = hadamard_matrix(dim);

        let h_fwd_shape = Shape::new([("dim", dim), ("rot", dim)]);
        let h_inv_shape = Shape::new([("rot", dim), ("dim", dim)]);

        let h_fwd = b.param("h_fwd", h_fwd_shape.clone());
        let h_inv = b.param("h_inv", h_inv_shape.clone());

        (
            BrickAux {
                tensors: vec![h_fwd, h_inv],
            },
            vec![
                Buffer::new(h_fwd_shape, h_data.clone()),
                Buffer::new(h_inv_shape, h_data),
            ],
        )
    }

    fn post_v_norm(&self, b: &Builder, v: Tensor, aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        let h_fwd = &aux.tensors[0];
        let h_inv = &aux.tensors[1];
        // 1. Rotation orthogonale : [batch, k_pos, head, dim] @ [dim, rot] -> [batch, k_pos, head, rot]
        let v_rot = v.dot(h_fwd, "dim");
        // 2. Quantification symétrique dans l'espace tourné (outliers étalés uniformément)
        let v_rot_q = symmetric_quant_along(b, &v_rot, "rot", self.bits);
        // 3. Rotation inverse : [batch, k_pos, head, rot] @ [rot, dim] -> [batch, k_pos, head, dim]
        v_rot_q.dot(h_inv, "rot")
    }

    fn kv_bytes_per_elem(&self) -> f32 {
        (4.0 + (self.bits as f32) / 8.0) / 2.0
    }
}

/// Brique 4 : masque de fenêtre glissante sur les scores d'attention (`post_scores`).
/// Garde uniquement les `window` dernières positions de `k_pos` visibles pour chaque `q_pos`.
#[derive(Debug, Clone, Copy)]
pub struct SlidingWindowBrick {
    pub window: usize,
}

impl SlidingWindowBrick {
    pub fn new(window: usize) -> Self {
        assert!(window > 0, "window doit être > 0");
        Self { window }
    }
}

impl Brick for SlidingWindowBrick {
    fn name(&self) -> String {
        format!("SlidingWindowBrick (fenêtre k_pos = {})", self.window)
    }

    fn prepare_aux(
        &self,
        b: &Builder,
        q_shape: &Shape,
        kv_shape: &Shape,
    ) -> (BrickAux, Vec<Buffer>) {
        let q_pos = q_shape.axis_size("q_pos").expect("q_pos requis");
        let k_pos = kv_shape.axis_size("k_pos").expect("k_pos requis");
        let mask_shape = Shape::new([("q_pos", q_pos), ("k_pos", k_pos)]);

        // Garde les `window` dernières positions de k_pos (simule un cache borné).
        let cutoff = k_pos.saturating_sub(self.window);
        let mut data = Vec::with_capacity(q_pos * k_pos);
        for _ in 0..q_pos {
            for k in 0..k_pos {
                if k < cutoff {
                    data.push(-1e4f32);
                } else {
                    data.push(0.0f32);
                }
            }
        }
        let mask_t = b.param("sw_mask", mask_shape.clone());
        (
            BrickAux {
                tensors: vec![mask_t],
            },
            vec![Buffer::new(mask_shape, data)],
        )
    }

    fn post_scores(&self, _b: &Builder, scores: Tensor, aux: &BrickAux, _ctx: LayerCtx) -> Tensor {
        scores.add(&aux.tensors[0])
    }

    fn kv_bytes_per_elem(&self) -> f32 {
        // FP32 sur fenêtre bornée (indication informative).
        4.0
    }
}

/// Bloc d'attention invariant paramétré par une `Brick` (façon `EngineModel(comptime Brick)`).
pub struct AttentionBlock<B: Brick> {
    pub brick: B,
    pub ctx: LayerCtx,
}

impl<B: Brick> AttentionBlock<B> {
    pub fn new(brick: B, ctx: LayerCtx) -> Self {
        Self { brick, ctx }
    }

    /// Forward symbolique sur tenseurs à axes nommés :
    /// - `q` : `[batch, q_pos, head, dim]`
    /// - `k` : `[batch, k_pos, head, dim]`
    /// - `v` : `[batch, k_pos, head, dim]`
    /// Sortie : `[batch, q_pos, head, dim]`
    pub fn forward(
        &self,
        b: &Builder,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        aux: &BrickAux,
    ) -> Tensor {
        let dim = q
            .shape()
            .axis_size("dim")
            .expect("q doit posséder l'axe nommé 'dim'");
        let scale = 1.0 / (dim as f32).sqrt();

        let k_hooked = self.brick.post_k_rope(b, k.clone(), aux, self.ctx);
        let v_hooked = self.brick.post_v_norm(b, v.clone(), aux, self.ctx);

        let raw_scores = q.dot(&k_hooked, "dim").mul(&b.scalar(scale));
        let scores = self.brick.post_scores(b, raw_scores, aux, self.ctx);
        let probs = scores.softmax("k_pos");
        probs.dot(&v_hooked, "k_pos")
    }
}

/// Comparaison A/B entre `IdentityBrick` (baseline) et une brique candidate sur le même `AttentionBlock`.
pub struct CompareReport {
    pub baseline: ScheduledLabReport,
    pub candidate: ScheduledLabReport,
    pub baseline_name: String,
    pub candidate_name: String,
    pub max_abs_diff: f32,
    pub mean_abs_diff: f32,
    pub cosine_similarity: f32,
    pub baseline_kv_bytes_per_elem: f32,
    pub candidate_kv_bytes_per_elem: f32,
}

impl CompareReport {
    pub fn run_attention<B: Brick>(
        candidate_brick: B,
        ctx: LayerCtx,
        q_buf: &Buffer,
        k_buf: &Buffer,
        v_buf: &Buffer,
    ) -> Result<Self, String> {
        let baseline = run_attention_with_brick(IdentityBrick, ctx, q_buf, k_buf, v_buf)?;
        let candidate_name = candidate_brick.name();
        let candidate_kv_bytes = candidate_brick.kv_bytes_per_elem();
        let candidate = run_attention_with_brick(candidate_brick, ctx, q_buf, k_buf, v_buf)?;

        let max_diff = max_abs_diff(&baseline.output, &candidate.output);
        let mean_diff = mean_abs_diff(&baseline.output, &candidate.output);
        let cos = cosine_similarity(&baseline.output, &candidate.output);

        Ok(Self {
            baseline,
            candidate,
            baseline_name: IdentityBrick.name(),
            candidate_name,
            max_abs_diff: max_diff,
            mean_abs_diff: mean_diff,
            cosine_similarity: cos,
            baseline_kv_bytes_per_elem: IdentityBrick.kv_bytes_per_elem(),
            candidate_kv_bytes_per_elem: candidate_kv_bytes,
        })
    }

    pub fn render_comparison(&self) -> String {
        let mut s = String::new();
        let bar = "========================================================================";
        writeln!(s, "{bar}").unwrap();
        writeln!(s, "COMPARATEUR A/B — AttentionBlock<Brick>").unwrap();
        writeln!(s, "{bar}").unwrap();
        writeln!(s, "  A (baseline)  : {}", self.baseline_name).unwrap();
        writeln!(s, "  B (candidate) : {}", self.candidate_name).unwrap();
        writeln!(s).unwrap();
        writeln!(
            s,
            "  {:<28} | {:>16} | {:>16}",
            "Métrique", "A (baseline)", "B (candidate)"
        )
        .unwrap();
        writeln!(s, "  {:-<28}-+-{:-<16}-+-{:-<16}", "", "", "").unwrap();
        writeln!(
            s,
            "  {:<28} | {:>16} | {:>16}",
            "Nœuds IR UOp brut",
            self.baseline
                .raw_graph
                .toposort(self.baseline.raw_root)
                .len(),
            self.candidate
                .raw_graph
                .toposort(self.candidate.raw_root)
                .len()
        )
        .unwrap();
        writeln!(
            s,
            "  {:<28} | {:>16} | {:>16}",
            "Noyaux générés",
            self.baseline.schedule.kernels.len(),
            self.candidate.schedule.kernels.len()
        )
        .unwrap();
        writeln!(
            s,
            "  {:<28} | {:>14} o | {:>14} o",
            "Buffers intermédiaires",
            self.baseline.schedule.intermediate_bytes(),
            self.candidate.schedule.intermediate_bytes()
        )
        .unwrap();
        writeln!(
            s,
            "  {:<28} | {:>12.2} o/é | {:>12.2} o/é",
            "KV théorique (hors échelle)",
            self.baseline_kv_bytes_per_elem,
            self.candidate_kv_bytes_per_elem
        )
        .unwrap();
        writeln!(
            s,
            "  {:<28} | {:>16.2?} | {:>16.2?}",
            "Exec CPU", self.baseline.exec_time, self.candidate.exec_time
        )
        .unwrap();
        writeln!(
            s,
            "  {:<28} | {:>16.3e} | {:>16.3e}",
            "Écart max vs oracle propre", self.baseline.max_abs_error, self.candidate.max_abs_error
        )
        .unwrap();
        writeln!(s).unwrap();
        writeln!(s, "  Écart A vs B :").unwrap();
        writeln!(s, "    max_abs_diff      : {:.6}", self.max_abs_diff).unwrap();
        writeln!(s, "    mean_abs_diff     : {:.6}", self.mean_abs_diff).unwrap();
        writeln!(s, "    cosine_similarity : {:.6}", self.cosine_similarity).unwrap();
        writeln!(s, "{bar}").unwrap();
        s
    }
}

pub fn run_attention_with_brick<B: Brick>(
    brick: B,
    ctx: LayerCtx,
    q_buf: &Buffer,
    k_buf: &Buffer,
    v_buf: &Buffer,
) -> Result<ScheduledLabReport, String> {
    let title = brick.name();
    let b = Builder::new();
    let q = b.param("q", q_buf.shape.clone());
    let k = b.param("k", k_buf.shape.clone());
    let v = b.param("v", v_buf.shape.clone());
    let (aux, aux_bufs) = brick.prepare_aux(&b, &q_buf.shape, &v_buf.shape);

    let block = AttentionBlock::new(brick, ctx);
    let out = block.forward(&b, &q, &k, &v, &aux);

    let mut all_inputs: Vec<&Buffer> = vec![q_buf, k_buf, v_buf];
    for ab in &aux_bufs {
        all_inputs.push(ab);
    }

    ScheduledLabReport::run(title, b.snapshot_graph(), out.id, &all_inputs)
}

/// Construit le graphe brut d'un `AttentionBlock` sans exécuter (utile pour Gate E1).
pub fn build_attention_graph<B: Brick>(
    brick: B,
    ctx: LayerCtx,
    q_shape: Shape,
    k_shape: Shape,
    v_shape: Shape,
) -> (crate::uop::Graph, crate::uop::UOpId) {
    let b = Builder::new();
    let q = b.param("q", q_shape.clone());
    let k = b.param("k", k_shape);
    let v = b.param("v", v_shape.clone());
    let (aux, _) = brick.prepare_aux(&b, &q_shape, &v_shape);
    let block = AttentionBlock::new(brick, ctx);
    let out = block.forward(&b, &q, &k, &v, &aux);
    (b.snapshot_graph(), out.id)
}

fn mean_abs_diff(a: &Buffer, b: &Buffer) -> f32 {
    let sum: f32 = a
        .data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| (x - y).abs())
        .sum();
    sum / (a.data.len().max(1) as f32)
}

fn cosine_similarity(a: &Buffer, b: &Buffer) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.data.iter().zip(b.data.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    dot / denom
}
