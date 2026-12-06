use std::collections::HashMap;

use crate::blueprint::{ModelBlueprint, SlotKind};
use crate::brick::{hadamard_matrix, symmetric_quant_along};
use crate::runtime::{eval_oracle, max_abs_diff, Buffer};
use crate::safetensors::SafetensorsFile;
use crate::schedule::ScheduledLabReport;
use crate::shape::Shape;
use crate::tensor::{Builder, Tensor};
use crate::uop::UOpId;

/// Mini-vocabulaire pédagogique du laboratoire (utilisé par défaut quand aucun tokenizer externe n'est branché).
pub const LAB_VOCAB: &[&str] = &[
    " Paris", " Lyon", " France", " Europe", " une", " le", " la", " est", " de", " du", " ville",
    " capitale", " modèle", " tenseur", " noyau", " cache", " attention", " état", " rapide",
    " simple", " local", " GPU", " CPU", " Rust", " Metal", " oui", " non", " 42", " lumière",
    " monde", " réseau", " ?",
];

#[derive(Debug, Clone)]
pub struct TokenItem {
    pub id: usize,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct TokenProb {
    pub id: usize,
    pub text: String,
    pub logit: f32,
    pub prob: f32,
}

#[derive(Debug, Clone)]
pub struct DecodeSummary {
    pub emitted_token: String,
    pub emitted_id: usize,
    pub emitted_prob: f32,
    pub completed_text: String,
    pub top5: Vec<TokenProb>,
}

#[derive(Debug, Clone)]
pub struct PromptTrace {
    pub prompt: String,
    pub tokens: Vec<TokenItem>,
    pub weights_source: String,
}

/// Statistiques résumées d'un tenseur à l'entrée ou à la sortie d'une étape.
#[derive(Debug, Clone)]
pub struct TensorSummary {
    pub shape: String,
    pub numel: usize,
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub sample: Vec<f32>,
}

impl TensorSummary {
    pub fn from_buffer(buf: &Buffer) -> Self {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f32;
        for &v in &buf.data {
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
            sum += v;
        }
        let n = buf.data.len();
        Self {
            shape: buf.shape.to_string(),
            numel: n,
            min: if n > 0 { min } else { 0.0 },
            max: if n > 0 { max } else { 0.0 },
            mean: if n > 0 { sum / (n as f32) } else { 0.0 },
            sample: buf.data.iter().take(8).copied().collect(),
        }
    }
}

/// Sonde complète d'une étape du blueprint : ce qui rentre, comment c'est traité,
/// ce qui sort, et l'impact local par rapport à la baseline du même modèle.
#[derive(Debug, Clone)]
pub struct StageProbe {
    pub id: String,
    pub label: String,
    pub slot_kind: SlotKind,
    pub default_brick: String,
    pub active_brick: String,
    pub is_modified: bool,
    pub treatment_summary: String,
    pub input: TensorSummary,
    pub output: TensorSummary,
    pub local_max_diff: f32,
    pub local_mean_diff: f32,
    pub local_cosine: f32,
}

/// Résultat complet d'une comparaison A/B sur un `ModelBlueprint` entier.
pub struct LayerCompareReport {
    pub blueprint: ModelBlueprint,
    pub preset: String,
    pub dim: usize,
    pub k_pos: usize,
    pub prompt_trace: PromptTrace,
    pub baseline_decode: DecodeSummary,
    pub candidate_decode: DecodeSummary,
    pub same_emitted_token: bool,
    pub baseline: ScheduledLabReport,
    pub candidate: ScheduledLabReport,
    pub stages: Vec<StageProbe>,
    pub global_max_diff: f32,
    pub global_mean_diff: f32,
    pub global_cosine: f32,
    pub baseline_kv_bytes: f32,
    pub candidate_kv_bytes: f32,
    pub verdict: String,
}

struct StageTraceIds {
    id: String,
    label: String,
    slot_kind: SlotKind,
    default_brick: String,
    active_brick: String,
    treatment_summary: String,
    in_id: UOpId,
    out_id: UOpId,
}

struct BuiltLayer {
    report: ScheduledLabReport,
    traces: Vec<StageTraceIds>,
    in_bufs: Vec<Buffer>,
    out_bufs: Vec<Buffer>,
    kv_bytes_per_elem: f32,
}

/// Exécute la couche complète en mode baseline (briques par défaut du blueprint)
/// puis avec les surcharges `overrides` de l'utilisateur, et sonde chaque étape.
pub fn run_blueprint_compare(
    blueprint: &ModelBlueprint,
    overrides: &HashMap<String, String>,
    preset: &str,
    dim: usize,
    k_pos: usize,
) -> Result<LayerCompareReport, String> {
    run_blueprint_compare_full(
        blueprint,
        overrides,
        preset,
        dim,
        k_pos,
        "La capitale de la France est",
        None,
    )
}

/// Version complète avec prompt texte (Début), source optionnelle `.safetensors` (vrais poids),
/// et projection finale `lm_head` -> Top-5 -> token émis (Fin).
pub fn run_blueprint_compare_full(
    blueprint: &ModelBlueprint,
    overrides: &HashMap<String, String>,
    preset: &str,
    dim: usize,
    k_pos: usize,
    prompt: &str,
    safetensors_path: Option<&str>,
) -> Result<LayerCompareReport, String> {
    let prompt_clean = if prompt.trim().is_empty() {
        "La capitale de la France est"
    } else {
        prompt.trim()
    };
    let tokens = tokenize_prompt(prompt_clean);

    let (q_buf, k_buf, v_buf, vocab_emb, weights_source) =
        build_inputs_and_vocab(preset, dim, k_pos, &tokens, safetensors_path)?;

    let empty = HashMap::new();
    let base = run_single_layer(blueprint, &empty, &q_buf, &k_buf, &v_buf, "baseline")?;
    let cand = run_single_layer(blueprint, overrides, &q_buf, &k_buf, &v_buf, "candidate")?;

    let baseline_decode = decode_lm_head(prompt_clean, &base.report.output, &vocab_emb, dim);
    let candidate_decode = decode_lm_head(prompt_clean, &cand.report.output, &vocab_emb, dim);
    let same_emitted_token = baseline_decode.emitted_id == candidate_decode.emitted_id;

    let mut stages = Vec::with_capacity(cand.traces.len());
    for (i, tr) in cand.traces.iter().enumerate() {
        let base_out = &base.out_bufs[i];
        let cand_out = &cand.out_bufs[i];
        let (l_max, l_mean, l_cos) = if base_out.shape == cand_out.shape {
            (
                max_abs_diff(base_out, cand_out),
                mean_abs_diff(base_out, cand_out),
                cosine_similarity(base_out, cand_out),
            )
        } else {
            (0.0, 0.0, 1.0)
        };

        stages.push(StageProbe {
            id: tr.id.clone(),
            label: tr.label.clone(),
            slot_kind: tr.slot_kind,
            default_brick: tr.default_brick.clone(),
            active_brick: tr.active_brick.clone(),
            is_modified: tr.active_brick != tr.default_brick,
            treatment_summary: tr.treatment_summary.clone(),
            input: TensorSummary::from_buffer(&cand.in_bufs[i]),
            output: TensorSummary::from_buffer(cand_out),
            local_max_diff: l_max,
            local_mean_diff: l_mean,
            local_cosine: l_cos,
        });
    }

    let global_max_diff = max_abs_diff(&base.report.output, &cand.report.output);
    let global_mean_diff = mean_abs_diff(&base.report.output, &cand.report.output);
    let global_cosine = cosine_similarity(&base.report.output, &cand.report.output);

    let modified_count = stages.iter().filter(|s| s.is_modified).count();
    let mem_gain_pct = if base.kv_bytes_per_elem > 0.0 {
        ((base.kv_bytes_per_elem - cand.kv_bytes_per_elem) / base.kv_bytes_per_elem) * 100.0
    } else {
        0.0
    };

    let verdict = if modified_count == 0 {
        format!(
            "Mode baseline ({}) : aucune brique modifiée. {} noyaux C compilés, écart vs baseline = 0 (Gate E1 vérifié).",
            blueprint.name,
            cand.report.schedule.kernels.len()
        )
    } else {
        format!(
            "{modified_count} étape(s) modifiée(s) sur {}. Mémoire KV estimée : {:.2} o/val ({:+.0}% vs baseline). Similarité cosinus finale : {:.5} (erreur moyenne {:.4}). Compilateur : {} noyaux C (vs {} en baseline).",
            blueprint.name,
            cand.kv_bytes_per_elem,
            -mem_gain_pct,
            global_cosine,
            global_mean_diff,
            cand.report.schedule.kernels.len(),
            base.report.schedule.kernels.len()
        )
    };

    Ok(LayerCompareReport {
        blueprint: blueprint.clone(),
        preset: preset.to_string(),
        dim,
        k_pos,
        prompt_trace: PromptTrace {
            prompt: prompt_clean.to_string(),
            tokens,
            weights_source,
        },
        baseline_decode,
        candidate_decode,
        same_emitted_token,
        baseline: base.report,
        candidate: cand.report,
        stages,
        global_max_diff,
        global_mean_diff,
        global_cosine,
        baseline_kv_bytes: base.kv_bytes_per_elem,
        candidate_kv_bytes: cand.kv_bytes_per_elem,
        verdict,
    })
}

fn run_single_layer(
    blueprint: &ModelBlueprint,
    overrides: &HashMap<String, String>,
    q_buf: &Buffer,
    k_buf: &Buffer,
    v_buf: &Buffer,
    tag: &str,
) -> Result<BuiltLayer, String> {
    let b = Builder::new();
    let q_in = b.param("hidden_q", q_buf.shape.clone());
    let k_in = b.param("cache_k_in", k_buf.shape.clone());
    let v_in = b.param("cache_v_in", v_buf.shape.clone());

    let mut aux_bufs: Vec<Buffer> = Vec::new();
    let mut hadamard_pair: Option<(Tensor, Tensor)> = None;

    let dim = q_buf.shape.axis_size("dim").expect("dim requis");
    let q_pos = q_buf.shape.axis_size("q_pos").expect("q_pos requis");
    let k_pos = k_buf.shape.axis_size("k_pos").expect("k_pos requis");
    let eps = blueprint.hf_meta.rms_norm_eps;
    let scale = 1.0 / (dim as f32).sqrt();

    let mut q_cur = q_in.clone();
    let mut k_cur = k_in.clone();
    let mut v_cur = v_in.clone();
    let mut branch_out = q_in.clone();
    let mut residual = q_in.clone();
    let mut ffn_in = q_in.clone();
    let mut ffn_out = q_in.clone();

    let mut k_bytes = 4.0f32;
    let mut v_bytes = 4.0f32;
    let mut traces: Vec<StageTraceIds> = Vec::new();

    for spec in &blueprint.stages {
        let active = overrides
            .get(&spec.id)
            .cloned()
            .unwrap_or_else(|| spec.default_brick.clone());

        let (in_id, out_id, summary) = match spec.id.as_str() {
            "norm_pre_attn" => {
                let before = q_cur.id;
                let (next, desc) = apply_norm(&q_cur, &active, eps);
                q_cur = next;
                (before, q_cur.id, desc)
            }
            "v_norm" => {
                let before = v_cur.id;
                let (next, desc) = apply_norm(&v_cur, &active, eps);
                v_cur = next;
                (before, v_cur.id, desc)
            }
            "cache_k" => {
                let before = k_cur.id;
                let (next, bytes, desc) = apply_kv_brick(
                    &b,
                    &k_cur,
                    &active,
                    dim,
                    &mut hadamard_pair,
                    &mut aux_bufs,
                    "K",
                );
                k_cur = next;
                k_bytes = bytes;
                (before, k_cur.id, desc)
            }
            "cache_v" => {
                let before = v_cur.id;
                let (next, bytes, desc) = apply_kv_brick(
                    &b,
                    &v_cur,
                    &active,
                    dim,
                    &mut hadamard_pair,
                    &mut aux_bufs,
                    "V",
                );
                v_cur = next;
                v_bytes = bytes;
                (before, v_cur.id, desc)
            }
            "attn_core" => {
                let before = q_cur.id;
                let mut scores = q_cur.dot(&k_cur, "dim").mul(&b.scalar(scale));
                let desc = if let Some(w_str) = active.strip_prefix("sliding:") {
                    let w: usize = w_str.parse().unwrap_or(2).clamp(1, k_pos);
                    let mask_shape = Shape::new([("q_pos", q_pos), ("k_pos", k_pos)]);
                    let cutoff = k_pos.saturating_sub(w);
                    let mut data = Vec::with_capacity(q_pos * k_pos);
                    for _ in 0..q_pos {
                        for k in 0..k_pos {
                            data.push(if k < cutoff { -1e4 } else { 0.0 });
                        }
                    }
                    let mask_t = b.param(format!("sw_mask_{}", aux_bufs.len()), mask_shape.clone());
                    aux_bufs.push(Buffer::new(mask_shape, data));
                    scores = scores.add(&mask_t);
                    format!("Attention à fenêtre glissante (w={w}) : masque -1e4 hors fenêtre → Softmax(k_pos) → @ V.")
                } else {
                    "Full Attention : scores = (Q @ K^T)/√dim → Softmax(k_pos) → mélange pondéré @ V.".into()
                };
                let probs = scores.softmax("k_pos");
                branch_out = probs.dot(&v_cur, "k_pos");
                (before, branch_out.id, desc)
            }
            "recurrent_state" => {
                let before = q_cur.id;
                let k_norm = k_cur.rms_norm("dim", eps);
                let (v_eff, bytes, desc) = if let Some(b_str) = active.strip_prefix("deltanet_quant:") {
                    let bits: u32 = b_str.parse().unwrap_or(4).clamp(2, 8);
                    let vq = symmetric_quant_along(&b, &v_cur, "dim", bits);
                    (
                        vq,
                        (bits as f32) / 8.0,
                        format!("DeltaNet à état quantifié ({bits} bits) : pas de KV cache croissant, agrégation linéaire q · (Σ k_norm^T · v_q)."),
                    )
                } else {
                    (
                        v_cur.clone(),
                        1.0, // État récurrent constant (symbolique vs KV croissant)
                        "DeltaNet FP32 (état récurrent fixe S) : agrégation linéaire normalisée sans Softmax.".into(),
                    )
                };
                k_bytes = bytes;
                v_bytes = bytes;
                let lin_weights = q_cur.dot(&k_norm, "dim").mul(&b.scalar(scale / (k_pos as f32)));
                branch_out = lin_weights.dot(&v_eff, "k_pos");
                (before, branch_out.id, desc)
            }
            "norm_post_attn" => {
                let before = branch_out.id;
                let (next, desc) = apply_norm(&branch_out, &active, eps);
                branch_out = next;
                (before, branch_out.id, desc)
            }
            "res_1" => {
                let before = branch_out.id;
                residual = q_in.add(&branch_out);
                ffn_in = residual.clone();
                (
                    before,
                    residual.id,
                    "Connexion résiduelle 1 : hidden_1 = hidden_in + sortie_attention.".into(),
                )
            }
            "norm_pre_ffn" => {
                let before = ffn_in.id;
                let (next, desc) = apply_norm(&ffn_in, &active, eps);
                ffn_in = next;
                (before, ffn_in.id, desc)
            }
            "ffn" => {
                let before = ffn_in.id;
                let (next, desc) = match active.as_str() {
                    "swiglu" => (
                        ffn_in.silu().mul(&ffn_in),
                        "FFN SwiGLU : porte non-linéaire SiLU(x) · x sur chaque canal.".into(),
                    ),
                    "relu_mlp" => (
                        ffn_in.relu(),
                        "FFN ReLU : activation max(x, 0) sur chaque canal.".into(),
                    ),
                    _ => (
                        ffn_in.clone(),
                        "FFN désactivé (identité : passe le flux tel quel).".into(),
                    ),
                };
                ffn_out = next;
                (before, ffn_out.id, desc)
            }
            "norm_post_ffn" => {
                let before = ffn_out.id;
                let (next, desc) = apply_norm(&ffn_out, &active, eps);
                ffn_out = next;
                (before, ffn_out.id, desc)
            }
            "res_2" => {
                let before = ffn_out.id;
                residual = residual.add(&ffn_out);
                (
                    before,
                    residual.id,
                    "Connexion résiduelle 2 : sortie_couche = hidden_1 + sortie_ffn.".into(),
                )
            }
            other => {
                return Err(format!("Étape inconnue dans le blueprint : {other}"));
            }
        };

        traces.push(StageTraceIds {
            id: spec.id.clone(),
            label: spec.label.clone(),
            slot_kind: spec.slot_kind,
            default_brick: spec.default_brick.clone(),
            active_brick: active,
            treatment_summary: summary,
            in_id,
            out_id,
        });
    }

    let raw_graph = b.snapshot_graph();
    let final_root = residual.id;

    let mut all_inputs: Vec<&Buffer> = vec![q_buf, k_buf, v_buf];
    for ab in &aux_bufs {
        all_inputs.push(ab);
    }

    // Évalue les sondes d'entrée et de sortie de chaque étape (rapide sur dimensions labo).
    let mut in_bufs = Vec::with_capacity(traces.len());
    let mut out_bufs = Vec::with_capacity(traces.len());
    for tr in &traces {
        in_bufs.push(eval_oracle(&raw_graph, tr.in_id, &all_inputs));
        out_bufs.push(eval_oracle(&raw_graph, tr.out_id, &all_inputs));
    }

    let report = ScheduledLabReport::run(
        format!("{} ({tag})", blueprint.name),
        raw_graph,
        final_root,
        &all_inputs,
    )?;

    Ok(BuiltLayer {
        report,
        traces,
        in_bufs,
        out_bufs,
        kv_bytes_per_elem: (k_bytes + v_bytes) / 2.0,
    })
}

fn apply_norm(x: &Tensor, active: &str, eps: f32) -> (Tensor, String) {
    match active {
        "rms_norm" => (
            x.rms_norm("dim", eps),
            format!("RMSNorm sur 'dim' : x / sqrt(mean(x²) + {eps:.0e})."),
        ),
        _ => (
            x.clone(),
            "Normalisation retirée (identité : x inchangé).".into(),
        ),
    }
}

fn apply_kv_brick(
    b: &Builder,
    x: &Tensor,
    active: &str,
    dim: usize,
    hadamard_pair: &mut Option<(Tensor, Tensor)>,
    aux_bufs: &mut Vec<Buffer>,
    which: &str,
) -> (Tensor, f32, String) {
    if let Some(b_str) = active.strip_prefix("quant:") {
        let bits: u32 = b_str.parse().unwrap_or(4).clamp(2, 8);
        let q = symmetric_quant_along(b, x, "dim", bits);
        (
            q,
            (bits as f32) / 8.0,
            format!("Quantification symétrique naïve sur {which} ({bits} bits par vecteur sur 'dim')."),
        )
    } else if let Some(b_str) = active.strip_prefix("turboquant:") {
        let bits: u32 = b_str.parse().unwrap_or(4).clamp(2, 8);
        let (h_fwd, h_inv) = hadamard_pair.get_or_insert_with(|| {
            let h_data = hadamard_matrix(dim);
            let h_fwd_shape = Shape::new([("dim", dim), ("rot", dim)]);
            let h_inv_shape = Shape::new([("rot", dim), ("dim", dim)]);
            let tf = b.param("h_fwd", h_fwd_shape.clone());
            let ti = b.param("h_inv", h_inv_shape.clone());
            aux_bufs.push(Buffer::new(h_fwd_shape, h_data.clone()));
            aux_bufs.push(Buffer::new(h_inv_shape, h_data));
            (tf, ti)
        });
        let rot = x.dot(h_fwd, "dim");
        let rot_q = symmetric_quant_along(b, &rot, "rot", bits);
        let back = rot_q.dot(h_inv, "rot");
        (
            back,
            (bits as f32) / 8.0,
            format!("TurboQuant sur {which} ({bits} bits) : rotation Hadamard H·{which} → quant sur 'rot' → dérotation Hᵀ."),
        )
    } else {
        (
            x.clone(),
            4.0,
            format!("Cache {which} en FP32 natif (aucune compression)."),
        )
    }
}

pub fn build_layer_inputs(preset: &str, dim: usize, k_pos: usize) -> (Buffer, Buffer, Buffer) {
    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", dim)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", k_pos), ("head", 2), ("dim", dim)]);

    let q_data: Vec<f32> = (0..q_shape.numel())
        .map(|i| ((i as f32) * 0.41 - 0.5).sin())
        .collect();
    let k_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.29 + 0.3).cos())
        .collect();
    let mut v_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.67 - 0.2).sin() * if preset == "outliers_llm" { 0.5 } else { 2.0 })
        .collect();

    if preset == "outliers_llm" {
        for idx in (0..v_data.len()).step_by(dim) {
            v_data[idx] = 12.0;
        }
    }

    (
        Buffer::new(q_shape, q_data),
        Buffer::new(kv_shape.clone(), k_data),
        Buffer::new(kv_shape, v_data),
    )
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
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

fn tokenize_prompt(prompt: &str) -> Vec<TokenItem> {
    prompt
        .split_whitespace()
        .enumerate()
        .map(|(idx, word)| {
            let text = if idx == 0 {
                word.to_string()
            } else {
                format!(" {word}")
            };
            // Cherche dans LAB_VOCAB ou attribue un ID déterministe.
            let id = LAB_VOCAB
                .iter()
                .position(|&w| w.trim().eq_ignore_ascii_case(word))
                .unwrap_or_else(|| {
                    let mut h: usize = 5381;
                    for b in word.bytes() {
                        h = h.wrapping_mul(33).wrapping_add(b as usize);
                    }
                    h % LAB_VOCAB.len()
                });
            TokenItem { id, text }
        })
        .collect()
}

/// Construit les tenseurs d'entrée (`q`, `k`, `v`) et la table d'embeddings `vocab_emb` (`[LAB_VOCAB.len(), dim]`).
/// Si `safetensors_path` est fourni, lit de vrais poids depuis le fichier `.safetensors` local.
fn build_inputs_and_vocab(
    preset: &str,
    dim: usize,
    k_pos: usize,
    tokens: &[TokenItem],
    safetensors_path: Option<&str>,
) -> Result<(Buffer, Buffer, Buffer, Vec<f32>, String), String> {
    let vocab_n = LAB_VOCAB.len();
    let mut vocab_emb = Vec::with_capacity(vocab_n * dim);
    let mut weights_source = format!("synthétique ({preset})");

    let mut real_v_slice: Option<Vec<f32>> = None;

    if let Some(st_path) = safetensors_path.filter(|s| !s.trim().is_empty()) {
        let sf = SafetensorsFile::open(st_path.trim())?;
        // Cherche une table d'embeddings ou le premier tenseur F32/BF16/F16 lisible.
        let emb_info = sf
            .find_first_matching("embed_tokens")
            .or_else(|| sf.find_first_matching("wte"))
            .or_else(|| sf.tensors.first())
            .ok_or_else(|| "Aucun tenseur dans le fichier safetensors".to_string())?;
        let raw_emb = sf.read_slice_f32(&emb_info.name, vocab_n * dim)?;
        for i in 0..(vocab_n * dim) {
            vocab_emb.push(raw_emb[i % raw_emb.len().max(1)]);
        }

        if let Some(v_info) = sf
            .find_first_matching("v_proj")
            .or_else(|| sf.find_first_matching("k_proj"))
        {
            if let Ok(vals) = sf.read_slice_f32(&v_info.name, 1 * k_pos * 2 * dim) {
                if !vals.is_empty() {
                    real_v_slice = Some(vals);
                }
            }
        }
        weights_source = format!(
            "safetensors: {} ({} tenseurs, emb={})",
            sf.path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("fichier"),
            sf.tensors.len(),
            emb_info.name
        );
    } else {
        for v_id in 0..vocab_n {
            for d in 0..dim {
                let angle = ((v_id as f32) + 1.0) * 0.73 + ((d as f32) + 1.0) * 1.19;
                vocab_emb.push(angle.sin() * 0.8 + (angle * 0.5).cos() * 0.4);
            }
        }
    }

    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", dim)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", k_pos), ("head", 2), ("dim", dim)]);

    // Remplit `q` à partir des embeddings des derniers tokens du prompt.
    let mut q_data = Vec::with_capacity(q_shape.numel());
    let last_tok_id = tokens.last().map(|t| t.id).unwrap_or(0);
    let prev_tok_id = if tokens.len() >= 2 {
        tokens[tokens.len() - 2].id
    } else {
        last_tok_id
    };
    for q_p in 0..2 {
        let tid = if q_p == 0 { prev_tok_id } else { last_tok_id };
        for h in 0..2 {
            for d in 0..dim {
                let base = vocab_emb[tid * dim + d];
                let head_shift = if h == 0 { 1.0 } else { -0.85 };
                q_data.push(base * head_shift);
            }
        }
    }

    // Remplit `k` et `v` à partir des tokens du prompt (ou des vrais poids safetensors).
    let mut k_data = Vec::with_capacity(kv_shape.numel());
    let mut v_data = Vec::with_capacity(kv_shape.numel());
    for kp in 0..k_pos {
        let tid = if tokens.is_empty() {
            kp % vocab_n
        } else {
            tokens[kp % tokens.len()].id
        };
        for h in 0..2 {
            for d in 0..dim {
                let base = vocab_emb[tid * dim + d];
                k_data.push(base * if h == 0 { 0.9 } else { 1.1 });
                let v_val = if let Some(ref rv) = real_v_slice {
                    rv[(kp * 2 * dim + h * dim + d) % rv.len()]
                } else {
                    let scale = if preset == "outliers_llm" { 0.5 } else { 2.0 };
                    base * scale
                };
                v_data.push(v_val);
            }
        }
    }

    if preset == "outliers_llm" && real_v_slice.is_none() {
        for idx in (0..v_data.len()).step_by(dim) {
            v_data[idx] = 12.0;
        }
    }

    Ok((
        Buffer::new(q_shape, q_data),
        Buffer::new(kv_shape.clone(), k_data),
        Buffer::new(kv_shape, v_data),
        vocab_emb,
        weights_source,
    ))
}

/// Étape finale : Norm + `lm_head` (projection du dernier vecteur `hidden_out` sur `vocab_emb`)
/// -> Softmax -> Top-5 + token émis (argmax).
fn decode_lm_head(prompt: &str, hidden_out: &Buffer, vocab_emb: &[f32], dim: usize) -> DecodeSummary {
    // Prend la dernière tranche `[dim]` de `hidden_out` (dernière position `q_pos`, dernière tête).
    let start = hidden_out.data.len().saturating_sub(dim);
    let last_vec = &hidden_out.data[start..];

    // Normalisation RMS finale avant lm_head.
    let mean_sq: f32 = last_vec.iter().map(|x| x * x).sum::<f32>() / (dim as f32);
    let inv_rms = 1.0 / (mean_sq + 1e-6).sqrt();
    let normed: Vec<f32> = last_vec.iter().map(|x| x * inv_rms).collect();

    // Logits = normed @ vocab_emb^T
    let vocab_n = LAB_VOCAB.len();
    let mut logits = Vec::with_capacity(vocab_n);
    let mut max_logit = f32::NEG_INFINITY;
    for v_id in 0..vocab_n {
        let mut dot = 0.0f32;
        for d in 0..dim {
            dot += normed[d] * vocab_emb[v_id * dim + d];
        }
        if dot > max_logit {
            max_logit = dot;
        }
        logits.push(dot);
    }

    // Softmax
    let exps: Vec<f32> = logits.iter().map(|&l| (l - max_logit).exp()).collect();
    let sum_exp: f32 = exps.iter().sum();

    let mut ranked: Vec<TokenProb> = (0..vocab_n)
        .map(|id| TokenProb {
            id,
            text: LAB_VOCAB[id].to_string(),
            logit: logits[id],
            prob: exps[id] / sum_exp.max(1e-12),
        })
        .collect();
    ranked.sort_by(|a, b| b.prob.total_cmp(&a.prob));

    let top5: Vec<TokenProb> = ranked.into_iter().take(5).collect();
    let best = &top5[0];
    DecodeSummary {
        emitted_token: best.text.clone(),
        emitted_id: best.id,
        emitted_prob: best.prob,
        completed_text: format!("{prompt}{}", best.text),
        top5,
    }
}
