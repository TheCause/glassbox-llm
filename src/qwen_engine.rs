use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::blueprint::{ModelBlueprint, SlotKind};
use crate::brick::hadamard_matrix;
use crate::layer::{DecodeSummary, PromptTrace, StageProbe, TensorSummary, TokenItem, TokenProb};
use crate::safetensors::SafetensorsFile;
use crate::tokenizer::BpeTokenizer;

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// Calcule `C[m, n] = A[m, k] @ B[n, k]^T` (accéléré par Apple Accelerate sur macOS).
fn matmul_nt(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    #[cfg(target_os = "macos")]
    unsafe {
        // CblasRowMajor = 101, CblasNoTrans = 111, CblasTrans = 112
        cblas_sgemm(
            101,
            111,
            112,
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            k as i32,
            b.as_ptr(),
            k as i32,
            0.0,
            c.as_mut_ptr(),
            n as i32,
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                let a_row = &a[i * k..(i + 1) * k];
                let b_row = &b[j * k..(j + 1) * k];
                for p in 0..k {
                    acc += a_row[p] * b_row[p];
                }
                c[i * n + j] = acc;
            }
        }
    }
    c
}

fn add_bias_inplace(x: &mut [f32], bias: &[f32], m: usize, n: usize) {
    for i in 0..m {
        let row = &mut x[i * n..(i + 1) * n];
        for j in 0..n {
            row[j] += bias[j];
        }
    }
}

pub struct QwenConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub eos_token_id: u32,
}

impl Default for QwenConfig {
    fn default() -> Self {
        Self {
            hidden_size: 896,
            intermediate_size: 4864,
            num_hidden_layers: 24,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 151936,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            eos_token_id: 151645,
        }
    }
}

struct QwenLayerWeights {
    input_ln: Vec<f32>,
    q_w: Vec<f32>,
    q_b: Vec<f32>,
    k_w: Vec<f32>,
    k_b: Vec<f32>,
    v_w: Vec<f32>,
    v_b: Vec<f32>,
    o_w: Vec<f32>,
    post_ln: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
}

/// Modèle Qwen2.5-0.5B-Instruct complet chargé en mémoire avec ses vrais poids et tokenizer.
pub struct QwenModel {
    pub cfg: QwenConfig,
    pub tokenizer: BpeTokenizer,
    pub blueprint: ModelBlueprint,
    embed_tokens: Vec<f32>,
    layers: Vec<QwenLayerWeights>,
    final_norm: Vec<f32>,
    hadamard_64: Vec<f32>,
    pub load_time: Duration,
}

pub struct RealCompareReport {
    pub blueprint: ModelBlueprint,
    pub inspect_layer: usize,
    pub scope: String,
    pub prompt_trace: PromptTrace,
    pub baseline_decode: DecodeSummary,
    pub candidate_decode: DecodeSummary,
    pub baseline_generated: String,
    pub candidate_generated: String,
    pub same_emitted_token: bool,
    pub stages: Vec<StageProbe>,
    pub global_max_diff: f32,
    pub global_mean_diff: f32,
    pub global_cosine: f32,
    pub baseline_kv_bytes: f32,
    pub candidate_kv_bytes: f32,
    pub baseline_ms: f64,
    pub candidate_ms: f64,
    pub verdict: String,
}

struct CapturedStage {
    id: String,
    label: String,
    slot_kind: SlotKind,
    default_brick: String,
    active_brick: String,
    treatment_summary: String,
    in_vec: Vec<f32>,
    in_shape: String,
    out_vec: Vec<f32>,
    out_shape: String,
}

struct ForwardRun {
    generated_text: String,
    decode_first: DecodeSummary,
    last_hidden: Vec<f32>,
    stages: Vec<CapturedStage>,
    kv_bytes_per_elem: f32,
    elapsed: Duration,
}

impl QwenModel {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, String> {
        let t0 = Instant::now();
        let dir = model_dir.as_ref();
        let cfg_path = dir.join("config.json");
        let tok_path = dir.join("tokenizer.json");
        let st_path = dir.join("model.safetensors");

        let blueprint = ModelBlueprint::load_from_hf_source(
            cfg_path.to_str().ok_or("chemin config invalide")?,
        )?;
        let tokenizer = BpeTokenizer::from_file(&tok_path)?;
        let sf = SafetensorsFile::open(&st_path)?;

        let cfg = QwenConfig::default();
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let embed_tokens = sf.read_slice_f32("model.embed_tokens.weight", cfg.vocab_size * h)?;
        let final_norm = sf.read_slice_f32("model.norm.weight", h)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(QwenLayerWeights {
                input_ln: sf.read_slice_f32(&format!("{p}.input_layernorm.weight"), h)?,
                q_w: sf.read_slice_f32(&format!("{p}.self_attn.q_proj.weight"), h * h)?,
                q_b: sf.read_slice_f32(&format!("{p}.self_attn.q_proj.bias"), h)?,
                k_w: sf.read_slice_f32(&format!("{p}.self_attn.k_proj.weight"), kv_dim * h)?,
                k_b: sf.read_slice_f32(&format!("{p}.self_attn.k_proj.bias"), kv_dim)?,
                v_w: sf.read_slice_f32(&format!("{p}.self_attn.v_proj.weight"), kv_dim * h)?,
                v_b: sf.read_slice_f32(&format!("{p}.self_attn.v_proj.bias"), kv_dim)?,
                o_w: sf.read_slice_f32(&format!("{p}.self_attn.o_proj.weight"), h * h)?,
                post_ln: sf.read_slice_f32(&format!("{p}.post_attention_layernorm.weight"), h)?,
                gate_w: sf.read_slice_f32(&format!("{p}.mlp.gate_proj.weight"), inter * h)?,
                up_w: sf.read_slice_f32(&format!("{p}.mlp.up_proj.weight"), inter * h)?,
                down_w: sf.read_slice_f32(&format!("{p}.mlp.down_proj.weight"), h * inter)?,
            });
        }

        let hadamard_64 = hadamard_matrix(cfg.head_dim);

        Ok(Self {
            cfg,
            tokenizer,
            blueprint,
            embed_tokens,
            layers,
            final_norm,
            hadamard_64,
            load_time: t0.elapsed(),
        })
    }

    /// Compare la baseline FP32 (A) contre les briques choisies par l'utilisateur (B)
    /// sur une vraie génération Qwen2.5-0.5B-Instruct.
    pub fn compare_generation(
        &self,
        prompt: &str,
        overrides: &HashMap<String, String>,
        inspect_layer: usize,
        scope: &str,
        max_new_tokens: usize,
    ) -> Result<RealCompareReport, String> {
        let prompt_clean = if prompt.trim().is_empty() {
            "La capitale de la France est"
        } else {
            prompt
        };
        let token_ids = self.tokenizer.encode(prompt_clean);
        if token_ids.is_empty() {
            return Err("Le prompt ne produit aucun token.".into());
        }
        let tokens: Vec<TokenItem> = token_ids
            .iter()
            .map(|&id| TokenItem {
                id: id as usize,
                text: self.tokenizer.decode_token(id),
            })
            .collect();

        let inspect_layer = inspect_layer.min(self.cfg.num_hidden_layers - 1);
        let max_new = max_new_tokens.clamp(1, 16);

        let empty = HashMap::new();
        let base = self.run_generate(&token_ids, prompt_clean, &empty, inspect_layer, scope, max_new);
        let cand = self.run_generate(&token_ids, prompt_clean, overrides, inspect_layer, scope, max_new);

        let mut stages = Vec::with_capacity(cand.stages.len());
        for (i, st) in cand.stages.iter().enumerate() {
            let base_out = &base.stages[i].out_vec;
            let (l_max, l_mean, l_cos) = vec_diffs(base_out, &st.out_vec);
            stages.push(StageProbe {
                id: st.id.clone(),
                label: st.label.clone(),
                slot_kind: st.slot_kind,
                default_brick: st.default_brick.clone(),
                active_brick: st.active_brick.clone(),
                is_modified: st.active_brick != st.default_brick,
                treatment_summary: st.treatment_summary.clone(),
                input: summary_from_slice(&st.in_shape, &st.in_vec),
                output: summary_from_slice(&st.out_shape, &st.out_vec),
                local_max_diff: l_max,
                local_mean_diff: l_mean,
                local_cosine: l_cos,
            });
        }

        let (g_max, g_mean, g_cos) = vec_diffs(&base.last_hidden, &cand.last_hidden);
        let same_emitted_token = base.decode_first.emitted_id == cand.decode_first.emitted_id;
        let mod_count = stages.iter().filter(|s| s.is_modified).count();
        let scope_label = if scope == "layer" {
            format!("couche {inspect_layer} uniquement")
        } else {
            "toutes les 24 couches".to_string()
        };

        let verdict = if mod_count == 0 {
            format!(
                "Vraie inférence Qwen2.5-0.5B-Instruct (24 couches, baseline FP32) en {:.0} ms. 1er token : {:?} ({:.1}%). Texte généré : {:?}",
                cand.elapsed.as_secs_f64() * 1000.0,
                cand.decode_first.emitted_token,
                cand.decode_first.emitted_prob * 100.0,
                cand.generated_text
            )
        } else {
            format!(
                "{mod_count} brique(s) modifiée(s) ({scope_label}) sur Qwen2.5-0.5B. KV estimé : {:.2} o/val vs {:.2} o/val. Cosinus hidden final : {:.5}. 1er token : {} ({:?} vs {:?}).",
                cand.kv_bytes_per_elem,
                base.kv_bytes_per_elem,
                g_cos,
                if same_emitted_token { "identique" } else { "CHANGÉ" },
                cand.decode_first.emitted_token,
                base.decode_first.emitted_token
            )
        };

        Ok(RealCompareReport {
            blueprint: self.blueprint.clone(),
            inspect_layer,
            scope: scope.to_string(),
            prompt_trace: PromptTrace {
                prompt: prompt_clean.to_string(),
                tokens,
                weights_source: format!(
                    "Qwen2.5-0.5B-Instruct RÉEL (24 couches, 494M params, {:.0} ms)",
                    cand.elapsed.as_secs_f64() * 1000.0
                ),
            },
            baseline_decode: base.decode_first,
            candidate_decode: cand.decode_first,
            baseline_generated: base.generated_text,
            candidate_generated: cand.generated_text,
            same_emitted_token,
            stages,
            global_max_diff: g_max,
            global_mean_diff: g_mean,
            global_cosine: g_cos,
            baseline_kv_bytes: base.kv_bytes_per_elem,
            candidate_kv_bytes: cand.kv_bytes_per_elem,
            baseline_ms: base.elapsed.as_secs_f64() * 1000.0,
            candidate_ms: cand.elapsed.as_secs_f64() * 1000.0,
            verdict,
        })
    }

    fn run_generate(
        &self,
        prompt_ids: &[u32],
        prompt_text: &str,
        overrides: &HashMap<String, String>,
        inspect_layer: usize,
        scope: &str,
        max_new: usize,
    ) -> ForwardRun {
        let t0 = Instant::now();
        let n_layers = self.cfg.num_hidden_layers;

        // KV cache réel : pour chaque couche, liste contiguë [pos * kv_dim]
        let mut k_caches: Vec<Vec<f32>> = vec![Vec::new(); n_layers];
        let mut v_caches: Vec<Vec<f32>> = vec![Vec::new(); n_layers];

        let mut captured_stages = Vec::new();
        let mut kv_bytes_per_elem = 4.0f32;

        // 1. Prefill du prompt entier
        let (first_logits, last_hidden) = self.forward_step(
            prompt_ids,
            0,
            &mut k_caches,
            &mut v_caches,
            overrides,
            inspect_layer,
            scope,
            true,
            &mut captured_stages,
            &mut kv_bytes_per_elem,
        );

        let decode_first = self.logits_to_decode(prompt_text, &first_logits);
        let mut generated_ids = vec![decode_first.emitted_id as u32];
        let mut cur_pos = prompt_ids.len();

        // 2. Decode incrémental (tokens suivants)
        for _ in 1..max_new {
            let last_id = *generated_ids.last().unwrap();
            if last_id == self.cfg.eos_token_id || last_id == 151643 {
                break;
            }
            let (logits, _) = self.forward_step(
                &[last_id],
                cur_pos,
                &mut k_caches,
                &mut v_caches,
                overrides,
                inspect_layer,
                scope,
                false,
                &mut Vec::new(),
                &mut kv_bytes_per_elem,
            );
            cur_pos += 1;
            let next_id = argmax(&logits) as u32;
            if next_id == self.cfg.eos_token_id || next_id == 151643 {
                break;
            }
            generated_ids.push(next_id);
        }

        let generated_text = self.tokenizer.decode(&generated_ids);
        ForwardRun {
            generated_text,
            decode_first,
            last_hidden,
            stages: captured_stages,
            kv_bytes_per_elem,
            elapsed: t0.elapsed(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_step(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        k_caches: &mut [Vec<f32>],
        v_caches: &mut [Vec<f32>],
        overrides: &HashMap<String, String>,
        inspect_layer: usize,
        scope: &str,
        capture: bool,
        captured: &mut Vec<CapturedStage>,
        out_kv_bytes: &mut f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let seq = token_ids.len();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let kv_dim = n_kv * hd;
        let group = n_heads / n_kv;
        let eps = self.cfg.rms_norm_eps;

        // Embedding lookup
        let mut hidden = vec![0.0f32; seq * h];
        for (t, &id) in token_ids.iter().enumerate() {
            let src_start = (id as usize) * h;
            if src_start + h <= self.embed_tokens.len() {
                hidden[t * h..(t + 1) * h]
                    .copy_from_slice(&self.embed_tokens[src_start..src_start + h]);
            }
        }

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            let apply_overrides = scope != "layer" || layer_idx == inspect_layer;
            let active_for = |stage_id: &str, default_b: &str| -> String {
                if apply_overrides {
                    overrides
                        .get(stage_id)
                        .cloned()
                        .unwrap_or_else(|| default_b.to_string())
                } else {
                    default_b.to_string()
                }
            };
            let should_cap = capture && layer_idx == inspect_layer;

            // --- 1. Norm pré-attention ---
            let norm1_brick = active_for("norm_pre_attn", "rms_norm");
            let norm1_out = if norm1_brick == "rms_norm" {
                rms_norm_weighted(&hidden, &lw.input_ln, seq, h, eps)
            } else {
                hidden.clone()
            };
            if should_cap {
                captured.push(CapturedStage {
                    id: "norm_pre_attn".into(),
                    label: format!("Norm 1 (couche {layer_idx})"),
                    slot_kind: SlotKind::Norm,
                    default_brick: "rms_norm".into(),
                    active_brick: norm1_brick.clone(),
                    treatment_summary: if norm1_brick == "rms_norm" {
                        format!("RMSNorm pondérée (input_layernorm, dim={h}, eps={eps:.0e}).")
                    } else {
                        "Ablation : normalisation pré-attention retirée.".into()
                    },
                    in_vec: last_row(&hidden, h),
                    in_shape: format!("[seq: {seq}, hidden: {h}]"),
                    out_vec: last_row(&norm1_out, h),
                    out_shape: format!("[seq: {seq}, hidden: {h}]"),
                });
            }

            // --- Projections Q, K, V (+ biais Qwen2.5) ---
            let mut q = matmul_nt(&norm1_out, &lw.q_w, seq, h, h);
            add_bias_inplace(&mut q, &lw.q_b, seq, h);
            let mut k = matmul_nt(&norm1_out, &lw.k_w, seq, kv_dim, h);
            add_bias_inplace(&mut k, &lw.k_b, seq, kv_dim);
            let mut v = matmul_nt(&norm1_out, &lw.v_w, seq, kv_dim, h);
            add_bias_inplace(&mut v, &lw.v_b, seq, kv_dim);

            // --- RoPE réel (theta = 1_000_000) ---
            apply_rope(&mut q, seq, n_heads, hd, start_pos, self.cfg.rope_theta);
            apply_rope(&mut k, seq, n_kv, hd, start_pos, self.cfg.rope_theta);

            // --- 2. Brique Cache K ---
            let k_before = if should_cap { last_row(&k, kv_dim) } else { Vec::new() };
            let cache_k_brick = active_for("cache_k", "fp32");
            let (k_bytes, k_desc) = self.apply_kv_compression(&mut k, seq * n_kv, hd, &cache_k_brick, "K");
            if should_cap {
                captured.push(CapturedStage {
                    id: "cache_k".into(),
                    label: format!("Cache K (couche {layer_idx})"),
                    slot_kind: SlotKind::CacheK,
                    default_brick: "fp32".into(),
                    active_brick: cache_k_brick,
                    treatment_summary: k_desc,
                    in_vec: k_before,
                    in_shape: format!("[seq: {seq}, kv_heads: {n_kv}, head_dim: {hd}]"),
                    out_vec: last_row(&k, kv_dim),
                    out_shape: format!("[seq: {seq}, kv_heads: {n_kv}, head_dim: {hd}]"),
                });
            }

            // --- 3. Brique Cache V ---
            let v_before = if should_cap { last_row(&v, kv_dim) } else { Vec::new() };
            let cache_v_brick = active_for("cache_v", "fp32");
            let (v_bytes, v_desc) = self.apply_kv_compression(&mut v, seq * n_kv, hd, &cache_v_brick, "V");
            if should_cap {
                *out_kv_bytes = (k_bytes + v_bytes) / 2.0;
                captured.push(CapturedStage {
                    id: "cache_v".into(),
                    label: format!("Cache V (couche {layer_idx})"),
                    slot_kind: SlotKind::CacheV,
                    default_brick: "fp32".into(),
                    active_brick: cache_v_brick,
                    treatment_summary: v_desc,
                    in_vec: v_before,
                    in_shape: format!("[seq: {seq}, kv_heads: {n_kv}, head_dim: {hd}]"),
                    out_vec: last_row(&v, kv_dim),
                    out_shape: format!("[seq: {seq}, kv_heads: {n_kv}, head_dim: {hd}]"),
                });
            }

            // Ajout au KV cache réel de la couche
            k_caches[layer_idx].extend_from_slice(&k);
            v_caches[layer_idx].extend_from_slice(&v);
            let total_k_len = k_caches[layer_idx].len() / kv_dim;

            // --- 4. Attention GQA + Masque (Full ou Sliding Window) + o_proj ---
            let attn_brick = active_for("attn_core", "full");
            let window_opt: Option<usize> = attn_brick
                .strip_prefix("sliding:")
                .and_then(|s| s.parse().ok());

            let scale = 1.0 / (hd as f32).sqrt();
            let mut attn_concat = vec![0.0f32; seq * h];
            let k_all = &k_caches[layer_idx];
            let v_all = &v_caches[layer_idx];

            for t in 0..seq {
                let abs_pos = start_pos + t;
                let min_k = match window_opt {
                    Some(w) if w > 0 => (abs_pos + 1).saturating_sub(w),
                    _ => 0,
                };
                let max_k = (abs_pos + 1).min(total_k_len);

                for head in 0..n_heads {
                    let kv_h = head / group;
                    let q_vec = &q[t * h + head * hd..t * h + (head + 1) * hd];

                    let len = max_k - min_k;
                    let mut scores = vec![0.0f32; len];
                    let mut max_s = f32::NEG_INFINITY;
                    for (idx, kp) in (min_k..max_k).enumerate() {
                        let k_vec = &k_all[kp * kv_dim + kv_h * hd..kp * kv_dim + (kv_h + 1) * hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_vec[d] * k_vec[d];
                        }
                        let s = dot * scale;
                        if s > max_s {
                            max_s = s;
                        }
                        scores[idx] = s;
                    }

                    let mut sum_e = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_e += *s;
                    }
                    let inv_sum = 1.0 / sum_e.max(1e-12);

                    let out_slice = &mut attn_concat[t * h + head * hd..t * h + (head + 1) * hd];
                    for (idx, kp) in (min_k..max_k).enumerate() {
                        let p = scores[idx] * inv_sum;
                        let v_vec = &v_all[kp * kv_dim + kv_h * hd..kp * kv_dim + (kv_h + 1) * hd];
                        for d in 0..hd {
                            out_slice[d] += p * v_vec[d];
                        }
                    }
                }
            }

            let attn_out = matmul_nt(&attn_concat, &lw.o_w, seq, h, h);
            if should_cap {
                captured.push(CapturedStage {
                    id: "attn_core".into(),
                    label: format!("Attention GQA 14/2 + o_proj (couche {layer_idx})"),
                    slot_kind: SlotKind::AttnMask,
                    default_brick: "full".into(),
                    active_brick: attn_brick.clone(),
                    treatment_summary: match window_opt {
                        Some(w) => format!("Attention causale à fenêtre glissante (w={w}) + Softmax + o_proj."),
                        None => "Attention causale complète (GQA 14 têtes Q / 2 têtes KV, head_dim=64) + o_proj.".into(),
                    },
                    in_vec: last_row(&norm1_out, h),
                    in_shape: format!("[seq: {seq}, hidden: {h}]"),
                    out_vec: last_row(&attn_out, h),
                    out_shape: format!("[seq: {seq}, hidden: {h}]"),
                });
            }

            // --- 5. Résiduel 1 ---
            let mut h1 = hidden.clone();
            for i in 0..h1.len() {
                h1[i] += attn_out[i];
            }
            if should_cap {
                captured.push(CapturedStage {
                    id: "res_1".into(),
                    label: format!("Résiduel 1 (couche {layer_idx})"),
                    slot_kind: SlotKind::Fixed,
                    default_brick: "fixed".into(),
                    active_brick: "fixed".into(),
                    treatment_summary: "hidden_1 = hidden_in + sortie_attention.".into(),
                    in_vec: last_row(&attn_out, h),
                    in_shape: format!("[seq: {seq}, hidden: {h}]"),
                    out_vec: last_row(&h1, h),
                    out_shape: format!("[seq: {seq}, hidden: {h}]"),
                });
            }

            // --- 6. Norm pré-FFN ---
            let norm2_brick = active_for("norm_pre_ffn", "rms_norm");
            let norm2_out = if norm2_brick == "rms_norm" {
                rms_norm_weighted(&h1, &lw.post_ln, seq, h, eps)
            } else {
                h1.clone()
            };
            if should_cap {
                captured.push(CapturedStage {
                    id: "norm_pre_ffn".into(),
                    label: format!("Norm 2 Pré-FFN (couche {layer_idx})"),
                    slot_kind: SlotKind::Norm,
                    default_brick: "rms_norm".into(),
                    active_brick: norm2_brick.clone(),
                    treatment_summary: if norm2_brick == "rms_norm" {
                        "RMSNorm pondérée (post_attention_layernorm).".into()
                    } else {
                        "Ablation : normalisation pré-FFN retirée.".into()
                    },
                    in_vec: last_row(&h1, h),
                    in_shape: format!("[seq: {seq}, hidden: {h}]"),
                    out_vec: last_row(&norm2_out, h),
                    out_shape: format!("[seq: {seq}, hidden: {h}]"),
                });
            }

            // --- 7. FFN SwiGLU réel ---
            let ffn_brick = active_for("ffn", "swiglu");
            let ffn_out = match ffn_brick.as_str() {
                "none" => vec![0.0f32; seq * h],
                "relu_mlp" => {
                    let mut gate = matmul_nt(&norm2_out, &lw.gate_w, seq, inter, h);
                    let up = matmul_nt(&norm2_out, &lw.up_w, seq, inter, h);
                    for i in 0..gate.len() {
                        gate[i] = gate[i].max(0.0) * up[i];
                    }
                    matmul_nt(&gate, &lw.down_w, seq, h, inter)
                }
                _ => {
                    let mut gate = matmul_nt(&norm2_out, &lw.gate_w, seq, inter, h);
                    let up = matmul_nt(&norm2_out, &lw.up_w, seq, inter, h);
                    for i in 0..gate.len() {
                        let g = gate[i];
                        let silu = g / (1.0 + (-g).exp());
                        gate[i] = silu * up[i];
                    }
                    matmul_nt(&gate, &lw.down_w, seq, h, inter)
                }
            };
            if should_cap {
                captured.push(CapturedStage {
                    id: "ffn".into(),
                    label: format!("FFN {h}→{inter}→{h} (couche {layer_idx})"),
                    slot_kind: SlotKind::Ffn,
                    default_brick: "swiglu".into(),
                    active_brick: ffn_brick.clone(),
                    treatment_summary: match ffn_brick.as_str() {
                        "none" => "Ablation : bloc FFN court-circuité (sortie = 0).".into(),
                        "relu_mlp" => format!("FFN ReLU : down_proj(ReLU(gate_proj(x)) * up_proj(x))."),
                        _ => format!("FFN SwiGLU réel : down_proj(SiLU(gate_proj(x)) * up_proj(x))."),
                    },
                    in_vec: last_row(&norm2_out, h),
                    in_shape: format!("[seq: {seq}, hidden: {h}]"),
                    out_vec: last_row(&ffn_out, h),
                    out_shape: format!("[seq: {seq}, hidden: {h}]"),
                });
            }

            // --- 8. Résiduel 2 ---
            let mut h2 = h1;
            for i in 0..h2.len() {
                h2[i] += ffn_out[i];
            }
            if should_cap {
                captured.push(CapturedStage {
                    id: "res_2".into(),
                    label: format!("Résiduel 2 (sortie couche {layer_idx})"),
                    slot_kind: SlotKind::Fixed,
                    default_brick: "fixed".into(),
                    active_brick: "fixed".into(),
                    treatment_summary: "hidden_out = hidden_1 + sortie_ffn.".into(),
                    in_vec: last_row(&ffn_out, h),
                    in_shape: format!("[seq: {seq}, hidden: {h}]"),
                    out_vec: last_row(&h2, h),
                    out_shape: format!("[seq: {seq}, hidden: {h}]"),
                });
            }

            hidden = h2;
        }

        // Norm finale + lm_head (weight-tied avec embed_tokens) sur le dernier token uniquement
        let last_h = last_row(&hidden, h);
        let normed_last = rms_norm_weighted(&last_h, &self.final_norm, 1, h, eps);
        let logits = matmul_nt(&normed_last, &self.embed_tokens, 1, self.cfg.vocab_size, h);
        (logits, normed_last)
    }

    fn apply_kv_compression(
        &self,
        buf: &mut [f32],
        n_vecs: usize,
        hd: usize,
        brick: &str,
        which: &str,
    ) -> (f32, String) {
        if let Some(b_str) = brick.strip_prefix("quant:") {
            let bits: u32 = b_str.parse().unwrap_or(4).clamp(2, 8);
            quant_inplace(buf, n_vecs, hd, bits);
            (
                (bits as f32) / 8.0,
                format!("Quantification symétrique naïve sur {which} ({bits} bits par tête, head_dim={hd})."),
            )
        } else if let Some(b_str) = brick.strip_prefix("turboquant:") {
            let bits: u32 = b_str.parse().unwrap_or(4).clamp(2, 8);
            // 1. Rotation orthogonale Hadamard 64x64 : buf @ H^T
            let mut rot = matmul_nt(buf, &self.hadamard_64, n_vecs, hd, hd);
            // 2. Quantification symétrique dans l'espace tourné
            quant_inplace(&mut rot, n_vecs, hd, bits);
            // 3. Rotation inverse (H est symétrique orthogonale)
            let back = matmul_nt(&rot, &self.hadamard_64, n_vecs, hd, hd);
            buf.copy_from_slice(&back);
            (
                (bits as f32) / 8.0,
                format!("TurboQuant réel sur {which} ({bits} bits) : rotation Hadamard 64×64 → quant → dérotation Hᵀ."),
            )
        } else {
            (4.0, format!("Cache {which} en FP32 natif (aucune compression)."))
        }
    }

    fn logits_to_decode(&self, prompt: &str, logits: &[f32]) -> DecodeSummary {
        let mut max_l = f32::NEG_INFINITY;
        for &l in logits {
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_e = 0.0f32;
        for &l in logits {
            sum_e += (l - max_l).exp();
        }
        let inv_sum = 1.0 / sum_e.max(1e-12);

        // Top-5 rapide en O(V)
        let mut top5: Vec<(usize, f32)> = Vec::with_capacity(6);
        for (id, &l) in logits.iter().enumerate() {
            if top5.len() < 5 || l > top5.last().unwrap().1 {
                top5.push((id, l));
                top5.sort_by(|a, b| b.1.total_cmp(&a.1));
                if top5.len() > 5 {
                    top5.pop();
                }
            }
        }

        let top5_probs: Vec<TokenProb> = top5
            .into_iter()
            .map(|(id, logit)| TokenProb {
                id,
                text: self.tokenizer.decode_token(id as u32),
                logit,
                prob: (logit - max_l).exp() * inv_sum,
            })
            .collect();

        let best = &top5_probs[0];
        DecodeSummary {
            emitted_token: best.text.clone(),
            emitted_id: best.id,
            emitted_prob: best.prob,
            completed_text: format!("{prompt}{}", best.text),
            top5: top5_probs,
        }
    }
}

fn quant_inplace(buf: &mut [f32], n_vecs: usize, hd: usize, bits: u32) {
    let qmax = ((1u32 << (bits - 1)) - 1) as f32;
    for v in 0..n_vecs {
        let slice = &mut buf[v * hd..(v + 1) * hd];
        let mut max_abs = 0.0f32;
        for &x in slice.iter() {
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = (max_abs + 1e-6) / qmax;
        let inv_scale = 1.0 / scale;
        for x in slice.iter_mut() {
            *x = (*x * inv_scale).round().clamp(-qmax, qmax) * scale;
        }
    }
}

fn rms_norm_weighted(x: &[f32], weight: &[f32], seq: usize, h: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * h];
    for t in 0..seq {
        let row = &x[t * h..(t + 1) * h];
        let dst = &mut out[t * h..(t + 1) * h];
        let mut sq = 0.0f32;
        for &v in row {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / (h as f32) + eps).sqrt();
        for d in 0..h {
            dst[d] = row[d] * inv_rms * weight[d];
        }
    }
    out
}

fn apply_rope(
    x: &mut [f32],
    seq: usize,
    n_heads: usize,
    hd: usize,
    start_pos: usize,
    theta: f32,
) {
    let half = hd / 2;
    for t in 0..seq {
        let pos = (start_pos + t) as f32;
        for head in 0..n_heads {
            let base = (t * n_heads + head) * hd;
            for j in 0..half {
                let freq = 1.0 / theta.powf((2 * j) as f32 / (hd as f32));
                let angle = pos * freq;
                let (s, c) = angle.sin_cos();
                let x0 = x[base + j];
                let x1 = x[base + j + half];
                x[base + j] = x0 * c - x1 * s;
                x[base + j + half] = x1 * c + x0 * s;
            }
        }
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i
}

fn last_row(x: &[f32], width: usize) -> Vec<f32> {
    let start = x.len().saturating_sub(width);
    x[start..].to_vec()
}

fn summary_from_slice(shape: &str, data: &[f32]) -> TensorSummary {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    for &v in data {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        sum += v;
    }
    let n = data.len();
    TensorSummary {
        shape: shape.to_string(),
        numel: n,
        min: if n > 0 { min } else { 0.0 },
        max: if n > 0 { max } else { 0.0 },
        mean: if n > 0 { sum / (n as f32) } else { 0.0 },
        sample: data.iter().take(8).copied().collect(),
    }
}

fn vec_diffs(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f32;
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_d {
            max_d = d;
        }
        sum_d += d;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let mean_d = sum_d / (a.len().max(1) as f32);
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    (max_d, mean_d, cos)
}
