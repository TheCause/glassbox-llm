use std::fs;
use std::path::Path;
use std::process::Command;

/// Famille d'emplacement dans une couche d'inférence (commande la compatibilité drag & drop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    Fixed,
    Norm,
    CacheK,
    CacheV,
    AttnMask,
    RecurrentState,
    Ffn,
}

impl SlotKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SlotKind::Fixed => "fixed",
            SlotKind::Norm => "norm",
            SlotKind::CacheK => "cache_k",
            SlotKind::CacheV => "cache_v",
            SlotKind::AttnMask => "attn_mask",
            SlotKind::RecurrentState => "recurrent_state",
            SlotKind::Ffn => "ffn",
        }
    }
}

/// Une étape déclarative dans la topologie d'un modèle.
#[derive(Debug, Clone)]
pub struct StageSpec {
    pub id: String,
    pub label: String,
    pub slot_kind: SlotKind,
    /// Identifiant de brique par défaut (ex. `"rms_norm"`, `"fp32"`, `"full"`, `"swiglu"`).
    pub default_brick: String,
    pub description: String,
}

/// Métadonnées extraites d'un `config.json` Hugging Face (ou d'un preset).
#[derive(Debug, Clone, Default)]
pub struct HfMeta {
    pub source: String,
    pub model_type: String,
    pub hidden_size: Option<usize>,
    pub num_hidden_layers: Option<usize>,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub sliding_window: Option<usize>,
    pub hidden_act: Option<String>,
    pub rms_norm_eps: f32,
    pub has_deltanet: bool,
}

/// Topologie déclarative d'une couche d'un modèle d'inférence.
#[derive(Debug, Clone)]
pub struct ModelBlueprint {
    pub id: String,
    pub name: String,
    pub family: String,
    pub summary: String,
    pub hf_meta: HfMeta,
    pub stages: Vec<StageSpec>,
}

impl ModelBlueprint {
    pub fn preset(id: &str) -> Option<Self> {
        match id {
            "llama" => Some(Self::llama()),
            "gemma4" => Some(Self::gemma4()),
            "qwen38_deltanet" => Some(Self::qwen38_deltanet()),
            _ => None,
        }
    }

    pub fn all_presets() -> Vec<Self> {
        vec![Self::llama(), Self::gemma4(), Self::qwen38_deltanet()]
    }

    pub fn llama() -> Self {
        Self {
            id: "llama".into(),
            name: "Llama / Mistral (Pre-Norm + Full Attention + SwiGLU)".into(),
            family: "llama".into(),
            summary: "Architecture Transformer classique : Pre-RMSNorm, attention complète avec cache K/V, résiduel, puis FFN SwiGLU.".into(),
            hf_meta: HfMeta {
                source: "preset:llama".into(),
                model_type: "llama".into(),
                hidden_size: Some(4096),
                num_hidden_layers: Some(32),
                num_attention_heads: Some(32),
                num_key_value_heads: Some(8),
                sliding_window: None,
                hidden_act: Some("silu".into()),
                rms_norm_eps: 1e-5,
                has_deltanet: false,
            },
            stages: vec![
                stage("norm_pre_attn", "Norm 1 (Pré-Attention)", SlotKind::Norm, "rms_norm", "Normalise l'entrée hidden avant le bloc d'attention."),
                stage("cache_k", "Cache K (Clés)", SlotKind::CacheK, "fp32", "Point de greffe post_k_rope : stockage / compression des clés K."),
                stage("cache_v", "Cache V (Valeurs)", SlotKind::CacheV, "fp32", "Point de greffe post_v_norm : stockage / compression des valeurs V (QuantV, TurboQuant)."),
                stage("attn_core", "Attention & Masque", SlotKind::AttnMask, "full", "Scores Q@K^T, masque éventuel, Softmax, puis mélange avec V."),
                stage("res_1", "Résiduel 1 (+ hidden)", SlotKind::Fixed, "fixed", "Ajoute la sortie d'attention au flux résiduel d'entrée."),
                stage("norm_pre_ffn", "Norm 2 (Pré-FFN)", SlotKind::Norm, "rms_norm", "Normalise le flux avant le réseau feed-forward."),
                stage("ffn", "FFN / MLP", SlotKind::Ffn, "swiglu", "Transformation non-linéaire canal par canal (SwiGLU / ReLU MLP)."),
                stage("res_2", "Résiduel 2 (Sortie couche)", SlotKind::Fixed, "fixed", "Ajoute la sortie FFN au flux résiduel -> sortie de la couche."),
            ],
        }
    }

    pub fn gemma4() -> Self {
        Self {
            id: "gemma4".into(),
            name: "Gemma 4 (Pre/Post-Norm + V-Norm + Sliding Window)".into(),
            family: "gemma4".into(),
            summary: "Couche locale façon Gemma 4 : 4 normalisations (pre + post), normalisation de V, attention à fenêtre glissante, et MLP.".into(),
            hf_meta: HfMeta {
                source: "preset:gemma4".into(),
                model_type: "gemma4".into(),
                hidden_size: Some(2048),
                num_hidden_layers: Some(35),
                num_attention_heads: Some(8),
                num_key_value_heads: Some(4),
                sliding_window: Some(512),
                hidden_act: Some("gelu_pytorch_tanh".into()),
                rms_norm_eps: 1e-6,
                has_deltanet: false,
            },
            stages: vec![
                stage("norm_pre_attn", "Norm Pré-Attention", SlotKind::Norm, "rms_norm", "Normalisation d'entrée (input_layernorm)."),
                stage("v_norm", "V-Norm (Gemma 4)", SlotKind::Norm, "rms_norm", "Normalisation RMS sur V sans poids (spécifique Gemma 4)."),
                stage("cache_k", "Cache K", SlotKind::CacheK, "fp32", "Point de greffe sur les clés K."),
                stage("cache_v", "Cache V (point E1/E2)", SlotKind::CacheV, "fp32", "Point de greffe post_v_norm où TurboQuantVBrick se branche."),
                stage("attn_core", "Attention (Fenêtre glissante)", SlotKind::AttnMask, "sliding:2", "Masque fenêtre glissante (sliding_window) + Softmax + @ V."),
                stage("norm_post_attn", "Norm Post-Attention", SlotKind::Norm, "rms_norm", "post_attention_layernorm avant le résiduel 1."),
                stage("res_1", "Résiduel 1", SlotKind::Fixed, "fixed", "Addition avec l'entrée de couche."),
                stage("norm_pre_ffn", "Norm Pré-FFN", SlotKind::Norm, "rms_norm", "pre_feedforward_layernorm."),
                stage("ffn", "FFN / MLP", SlotKind::Ffn, "swiglu", "Bloc feed-forward (GeGLU/SwiGLU ou ReLU MLP)."),
                stage("norm_post_ffn", "Norm Post-FFN", SlotKind::Norm, "rms_norm", "post_feedforward_layernorm avant le résiduel 2."),
                stage("res_2", "Résiduel 2 (Sortie)", SlotKind::Fixed, "fixed", "Sortie finale de la couche."),
            ],
        }
    }

    pub fn qwen38_deltanet() -> Self {
        Self {
            id: "qwen38_deltanet".into(),
            name: "Qwen 3.8 — Couche Hybride Gated DeltaNet (État récurrent)".into(),
            family: "qwen3_5".into(),
            summary: "Couche récurrente (48/64 couches sur Qwen 3.8) : pas de KV cache qui grandit avec le contexte, mais un état matriciel fixe S mis à jour par k^T·v.".into(),
            hf_meta: HfMeta {
                source: "preset:qwen38_deltanet".into(),
                model_type: "qwen3_5".into(),
                hidden_size: Some(5120),
                num_hidden_layers: Some(64),
                num_attention_heads: Some(24),
                num_key_value_heads: Some(4),
                sliding_window: None,
                hidden_act: Some("silu".into()),
                rms_norm_eps: 1e-6,
                has_deltanet: true,
            },
            stages: vec![
                stage("norm_pre_attn", "Norm 1 (Pré-DeltaNet)", SlotKind::Norm, "rms_norm", "Normalisation d'entrée avant la récurrence."),
                stage("recurrent_state", "État récurrent DeltaNet (S)", SlotKind::RecurrentState, "deltanet_fp32", "Agrège les clés/valeurs dans un état fixe S (taille constante) — testable en FP32 ou état quantifié."),
                stage("res_1", "Résiduel 1", SlotKind::Fixed, "fixed", "Ajoute la sortie de la récurrence DeltaNet au flux résiduel."),
                stage("norm_pre_ffn", "Norm 2 (Pré-FFN)", SlotKind::Norm, "rms_norm", "Normalisation avant FFN."),
                stage("ffn", "FFN SwiGLU", SlotKind::Ffn, "swiglu", "Bloc feed-forward SwiGLU."),
                stage("res_2", "Résiduel 2 (Sortie)", SlotKind::Fixed, "fixed", "Sortie finale de la couche DeltaNet."),
            ],
        }
    }

    /// Charge un `config.json` depuis un chemin local OU un identifiant Hugging Face (`org/repo`).
    pub fn load_from_hf_source(source: &str) -> Result<Self, String> {
        let trimmed = source.trim();
        if trimmed.is_empty() {
            return Err("Source vide : indiquez un chemin vers config.json ou un repo HF (ex. Qwen/Qwen2.5-0.5B).".into());
        }

        let json_text = if Path::new(trimmed).exists() {
            let p = Path::new(trimmed);
            let file_path = if p.is_dir() { p.join("config.json") } else { p.to_path_buf() };
            fs::read_to_string(&file_path)
                .map_err(|e| format!("Lecture impossible de {} : {e}", file_path.display()))?
        } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            fetch_url(trimmed)?
        } else if trimmed.contains('/') {
            let url = format!("https://huggingface.co/{trimmed}/resolve/main/config.json");
            fetch_url(&url)?
        } else {
            return Err(format!(
                "Chemin local introuvable et format HF invalide ('{trimmed}'). Attendu : /chemin/config.json ou org/repo."
            ));
        };

        Self::from_hf_config_json(trimmed, &json_text)
    }

    /// Construit un `ModelBlueprint` à partir du contenu brut d'un `config.json` Hugging Face.
    /// Si le modèle est multimodal (`text_config` présent), lit en priorité la section `text_config`.
    pub fn from_hf_config_json(source: &str, json: &str) -> Result<Self, String> {
        let scope = extract_json_object_slice(json, "text_config").unwrap_or(json);
        let model_type = extract_json_str(scope, "model_type")
            .or_else(|| extract_json_str(json, "model_type"))
            .unwrap_or_else(|| "unknown".to_string());
        let hidden_size = extract_json_usize(scope, "hidden_size");
        let num_hidden_layers = extract_json_usize(scope, "num_hidden_layers");
        let num_attention_heads = extract_json_usize(scope, "num_attention_heads");
        let num_key_value_heads = extract_json_usize(scope, "num_key_value_heads");
        let sliding_window = extract_json_usize(scope, "sliding_window");
        let hidden_act = extract_json_str(scope, "hidden_act")
            .or_else(|| extract_json_str(scope, "hidden_activation"));
        let rms_norm_eps = extract_json_f32(scope, "rms_norm_eps").unwrap_or(1e-6);
        let has_deltanet = scope.contains("linear_attention")
            || scope.contains("deltanet")
            || model_type.contains("qwen3_5")
            || model_type.contains("qwen3_next");

        let mut base = if model_type.contains("gemma") {
            Self::gemma4()
        } else if has_deltanet {
            Self::qwen38_deltanet()
        } else {
            Self::llama()
        };

        base.id = format!("hf:{}", source);
        base.name = format!(
            "HF · {} (model_type={})",
            short_source_name(source),
            model_type
        );
        base.summary = format!(
            "Blueprint généré depuis config.json ({model_type}) : hidden={}, couches={}, têtes Q/KV={}/{}{}.",
            hidden_size.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            num_hidden_layers.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            num_attention_heads.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            num_key_value_heads.map(|v| v.to_string()).unwrap_or_else(|| "?".into()),
            sliding_window.map(|w| format!(", sliding_window={w}")).unwrap_or_default(),
        );
        base.hf_meta = HfMeta {
            source: source.to_string(),
            model_type,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            sliding_window,
            hidden_act,
            rms_norm_eps,
            has_deltanet,
        };

        // Si le config.json a un sliding_window mais qu'on est parti sur Llama, active sliding par défaut.
        if sliding_window.is_some() {
            for s in &mut base.stages {
                if s.slot_kind == SlotKind::AttnMask {
                    s.default_brick = "sliding:2".into();
                }
            }
        }

        Ok(base)
    }
}

fn stage(
    id: &str,
    label: &str,
    slot_kind: SlotKind,
    default_brick: &str,
    description: &str,
) -> StageSpec {
    StageSpec {
        id: id.into(),
        label: label.into(),
        slot_kind,
        default_brick: default_brick.into(),
        description: description.into(),
    }
}

fn short_source_name(source: &str) -> String {
    let p = Path::new(source);
    if p.file_name().and_then(|s| s.to_str()) == Some("config.json") {
        if let Some(parent) = p.parent().and_then(|x| x.file_name()).and_then(|s| s.to_str()) {
            return parent.to_string();
        }
    }
    source.to_string()
}

fn fetch_url(url: &str) -> Result<String, String> {
    let output = Command::new("curl")
        .arg("-fsSL")
        .arg("--max-time")
        .arg("10")
        .arg(url)
        .output()
        .map_err(|e| format!("Impossible d'exécuter curl : {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("Téléchargement échoué ({url}) : {stderr}"));
    }
    String::from_utf8(output.stdout).map_err(|e| format!("UTF-8 invalide : {e}"))
}

// --- Extracteurs JSON légers (sans dépendance Cargo externe) ---

fn find_key_value_start(json: &str, key: &str) -> Option<usize> {
    let pattern = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&pattern) {
        let after_key = search_from + rel + pattern.len();
        let rest = &json[after_key..];
        let trimmed = rest.trim_start();
        if let Some(after_colon) = trimmed.strip_prefix(':') {
            let offset = rest.len() - after_colon.len();
            let val_start = after_key + offset;
            let ws = json[val_start..].len() - json[val_start..].trim_start().len();
            return Some(val_start + ws);
        }
        search_from = after_key;
    }
    None
}

fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let start = find_key_value_start(json, key)?;
    let rest = &json[start..];
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        } else if c == '"' {
            return Some(out);
        } else {
            out.push(c);
        }
    }
    None
}

fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    let start = find_key_value_start(json, key)?;
    let rest = &json[start..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

fn extract_json_f32(json: &str, key: &str) -> Option<f32> {
    let start = find_key_value_start(json, key)?;
    let rest = &json[start..];
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'))
        .collect();
    if token.is_empty() {
        None
    } else {
        token.parse().ok()
    }
}

fn extract_json_object_slice<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let start = find_key_value_start(json, key)?;
    let bytes = json.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&json[start..=start + i]);
                }
            }
            _ => {}
        }
    }
    None
}
