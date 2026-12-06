use std::collections::HashMap;

use glassbox_llm::blueprint::ModelBlueprint;
use glassbox_llm::layer::run_blueprint_compare;
use glassbox_llm::server::{handle_blueprints_json, handle_run_layer_json};

#[test]
fn all_three_blueprints_run_and_match_oracle() {
    for bp in ModelBlueprint::all_presets() {
        let overrides = HashMap::new();
        let rep = run_blueprint_compare(&bp, &overrides, "outliers_llm", 8, 4)
            .unwrap_or_else(|e| panic!("échec sur {}: {e}", bp.id));
        assert!(
            rep.candidate.max_abs_error < 1e-4,
            "oracle sur {}: {}",
            bp.id,
            rep.candidate.max_abs_error
        );
        assert_eq!(rep.stages.len(), bp.stages.len());
        assert_eq!(rep.global_max_diff, 0.0, "baseline vs baseline doit être 0");
    }
}

#[test]
fn llama_multi_slot_override_produces_stage_probes_and_local_diffs() {
    let bp = ModelBlueprint::llama();
    let mut overrides = HashMap::new();
    overrides.insert("cache_v".into(), "turboquant:4".into());
    overrides.insert("ffn".into(), "relu_mlp".into());

    let rep = run_blueprint_compare(&bp, &overrides, "outliers_llm", 8, 4).unwrap();
    assert!(rep.candidate.max_abs_error < 1e-4);

    // norm_pre_attn est avant cache_v -> son écart local doit être 0.
    let norm1 = rep.stages.iter().find(|s| s.id == "norm_pre_attn").unwrap();
    assert_eq!(norm1.local_mean_diff, 0.0);

    // cache_v est modifié -> son écart local doit être > 0 et is_modified = true.
    let cache_v = rep.stages.iter().find(|s| s.id == "cache_v").unwrap();
    assert!(cache_v.is_modified);
    assert!(cache_v.local_mean_diff > 1e-3);
    assert!(!cache_v.input.sample.is_empty());
    assert!(!cache_v.output.sample.is_empty());
}

#[test]
fn qwen38_deltanet_quant_override_works() {
    let bp = ModelBlueprint::qwen38_deltanet();
    let mut overrides = HashMap::new();
    overrides.insert("recurrent_state".into(), "deltanet_quant:4".into());

    let rep = run_blueprint_compare(&bp, &overrides, "outliers_llm", 8, 4).unwrap();
    assert!(rep.candidate.max_abs_error < 1e-4);
    let rec = rep.stages.iter().find(|s| s.id == "recurrent_state").unwrap();
    assert!(rec.is_modified);
    assert!(rec.local_mean_diff > 1e-4);
}

#[test]
fn hf_config_json_parser_detects_families() {
    let gemma_json = r#"{
        "model_type": "gemma4_text",
        "hidden_size": 2048,
        "num_hidden_layers": 35,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "sliding_window": 512,
        "rms_norm_eps": 1e-06
    }"#;
    let bp_gemma = ModelBlueprint::from_hf_config_json("google/gemma-4", gemma_json).unwrap();
    assert_eq!(bp_gemma.family, "gemma4");
    assert_eq!(bp_gemma.hf_meta.sliding_window, Some(512));
    assert!(bp_gemma.stages.iter().any(|s| s.id == "v_norm"));

    let qwen_json = r#"{
        "model_type": "qwen3_5",
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "layer_types": ["linear_attention", "full_attention"]
    }"#;
    let bp_qwen = ModelBlueprint::from_hf_config_json("Qwen/Qwen3.8-27B", qwen_json).unwrap();
    assert!(bp_qwen.hf_meta.has_deltanet);
    assert!(bp_qwen.stages.iter().any(|s| s.id == "recurrent_state"));
}

#[test]
fn server_run_layer_and_blueprints_json_are_well_formed() {
    let bps = handle_blueprints_json();
    assert!(bps.contains("gemma4") && bps.contains("qwen38_deltanet"));

    let json = handle_run_layer_json("blueprint=gemma4&slots=cache_v=turboquant:4&preset=outliers_llm&dim=8&k_pos=4");
    assert!(!json.contains(r#""error""#), "erreur : {json}");
    assert!(json.contains(r#""stages""#));
    assert!(json.contains(r#""c_code""#));
    assert!(json.contains(r#""verdict""#));
}

#[test]
fn safetensors_roundtrip_and_full_prompt_to_token_pipeline() {
    use glassbox_llm::layer::run_blueprint_compare_full;
    use glassbox_llm::safetensors::{f16_to_f32, write_safetensors_f32, SafetensorsFile};

    // Vérifie la conversion FP16 -> F32 (1.0 = 0x3C00, -2.0 = 0xC000, 0.5 = 0x3800)
    assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
    assert!((f16_to_f32(0xC000) - (-2.0)).abs() < 1e-6);
    assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);

    // Crée un fichier .safetensors temporaire avec des poids réels F32
    let tmp = std::env::temp_dir().join("glassbox_llm_test_weights.safetensors");
    let emb: Vec<f32> = (0..(32 * 8)).map(|i| ((i as f32) * 0.13).sin()).collect();
    let v_proj: Vec<f32> = (0..(64 * 8)).map(|i| ((i as f32) * 0.27).cos() * 1.5).collect();
    write_safetensors_f32(
        &tmp,
        &[
            ("model.embed_tokens.weight", &[32, 8], &emb),
            ("model.layers.0.self_attn.v_proj.weight", &[64, 8], &v_proj),
        ],
    )
    .expect("écriture safetensors OK");

    let sf = SafetensorsFile::open(&tmp).expect("lecture safetensors OK");
    assert_eq!(sf.tensors.len(), 2);
    let read_emb = sf.read_slice_f32("model.embed_tokens.weight", 16).unwrap();
    assert_eq!(read_emb.len(), 16);
    assert!((read_emb[5] - emb[5]).abs() < 1e-6);

    // Exécute la boucle complète Prompt -> Couche Llama + TurboQuantV(4) -> lm_head -> Token émis
    let bp = ModelBlueprint::llama();
    let mut overrides = HashMap::new();
    overrides.insert("cache_v".into(), "turboquant:4".into());

    let rep = run_blueprint_compare_full(
        &bp,
        &overrides,
        "outliers_llm",
        8,
        4,
        "La capitale de la France est",
        Some(tmp.to_str().unwrap()),
    )
    .expect("pipeline complet avec safetensors OK");

    assert!(rep.prompt_trace.weights_source.contains("safetensors:"));
    assert_eq!(rep.prompt_trace.tokens.len(), 6);
    assert_eq!(rep.baseline_decode.top5.len(), 5);
    assert_eq!(rep.candidate_decode.top5.len(), 5);
    assert!(rep.candidate_decode.emitted_prob > 0.0);
    assert!(rep.candidate.max_abs_error < 1e-4);

    let _ = std::fs::remove_file(&tmp);
}
