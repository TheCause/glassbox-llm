use glassbox_llm::brick::{
    build_attention_graph, hadamard_matrix, CompareReport, IdentityBrick, LayerCtx, QuantKVBrick,
    QuantVBrick, SlidingWindowBrick, TurboQuantVBrick,
};
use glassbox_llm::runtime::Buffer;
use glassbox_llm::schedule::{Schedule, ScheduledLabReport};
use glassbox_llm::shape::Shape;
use glassbox_llm::tensor::Builder;

fn sample_qkv() -> (Buffer, Buffer, Buffer) {
    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", 4)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", 3), ("head", 2), ("dim", 4)]);

    let q_data: Vec<f32> = (0..q_shape.numel())
        .map(|i| ((i as f32) * 0.37 - 1.2).sin())
        .collect();
    let k_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.53 + 0.4).cos())
        .collect();
    let v_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.71 - 0.8).sin() * 2.5)
        .collect();

    (
        Buffer::new(q_shape, q_data),
        Buffer::new(kv_shape.clone(), k_data),
        Buffer::new(kv_shape, v_data),
    )
}

#[test]
fn softmax_multi_kernel_matches_oracle_and_sums_to_one() {
    let b = Builder::new();
    let x = b.param("x", Shape::new([("batch", 2), ("k_pos", 4)]));
    let sm = x.softmax("k_pos");

    let x_buf = Buffer::new(
        Shape::new([("batch", 2), ("k_pos", 4)]),
        vec![1.0, 2.0, 3.0, 4.0, -2.0, 0.0, 5.0, 1.0],
    );

    let report = ScheduledLabReport::run("softmax", b.snapshot_graph(), sm.id, &[&x_buf])
        .expect("softmax multi-noyaux OK");

    assert_eq!(report.schedule.kernels.len(), 3, "max -> sum -> div = 3 noyaux");
    assert!(report.max_abs_error < 1e-5, "écart : {}", report.max_abs_error);

    let row0: f32 = report.output.data[0..4].iter().sum();
    let row1: f32 = report.output.data[4..8].iter().sum();
    assert!((row0 - 1.0).abs() < 1e-5);
    assert!((row1 - 1.0).abs() < 1e-5);
}

/// Gate E1 (non-régression structurelle) :
/// `AttentionBlock<IdentityBrick>` doit produire exactement le MÊME graphe IR UOp
/// et le MÊME code C byte-à-byte qu'une attention écrite sans aucune brique.
#[test]
fn gate_e1_identity_brick_is_byte_identical_to_raw_attention() {
    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", 4)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", 3), ("head", 2), ("dim", 4)]);

    // 1. Attention écrite en direct sans brique
    let b_raw = Builder::new();
    let q = b_raw.param("q", q_shape.clone());
    let k = b_raw.param("k", kv_shape.clone());
    let v = b_raw.param("v", kv_shape.clone());
    let scale = 1.0 / (4.0f32).sqrt();
    let scores = q.dot(&k, "dim").mul(&b_raw.scalar(scale));
    let out_raw = scores.softmax("k_pos").dot(&v, "k_pos");
    let raw_graph = b_raw.snapshot_graph();
    let raw_sched = Schedule::build(&raw_graph, out_raw.id);

    // 2. Attention via AttentionBlock<IdentityBrick>
    let ctx = LayerCtx {
        layer_idx: 0,
        is_full: true,
    };
    let (brick_graph, brick_root) =
        build_attention_graph(IdentityBrick, ctx, q_shape, kv_shape.clone(), kv_shape);
    let brick_sched = Schedule::build(&brick_graph, brick_root);

    assert_eq!(
        raw_graph.dump(out_raw.id),
        brick_graph.dump(brick_root),
        "Gate E1 : l'IR UOp doit être strictement identique"
    );
    assert_eq!(
        raw_sched.render_c(),
        brick_sched.render_c(),
        "Gate E1 : le code C multi-noyaux doit être identique byte-à-byte"
    );
}

/// Gate E2 / Non-vacuité :
/// `QuantVBrick` s'exécute sans copier le moteur, colle à son oracle propre,
/// et sa distorsion vs baseline diminue de manière monotone avec le nombre de bits.
#[test]
fn gate_e2_quant_v_brick_non_vacuity_and_bit_monotonicity() {
    let (q, k, v) = sample_qkv();
    let ctx = LayerCtx {
        layer_idx: 0,
        is_full: true,
    };

    let cmp_8 = CompareReport::run_attention(QuantVBrick::new(8), ctx, &q, &k, &v).unwrap();
    let cmp_4 = CompareReport::run_attention(QuantVBrick::new(4), ctx, &q, &k, &v).unwrap();
    let cmp_2 = CompareReport::run_attention(QuantVBrick::new(2), ctx, &q, &k, &v).unwrap();

    // Chaque exécution C colle à son propre oracle interprété.
    assert!(cmp_8.baseline.max_abs_error < 1e-5);
    assert!(cmp_8.candidate.max_abs_error < 1e-5);
    assert!(cmp_4.candidate.max_abs_error < 1e-5);
    assert!(cmp_2.candidate.max_abs_error < 1e-5);

    // Non-vacuité : la quantification 4 bits modifie bien la sortie.
    assert!(cmp_4.max_abs_diff > 1e-3);

    // Monotonie : 8 bits < 4 bits < 2 bits en erreur moyenne.
    assert!(
        cmp_8.mean_abs_diff < cmp_4.mean_abs_diff && cmp_4.mean_abs_diff < cmp_2.mean_abs_diff,
        "erreurs attendues croissantes : 8b={}, 4b={}, 2b={}",
        cmp_8.mean_abs_diff,
        cmp_4.mean_abs_diff,
        cmp_2.mean_abs_diff
    );
    assert!(cmp_8.cosine_similarity > 0.999);
}

#[test]
fn hadamard_is_orthogonal() {
    let n = 8;
    let h = hadamard_matrix(n);
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0f32;
            for k in 0..n {
                dot += h[i * n + k] * h[j * n + k];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() < 1e-5, "H*H^T[{i},{j}] = {dot}");
        }
    }
}

#[test]
fn turboquant_beats_naive_quant_on_llm_outliers() {
    // Dim = 8 (puissance de 2 pour Hadamard), avec un outlier 12x sur le canal 0 de V.
    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", 8)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", 4), ("head", 2), ("dim", 8)]);

    let q_data: Vec<f32> = (0..q_shape.numel())
        .map(|i| ((i as f32) * 0.41 - 0.5).sin())
        .collect();
    let k_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.29 + 0.3).cos())
        .collect();
    let mut v_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.67 - 0.2).sin() * 0.5)
        .collect();
    // Injecte un outlier fort sur le canal dim=0 de chaque vecteur V.
    for idx in (0..v_data.len()).step_by(8) {
        v_data[idx] = 12.0;
    }

    let q = Buffer::new(q_shape, q_data);
    let k = Buffer::new(kv_shape.clone(), k_data);
    let v = Buffer::new(kv_shape, v_data);
    let ctx = LayerCtx {
        layer_idx: 0,
        is_full: true,
    };

    let naive = CompareReport::run_attention(QuantVBrick::new(4), ctx, &q, &k, &v).unwrap();
    let turbo = CompareReport::run_attention(TurboQuantVBrick::new(4), ctx, &q, &k, &v).unwrap();

    assert!(turbo.candidate.max_abs_error < 1e-4, "oracle TurboQuant : {}", turbo.candidate.max_abs_error);
    assert!(
        turbo.mean_abs_diff < naive.mean_abs_diff,
        "Sur outliers, TurboQuant ({}) doit battre QuantV naïf ({})",
        turbo.mean_abs_diff,
        naive.mean_abs_diff
    );
}

#[test]
fn quant_kv_and_sliding_window_bricks_match_oracles() {
    let (q, k, v) = sample_qkv();
    let ctx = LayerCtx {
        layer_idx: 0,
        is_full: false,
    };

    let cmp_kv = CompareReport::run_attention(QuantKVBrick::new(4, 4), ctx, &q, &k, &v).unwrap();
    assert!(cmp_kv.candidate.max_abs_error < 1e-5);
    assert!(cmp_kv.max_abs_diff > 1e-3);

    let cmp_sw = CompareReport::run_attention(SlidingWindowBrick::new(1), ctx, &q, &k, &v).unwrap();
    assert!(cmp_sw.candidate.max_abs_error < 1e-5);
    assert!(cmp_sw.max_abs_diff > 1e-3);
}

#[test]
fn server_api_compare_json_works_for_all_bricks_and_rejects_unknown() {
    for brick in ["identity", "quant_v", "quant_kv", "turboquant_v", "sliding_window"] {
        let q = format!("brick={brick}&bits=4&k_bits=4&window=2&preset=outliers_llm&dim=8&k_pos=4");
        let json = glassbox_llm::server::handle_compare_json(&q);
        assert!(!json.contains(r#""error""#), "erreur inattendue sur {brick}: {json}");
        assert!(json.contains(r#""cosine_similarity""#));
        assert!(json.contains(r#""c_source""#));
    }
    let bad = glassbox_llm::server::handle_compare_json("brick=does_not_exist");
    assert!(bad.contains(r#""error""#));
}
