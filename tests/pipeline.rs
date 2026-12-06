use glassbox_llm::runtime::Buffer;
use glassbox_llm::shape::Shape;
use glassbox_llm::tensor::Builder;
use glassbox_llm::LabReport;

#[test]
fn shape_broadcast_by_axis_name() {
    let a = Shape::new([("batch", 2), ("in", 3)]);
    let b = Shape::new([("in", 3), ("out", 4)]);
    let merged = a.broadcast_with(&b).expect("broadcast valide");
    assert_eq!(merged, Shape::new([("batch", 2), ("in", 3), ("out", 4)]));
}

#[test]
fn shape_broadcast_rejects_incompatible_sizes() {
    let a = Shape::new([("k", 3)]);
    let b = Shape::new([("k", 5)]);
    assert!(a.broadcast_with(&b).is_err());
}

#[test]
fn linear_relu_end_to_end_matches_oracle_and_rewrites() {
    let b = Builder::new();
    let x = b.param("x", Shape::new([("batch", 2), ("in", 3)]));
    let w = b.param("w", Shape::new([("in", 3), ("out", 4)]));
    let bias = b.param("bias", Shape::new([("out", 4)]));

    let noisy = x
        .dot(&w, "in")
        .mul(&b.scalar(1.0).add(&b.scalar(0.0)))
        .add(&bias)
        .add(&b.scalar(0.0))
        .relu()
        .relu();

    let x_buf = Buffer::new(
        Shape::new([("batch", 2), ("in", 3)]),
        vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.0],
    );
    let w_buf = Buffer::new(
        Shape::new([("in", 3), ("out", 4)]),
        vec![1.0, 0.0, -1.0, 2.0, 0.5, 2.0, 1.0, -1.0, -1.0, 1.0, 0.5, 0.0],
    );
    let bias_buf = Buffer::new(Shape::new([("out", 4)]), vec![0.25, -1.0, 0.5, -2.0]);

    let report = LabReport::run("test_linear_relu", &b, &noisy, &[&x_buf, &w_buf, &bias_buf])
        .expect("pipeline OK");

    assert!(
        report.max_abs_error < 1e-5,
        "écart trop grand : {}",
        report.max_abs_error
    );
    assert!(
        report.rewrite.events.iter().any(|e| e.rule == "const_fold_add"),
        "const_fold_add aurait dû se déclencher"
    );
    assert!(
        report.rewrite.events.iter().any(|e| e.rule == "mul_one_rhs"),
        "mul_one_rhs aurait dû se déclencher"
    );
    assert!(
        report.rewrite.events.iter().any(|e| e.rule == "idem_relu"),
        "idem_relu aurait dû se déclencher"
    );
    // Vérifie que le code C contient les boucles nommées ZML.
    assert!(report.c_source.contains("i_batch"));
    assert!(report.c_source.contains("i_out"));
    assert!(report.c_source.contains("r_in"));
}

#[test]
fn fma_fusion_emits_fmaf_and_matches_oracle() {
    let b = Builder::new();
    let a = b.param("a", Shape::new([("row", 2), ("col", 3)]));
    let scale = b.param("scale", Shape::new([("col", 3)]));
    let shift = b.param("shift", Shape::new([("row", 2)]));
    let y = a.mul(&scale).add(&shift);

    let a_buf = Buffer::new(
        Shape::new([("row", 2), ("col", 3)]),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    let scale_buf = Buffer::new(Shape::new([("col", 3)]), vec![2.0, 0.5, -1.0]);
    let shift_buf = Buffer::new(Shape::new([("row", 2)]), vec![10.0, -10.0]);

    let report = LabReport::run("test_fma", &b, &y, &[&a_buf, &scale_buf, &shift_buf])
        .expect("pipeline OK");

    assert!(
        report.rewrite.events.iter().any(|e| e.rule == "fuse_mul_add"),
        "fuse_mul_add aurait dû se déclencher"
    );
    assert!(
        report.c_source.contains("fmaf("),
        "le code C doit contenir fmaf()"
    );
    assert!(report.max_abs_error < 1e-5);
    assert_eq!(report.output.data, vec![12.0, 11.0, 7.0, -2.0, -7.5, -16.0]);
}

#[test]
fn reduce_max_and_exp_match_oracle() {
    let b = Builder::new();
    let x = b.param("x", Shape::new([("batch", 2), ("feat", 3)]));
    let max_x = x.max_reduce("feat");
    let shifted = x.sub(&max_x).exp();

    let x_buf = Buffer::new(
        Shape::new([("batch", 2), ("feat", 3)]),
        vec![1.0, 3.0, 2.0, -1.0, 0.0, -2.0],
    );

    let report = LabReport::run("test_exp_shifted", &b, &shifted, &[&x_buf]).expect("pipeline OK");
    assert!(report.max_abs_error < 1e-5);
    assert!(report.c_source.contains("expf("));
    assert!(report.c_source.contains("FLT_MAX"));
}

#[test]
fn sub_self_and_double_neg_simplify_cleanly() {
    let b = Builder::new();
    let x = b.param("x", Shape::new([("n", 4)]));
    // (-(-x)) + (x - x) -> x
    let y = x.neg().neg().add(&x.sub(&x));

    let x_buf = Buffer::new(Shape::new([("n", 4)]), vec![3.0, -1.5, 0.0, 42.0]);
    let report = LabReport::run("test_identities", &b, &y, &[&x_buf]).expect("pipeline OK");

    assert!(report.rewrite.events.iter().any(|e| e.rule == "double_neg"));
    assert!(report.rewrite.events.iter().any(|e| e.rule == "sub_self"));
    assert!(report.rewrite.events.iter().any(|e| e.rule == "add_zero_rhs"));
    assert_eq!(report.output.data, vec![3.0, -1.5, 0.0, 42.0]);
}
