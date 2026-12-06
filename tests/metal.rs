use glassbox_llm::brick::{
    hadamard_matrix, AttentionBlock, Brick, LayerCtx, TurboQuantVBrick,
};
use glassbox_llm::runtime::{max_abs_diff, Buffer};
use glassbox_llm::runtime_metal::{metal_device_name, MetalLabReport};
use glassbox_llm::schedule::ScheduledLabReport;
use glassbox_llm::server::handle_metal_run_json;
use glassbox_llm::shape::Shape;
use glassbox_llm::tensor::Builder;

#[test]
fn metal_gpu_executes_turboquant_attention_and_matches_cpu_and_oracle() {
    let gpu = metal_device_name().expect("Un GPU Metal Apple Silicon est attendu sur macOS");
    println!("GPU Metal détecté : {gpu}");

    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", 8)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", 4), ("head", 2), ("dim", 8)]);

    let q_buf = Buffer::new(
        q_shape.clone(),
        (0..q_shape.numel())
            .map(|i| ((i as f32) * 0.41 - 0.5).sin())
            .collect(),
    );
    let k_buf = Buffer::new(
        kv_shape.clone(),
        (0..kv_shape.numel())
            .map(|i| ((i as f32) * 0.29 + 0.3).cos())
            .collect(),
    );
    let mut v_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.67 - 0.2).sin() * 0.5)
        .collect();
    for idx in (0..v_data.len()).step_by(8) {
        v_data[idx] = 12.0;
    }
    let v_buf = Buffer::new(kv_shape.clone(), v_data);

    let b = Builder::new();
    let q = b.param("q", q_shape.clone());
    let k = b.param("k", kv_shape.clone());
    let v = b.param("v", kv_shape.clone());
    let brick = TurboQuantVBrick::new(4);
    let (aux, aux_bufs) = brick.prepare_aux(&b, &q_shape, &kv_shape);
    let block = AttentionBlock::new(
        brick,
        LayerCtx {
            layer_idx: 0,
            is_full: true,
        },
    );
    let out = block.forward(&b, &q, &k, &v, &aux);
    let graph = b.snapshot_graph();

    let mut inputs: Vec<&Buffer> = vec![&q_buf, &k_buf, &v_buf];
    for ab in &aux_bufs {
        inputs.push(ab);
    }

    let cpu_rep = ScheduledLabReport::run("cpu_tq4", graph.clone(), out.id, &inputs)
        .expect("CPU C OK");
    let gpu_rep = MetalLabReport::run(&graph, out.id, &inputs).expect("GPU Metal OK");

    let diff_gpu_cpu = max_abs_diff(&gpu_rep.output, &cpu_rep.output);
    println!(
        "GPU {} : compile={:.2?}, exec={:.2?}, |GPU-CPU|={:.3e}, |GPU-Oracle|={:.3e}",
        gpu_rep.device_name,
        gpu_rep.compile_time,
        gpu_rep.exec_time,
        diff_gpu_cpu,
        gpu_rep.max_abs_error
    );

    assert!(diff_gpu_cpu < 1e-4, "|GPU - CPU| trop grand : {diff_gpu_cpu}");
    assert!(
        gpu_rep.max_abs_error < 1e-4,
        "|GPU - Oracle| trop grand : {}",
        gpu_rep.max_abs_error
    );
    assert!(gpu_rep.msl_source.contains("kernel void kernel_0"));
    assert!(gpu_rep.msl_source.contains("thread_position_in_grid"));
    let _ = hadamard_matrix(8);
}

#[test]
fn server_metal_run_endpoint_works() {
    let json = handle_metal_run_json("blueprint=llama&slots=cache_v=turboquant:4");
    assert!(!json.contains(r#""error""#), "erreur metal_run : {json}");
    assert!(json.contains(r#""device""#));
    assert!(json.contains(r#""gpu_vs_cpu_diff""#));
}
