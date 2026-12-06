use glassbox_llm::brick::{CompareReport, LayerCtx, QuantVBrick};
use glassbox_llm::runtime::Buffer;
use glassbox_llm::shape::Shape;

fn main() -> Result<(), String> {
    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", 8)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", 4), ("head", 2), ("dim", 8)]);

    let q_buf = Buffer::new(
        q_shape.clone(),
        (0..q_shape.numel())
            .map(|i| ((i as f32) * 0.37 - 1.2).sin())
            .collect(),
    );
    let k_buf = Buffer::new(
        kv_shape.clone(),
        (0..kv_shape.numel())
            .map(|i| ((i as f32) * 0.53 + 0.4).cos())
            .collect(),
    );
    let v_buf = Buffer::new(
        kv_shape,
        (0..1 * 4 * 2 * 8)
            .map(|i| ((i as f32) * 0.71 - 0.8).sin() * 2.5)
            .collect(),
    );

    let ctx = LayerCtx {
        layer_idx: 0,
        is_full: true,
    };

    // Comparaison A/B : IdentityBrick (FP32) vs QuantVBrick (4 bits)
    let cmp4 = CompareReport::run_attention(QuantVBrick::new(4), ctx, &q_buf, &k_buf, &v_buf)?;
    println!("{}", cmp4.render_comparison());
    println!("{}", cmp4.candidate.render_summary());

    // Comparaison A/B : IdentityBrick (FP32) vs QuantVBrick (2 bits)
    let cmp2 = CompareReport::run_attention(QuantVBrick::new(2), ctx, &q_buf, &k_buf, &v_buf)?;
    println!("{}", cmp2.render_comparison());

    // Affiche un extrait du code C généré pour la brique 4 bits (dernier noyau : fusion déquant V + @ probs).
    println!("--- Dernier noyau C généré (QuantVBrick 4 bits : fusion déquantification V + attention) ---");
    if let Some(last) = cmp4.candidate.schedule.kernels.last() {
        let fn_c = glassbox_llm::render_c::CRenderer::render_function(
            &last.rewrite.graph,
            last.rewrite.root,
            &last.fn_name,
        );
        println!("{fn_c}");
    }

    Ok(())
}
