use std::collections::HashMap;
use glassbox_llm::qwen_engine::QwenModel;

fn main() -> Result<(), String> {
    let dir = std::env::var("TINYGRAD_QWEN_DIR")
        .unwrap_or_else(|_| "models/Qwen2.5-0.5B-Instruct".to_string());
    println!("Chargement de Qwen2.5-0.5B-Instruct depuis {dir}...");
    let model = QwenModel::load(dir)?;
    println!("Chargé en {:.2?} !", model.load_time);

    for prompt in [
        "La capitale de la France est",
        "2 + 2 =",
        "The capital of Japan is",
    ] {
        let mut ov = HashMap::new();
        ov.insert("cache_v".into(), "turboquant:4".into());
        let rep = model.compare_generation(prompt, &ov, 0, "all", 6)?;
        println!("--- Prompt : {prompt:?} ---");
        println!(
            "  A (FP32)         : {:?}  (1er tok: {:?} {:.1}%, {:.0} ms)",
            rep.baseline_generated,
            rep.baseline_decode.emitted_token,
            rep.baseline_decode.emitted_prob * 100.0,
            rep.baseline_ms
        );
        println!(
            "  B (TurboQuant4V) : {:?}  (1er tok: {:?} {:.1}%, {:.0} ms)",
            rep.candidate_generated,
            rep.candidate_decode.emitted_token,
            rep.candidate_decode.emitted_prob * 100.0,
            rep.candidate_ms
        );
    }
    Ok(())
}
