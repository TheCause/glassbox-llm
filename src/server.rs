use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::OnceLock;

use crate::blueprint::ModelBlueprint;
use crate::brick::{
    CompareReport, IdentityBrick, LayerCtx, QuantKVBrick, QuantVBrick, SlidingWindowBrick,
    TurboQuantVBrick,
};
use crate::layer::{
    run_blueprint_compare_full, DecodeSummary, LayerCompareReport, PromptTrace, StageProbe,
    TensorSummary,
};
use crate::qwen_engine::{QwenModel, RealCompareReport};
use crate::render_c::CRenderer;
use crate::render_metal::MetalRenderer;
use crate::runtime::{max_abs_diff, Buffer};
use crate::runtime_metal::{metal_device_name, MetalLabReport};
use crate::safetensors::SafetensorsFile;
use crate::schedule::{KernelInput, ScheduledLabReport};
use crate::shape::Shape;

const INDEX_HTML: &str = include_str!("../ui/index.html");
const DEFAULT_QWEN_DIR: &str = "models/Qwen2.5-0.5B-Instruct";

static QWEN_MODEL: OnceLock<Result<QwenModel, String>> = OnceLock::new();

fn get_qwen_model() -> Result<&'static QwenModel, String> {
    let res = QWEN_MODEL.get_or_init(|| {
        let dir = std::env::var("TINYGRAD_QWEN_DIR")
            .unwrap_or_else(|_| DEFAULT_QWEN_DIR.to_string());
        println!("Chargement de Qwen2.5-0.5B-Instruct depuis {dir} (1ère requête)...");
        let m = QwenModel::load(&dir);
        if let Ok(ref model) = m {
            println!("Qwen2.5-0.5B-Instruct prêt ({:.2?}).", model.load_time);
        }
        m
    });
    match res {
        Ok(m) => Ok(m),
        Err(e) => Err(e.clone()),
    }
}

/// Démarre le serveur HTTP local de l'établi visuel (zéro dépendance externe).
pub fn serve(addr: &str) -> Result<(), String> {
    let listener = TcpListener::bind(addr)
        .map_err(|e| format!("Impossible d'écouter sur {addr} : {e}"))?;
    println!("Établi glassbox-llm disponible sur http://{addr}");
    println!("Appuyez sur Ctrl+C pour arrêter.");

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                if let Err(e) = handle_connection(s) {
                    eprintln!("Erreur requête HTTP : {e}");
                }
            }
            Err(e) => eprintln!("Erreur accept TCP : {e}"),
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream) -> Result<(), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut request_line = String::new();
    reader
        .read_line(&mut request_line)
        .map_err(|e| e.to_string())?;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
    }
    let path = request_line.split_whitespace().nth(1).unwrap_or("/");

    if path == "/" || path.starts_with("/index.html") {
        write_http(&mut stream, 200, "text/html; charset=utf-8", INDEX_HTML)?;
        return Ok(());
    }

    if path == "/api/blueprints" {
        let json = handle_blueprints_json();
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if let Some(query) = path.strip_prefix("/api/hf_config?") {
        let json = handle_hf_config_json(query);
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if let Some(query) = path.strip_prefix("/api/safetensors?") {
        let json = handle_safetensors_info_json(query);
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if let Some(query) = path.strip_prefix("/api/run_real?") {
        let json = handle_run_real_json(query);
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if let Some(query) = path.strip_prefix("/api/metal_run?") {
        let json = handle_metal_run_json(query);
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if let Some(query) = path.strip_prefix("/api/run_layer?") {
        let json = handle_run_layer_json(query);
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if let Some(query) = path.strip_prefix("/api/compare?") {
        let json = handle_compare_json(query);
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    if path == "/api/compare" {
        let json = handle_compare_json("");
        write_http(&mut stream, 200, "application/json; charset=utf-8", &json)?;
        return Ok(());
    }

    write_http(
        &mut stream,
        404,
        "application/json; charset=utf-8",
        r#"{"error":"Route introuvable"}"#,
    )?;
    Ok(())
}

fn write_http(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> Result<(), String> {
    let reason = if status == 200 { "OK" } else { "Not Found" };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream
        .write_all(header.as_bytes())
        .map_err(|e| e.to_string())?;
    stream
        .write_all(body.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// Retourne la liste des blueprints intégrés et le catalogue des briques draggables.
pub fn handle_blueprints_json() -> String {
    let presets: Vec<String> = ModelBlueprint::all_presets()
        .iter()
        .map(serialize_blueprint)
        .collect();
    format!(r#"{{"presets":[{}]}}"#, presets.join(","))
}

/// Charge un `config.json` Hugging Face (chemin local ou ID `org/repo`) et renvoie son blueprint JSON.
pub fn handle_hf_config_json(query: &str) -> String {
    let params = parse_query(query);
    let source = params.get("source").map(String::as_str).unwrap_or("");
    match ModelBlueprint::load_from_hf_source(source) {
        Ok(bp) => format!(r#"{{"blueprint":{}}}"#, serialize_blueprint(&bp)),
        Err(msg) => format!(r#"{{"error":{}}}"#, json_str(&msg)),
    }
}

/// Inspecte un fichier `.safetensors` local (nombre de tenseurs + 20 premiers noms/dtypes/shapes).
pub fn handle_safetensors_info_json(query: &str) -> String {
    let params = parse_query(query);
    let path = params.get("path").map(String::as_str).unwrap_or("");
    match SafetensorsFile::open(path) {
        Ok(sf) => {
            let items: Vec<String> = sf
                .tensors
                .iter()
                .take(20)
                .map(|t| {
                    let sh: Vec<String> = t.shape.iter().map(|s| s.to_string()).collect();
                    format!(
                        r#"{{"name":{},"dtype":{},"shape":[{}]}}"#,
                        json_str(&t.name),
                        json_str(&t.dtype),
                        sh.join(",")
                    )
                })
                .collect();
            format!(
                r#"{{"path":{},"tensor_count":{},"sample":[{}]}}"#,
                json_str(&sf.path.display().to_string()),
                sf.tensors.len(),
                items.join(",")
            )
        }
        Err(msg) => format!(r#"{{"error":{}}}"#, json_str(&msg)),
    }
}

/// Exécute réellement le graphe `UOp` des briques actives sur le GPU Apple Silicon (Metal)
/// et compare bit-à-bit / float-à-float contre l'exécution CPU C.
pub fn handle_metal_run_json(query: &str) -> String {
    let params = parse_query(query);
    let bp_id = params.get("blueprint").map(String::as_str).unwrap_or("llama");
    let blueprint = if bp_id == "qwen25_real" {
        ModelBlueprint::llama()
    } else if let Some(source) = bp_id.strip_prefix("hf:") {
        match ModelBlueprint::load_from_hf_source(source) {
            Ok(bp) => bp,
            Err(e) => return format!(r#"{{"error":{}}}"#, json_str(&e)),
        }
    } else {
        ModelBlueprint::preset(bp_id).unwrap_or_else(ModelBlueprint::llama)
    };

    let mut overrides = HashMap::new();
    if let Some(slots_raw) = params.get("slots") {
        for entry in slots_raw.split(',') {
            if let Some((stage_id, brick_id)) = entry.split_once('=') {
                if !stage_id.is_empty() && !brick_id.is_empty() {
                    overrides.insert(stage_id.to_string(), brick_id.to_string());
                }
            }
        }
    }

    let cpu_rep = match run_blueprint_compare_full(
        &blueprint,
        &overrides,
        "outliers_llm",
        8,
        4,
        "La capitale de la France est",
        None,
    ) {
        Ok(r) => r,
        Err(e) => return format!(r#"{{"error":{}}}"#, json_str(&e)),
    };

    // Reconstruit les buffers d'entrée pour exécuter exactement le même graphe sur Metal.
    let (q_buf, k_buf, v_buf) = crate::layer::build_layer_inputs("outliers_llm", 8, 4);
    let mut aux_bufs = Vec::new();
    let has_tq = overrides.values().any(|v| v.starts_with("turboquant:"));
    if has_tq {
        let h_data = crate::brick::hadamard_matrix(8);
        aux_bufs.push(Buffer::new(Shape::new([("dim", 8), ("rot", 8)]), h_data.clone()));
        aux_bufs.push(Buffer::new(Shape::new([("rot", 8), ("dim", 8)]), h_data));
    }
    if let Some(w_str) = overrides.get("attn_core").and_then(|s| s.strip_prefix("sliding:")) {
        let w: usize = w_str.parse().unwrap_or(2).clamp(1, 4);
        let cutoff = 4usize.saturating_sub(w);
        let mut data = Vec::with_capacity(8);
        for _ in 0..2 {
            for k in 0..4 {
                data.push(if k < cutoff { -1e4 } else { 0.0 });
            }
        }
        aux_bufs.push(Buffer::new(Shape::new([("q_pos", 2), ("k_pos", 4)]), data));
    }
    let mut all_in: Vec<&Buffer> = vec![&q_buf, &k_buf, &v_buf];
    for ab in &aux_bufs {
        all_in.push(ab);
    }

    let cpu_same_inputs = match ScheduledLabReport::run(
        "cpu_ref",
        cpu_rep.candidate.raw_graph.clone(),
        cpu_rep.candidate.raw_root,
        &all_in,
    ) {
        Ok(r) => r,
        Err(e) => return format!(r#"{{"error":{}}}"#, json_str(&e)),
    };

    match MetalLabReport::run(&cpu_rep.candidate.raw_graph, cpu_rep.candidate.raw_root, &all_in) {
        Ok(mrep) => {
            let gpu_vs_cpu = max_abs_diff(&mrep.output, &cpu_same_inputs.output);
            format!(
                r#"{{"device":{},"kernels":{},"compile_ms":{:.2},"exec_us":{:.1},"oracle_error":{},"gpu_vs_cpu_diff":{}}}"#,
                json_str(&mrep.device_name),
                cpu_rep.candidate.schedule.kernels.len(),
                mrep.compile_time.as_secs_f64() * 1000.0,
                mrep.exec_time.as_secs_f64() * 1_000_000.0,
                mrep.max_abs_error,
                gpu_vs_cpu,
            )
        }
        Err(e) => format!(r#"{{"error":{}}}"#, json_str(&e)),
    }
}

/// Exécute une VRAIE inférence Qwen2.5-0.5B-Instruct (24 couches + tokenizer BPE + Accelerate)
/// et génère aussi le code C `glassbox-llm` correspondant aux briques actives.
pub fn handle_run_real_json(query: &str) -> String {
    let params = parse_query(query);
    let raw_prompt = params
        .get("prompt")
        .map(String::as_str)
        .unwrap_or("Quelle est la capitale de la France ?");
    let chat_mode = params.get("chat_mode").map(String::as_str).unwrap_or("1") != "0";
    let inspect_layer: usize = params
        .get("layer")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let scope = params.get("scope").map(String::as_str).unwrap_or("all");
    let max_tokens: usize = params
        .get("max_tokens")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
        .clamp(1, 16);

    let mut overrides = HashMap::new();
    if let Some(slots_raw) = params.get("slots") {
        for entry in slots_raw.split(',') {
            if let Some((stage_id, brick_id)) = entry.split_once('=') {
                if !stage_id.is_empty() && !brick_id.is_empty() {
                    overrides.insert(stage_id.to_string(), brick_id.to_string());
                }
            }
        }
    }

    let model = match get_qwen_model() {
        Ok(m) => m,
        Err(e) => return format!(r#"{{"error":{}}}"#, json_str(&e)),
    };

    let effective_prompt = if chat_mode {
        format!("<|im_start|>user\n{raw_prompt}<|im_end|>\n<|im_start|>assistant\n")
    } else {
        raw_prompt.to_string()
    };

    let real_rep = match model.compare_generation(
        &effective_prompt,
        &overrides,
        inspect_layer,
        scope,
        max_tokens,
    ) {
        Ok(r) => r,
        Err(e) => return format!(r#"{{"error":{}}}"#, json_str(&e)),
    };

    // Génère le code C glassbox-llm représentatif des briques actives (vue sous le capot).
    let codegen_rep = run_blueprint_compare_full(
        &ModelBlueprint::llama(),
        &overrides,
        "outliers_llm",
        8,
        4,
        raw_prompt,
        None,
    )
    .ok();

    serialize_real_report(&real_rep, raw_prompt, codegen_rep.as_ref())
}

fn serialize_real_report(
    rep: &RealCompareReport,
    display_prompt: &str,
    codegen: Option<&LayerCompareReport>,
) -> String {
    let stages_json: Vec<String> = rep.stages.iter().map(serialize_stage_probe).collect();
    let cand_codegen = match codegen {
        Some(cg) => serialize_scheduled_report(&cg.candidate, rep.candidate_kv_bytes),
        None => r#"{"uops_count":0,"ir_raw":"","kernels":[],"intermediate_bytes":0,"kv_bytes_per_elem":4.0,"compile_ms":0,"exec_us":0,"oracle_error":0,"c_source":"","output_values":[]}"#.to_string(),
    };
    let mut pt = rep.prompt_trace.clone();
    pt.prompt = display_prompt.to_string();

    format!(
        r#"{{"mode":"real","blueprint":{},"inspect_layer":{},"scope":{},"prompt_trace":{},"baseline_decode":{},"candidate_decode":{},"baseline_generated":{},"candidate_generated":{},"same_emitted_token":{},"verdict":{},"diff":{{"max_abs_diff":{},"mean_abs_diff":{},"cosine_similarity":{}}},"baseline_kv_bytes":{},"candidate_kv_bytes":{},"baseline_ms":{:.1},"candidate_ms":{:.1},"stages":[{}],"candidate":{}}}"#,
        serialize_blueprint(&rep.blueprint),
        rep.inspect_layer,
        json_str(&rep.scope),
        serialize_prompt_trace(&pt),
        serialize_decode_summary(&rep.baseline_decode),
        serialize_decode_summary(&rep.candidate_decode),
        json_str(&rep.baseline_generated),
        json_str(&rep.candidate_generated),
        rep.same_emitted_token,
        json_str(&rep.verdict),
        rep.global_max_diff,
        rep.global_mean_diff,
        rep.global_cosine,
        rep.baseline_kv_bytes,
        rep.candidate_kv_bytes,
        rep.baseline_ms,
        rep.candidate_ms,
        stages_json.join(","),
        cand_codegen,
    )
}

/// Exécute une couche complète à partir d'un blueprint (preset ou `hf:...`) et des slots modifiés.
pub fn handle_run_layer_json(query: &str) -> String {
    let params = parse_query(query);
    let bp_id = params.get("blueprint").map(String::as_str).unwrap_or("llama");
    let preset = params
        .get("preset")
        .map(String::as_str)
        .unwrap_or("outliers_llm");
    let prompt = params
        .get("prompt")
        .map(String::as_str)
        .unwrap_or("La capitale de la France est");
    let st_path = params
        .get("safetensors")
        .map(String::as_str)
        .filter(|s| !s.trim().is_empty());
    let dim: usize = match params
        .get("dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
    {
        4 => 4,
        16 => 16,
        _ => 8,
    };
    let k_pos: usize = params
        .get("k_pos")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .clamp(2, 12);

    let blueprint = if let Some(source) = bp_id.strip_prefix("hf:") {
        match ModelBlueprint::load_from_hf_source(source) {
            Ok(bp) => bp,
            Err(e) => return format!(r#"{{"error":{}}}"#, json_str(&e)),
        }
    } else {
        match ModelBlueprint::preset(bp_id) {
            Some(bp) => bp,
            None => {
                return format!(
                    r#"{{"error":{}}}"#,
                    json_str(&format!("Blueprint inconnu : {bp_id}"))
                )
            }
        }
    };

    let mut overrides = HashMap::new();
    if let Some(slots_raw) = params.get("slots") {
        for entry in slots_raw.split(',') {
            if let Some((stage_id, brick_id)) = entry.split_once('=') {
                if !stage_id.is_empty() && !brick_id.is_empty() {
                    overrides.insert(stage_id.to_string(), brick_id.to_string());
                }
            }
        }
    }

    match run_blueprint_compare_full(&blueprint, &overrides, preset, dim, k_pos, prompt, st_path) {
        Ok(rep) => serialize_layer_report(&rep),
        Err(msg) => format!(r#"{{"error":{}}}"#, json_str(&msg)),
    }
}

/// Ancienne route directe `AttentionBlock<Brick>` conservée pour compatibilité.
pub fn handle_compare_json(query: &str) -> String {
    let params = parse_query(query);
    let brick = params
        .get("brick")
        .map(String::as_str)
        .unwrap_or("turboquant_v");
    let bits: u32 = params
        .get("bits")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .clamp(2, 8);
    let k_bits: u32 = params
        .get("k_bits")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .clamp(2, 8);
    let dim: usize = match params
        .get("dim")
        .and_then(|v| v.parse().ok())
        .unwrap_or(8)
    {
        4 => 4,
        16 => 16,
        _ => 8,
    };
    let k_pos: usize = params
        .get("k_pos")
        .and_then(|v| v.parse().ok())
        .unwrap_or(4)
        .clamp(2, 16);
    let window: usize = params
        .get("window")
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .clamp(1, k_pos);
    let preset = params
        .get("preset")
        .map(String::as_str)
        .unwrap_or("outliers_llm");

    let (q, k, v) = build_preset_qkv(preset, dim, k_pos);
    let ctx = LayerCtx {
        layer_idx: 0,
        is_full: brick != "sliding_window",
    };

    let result = match brick {
        "identity" => CompareReport::run_attention(IdentityBrick, ctx, &q, &k, &v),
        "quant_v" => CompareReport::run_attention(QuantVBrick::new(bits), ctx, &q, &k, &v),
        "quant_kv" => CompareReport::run_attention(QuantKVBrick::new(k_bits, bits), ctx, &q, &k, &v),
        "turboquant_v" => CompareReport::run_attention(TurboQuantVBrick::new(bits), ctx, &q, &k, &v),
        "sliding_window" => {
            CompareReport::run_attention(SlidingWindowBrick::new(window), ctx, &q, &k, &v)
        }
        other => Err(format!("Brique inconnue : {other}")),
    };

    match result {
        Ok(cmp) => serialize_compare_report(&cmp, preset, dim, k_pos),
        Err(msg) => format!(r#"{{"error":{}}}"#, json_str(&msg)),
    }
}

fn build_preset_qkv(preset: &str, dim: usize, k_pos: usize) -> (Buffer, Buffer, Buffer) {
    let q_shape = Shape::new([("batch", 1), ("q_pos", 2), ("head", 2), ("dim", dim)]);
    let kv_shape = Shape::new([("batch", 1), ("k_pos", k_pos), ("head", 2), ("dim", dim)]);

    let q_data: Vec<f32> = (0..q_shape.numel())
        .map(|i| ((i as f32) * 0.41 - 0.5).sin())
        .collect();
    let k_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| ((i as f32) * 0.29 + 0.3).cos())
        .collect();

    let mut v_data: Vec<f32> = (0..kv_shape.numel())
        .map(|i| {
            ((i as f32) * 0.67 - 0.2).sin() * if preset == "outliers_llm" { 0.5 } else { 2.5 }
        })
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

fn parse_query(q: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(url_decode(k), url_decode(v));
        }
    }
    map
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex_str, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn serialize_blueprint(bp: &ModelBlueprint) -> String {
    let stages: Vec<String> = bp
        .stages
        .iter()
        .map(|s| {
            format!(
                r#"{{"id":{},"label":{},"slot_kind":{},"default_brick":{},"description":{}}}"#,
                json_str(&s.id),
                json_str(&s.label),
                json_str(s.slot_kind.as_str()),
                json_str(&s.default_brick),
                json_str(&s.description),
            )
        })
        .collect();

    let m = &bp.hf_meta;
    format!(
        r#"{{"id":{},"name":{},"family":{},"summary":{},"hf_meta":{{"source":{},"model_type":{},"hidden_size":{},"num_hidden_layers":{},"num_attention_heads":{},"num_key_value_heads":{},"sliding_window":{},"hidden_act":{},"rms_norm_eps":{},"has_deltanet":{}}},"stages":[{}]}}"#,
        json_str(&bp.id),
        json_str(&bp.name),
        json_str(&bp.family),
        json_str(&bp.summary),
        json_str(&m.source),
        json_str(&m.model_type),
        opt_usize_json(m.hidden_size),
        opt_usize_json(m.num_hidden_layers),
        opt_usize_json(m.num_attention_heads),
        opt_usize_json(m.num_key_value_heads),
        opt_usize_json(m.sliding_window),
        m.hidden_act
            .as_deref()
            .map(json_str)
            .unwrap_or_else(|| "null".into()),
        m.rms_norm_eps,
        m.has_deltanet,
        stages.join(","),
    )
}

fn serialize_layer_report(rep: &LayerCompareReport) -> String {
    let stages_json: Vec<String> = rep.stages.iter().map(serialize_stage_probe).collect();
    format!(
        r#"{{"blueprint":{},"preset":{},"dim":{},"k_pos":{},"prompt_trace":{},"baseline_decode":{},"candidate_decode":{},"same_emitted_token":{},"verdict":{},"diff":{{"max_abs_diff":{},"mean_abs_diff":{},"cosine_similarity":{}}},"baseline_kv_bytes":{},"candidate_kv_bytes":{},"stages":[{}],"baseline":{},"candidate":{}}}"#,
        serialize_blueprint(&rep.blueprint),
        json_str(&rep.preset),
        rep.dim,
        rep.k_pos,
        serialize_prompt_trace(&rep.prompt_trace),
        serialize_decode_summary(&rep.baseline_decode),
        serialize_decode_summary(&rep.candidate_decode),
        rep.same_emitted_token,
        json_str(&rep.verdict),
        rep.global_max_diff,
        rep.global_mean_diff,
        rep.global_cosine,
        rep.baseline_kv_bytes,
        rep.candidate_kv_bytes,
        stages_json.join(","),
        serialize_scheduled_report(&rep.baseline, rep.baseline_kv_bytes),
        serialize_scheduled_report(&rep.candidate, rep.candidate_kv_bytes),
    )
}

fn serialize_prompt_trace(pt: &PromptTrace) -> String {
    let toks: Vec<String> = pt
        .tokens
        .iter()
        .map(|t| format!(r#"{{"id":{},"text":{}}}"#, t.id, json_str(&t.text)))
        .collect();
    format!(
        r#"{{"prompt":{},"tokens":[{}],"weights_source":{}}}"#,
        json_str(&pt.prompt),
        toks.join(","),
        json_str(&pt.weights_source),
    )
}

fn serialize_decode_summary(d: &DecodeSummary) -> String {
    let top5: Vec<String> = d
        .top5
        .iter()
        .map(|tp| {
            format!(
                r#"{{"id":{},"text":{},"logit":{:.4},"prob":{:.5}}}"#,
                tp.id,
                json_str(&tp.text),
                tp.logit,
                tp.prob
            )
        })
        .collect();
    format!(
        r#"{{"emitted_token":{},"emitted_id":{},"emitted_prob":{:.5},"completed_text":{},"top5":[{}]}}"#,
        json_str(&d.emitted_token),
        d.emitted_id,
        d.emitted_prob,
        json_str(&d.completed_text),
        top5.join(","),
    )
}

fn serialize_stage_probe(p: &StageProbe) -> String {
    format!(
        r#"{{"id":{},"label":{},"slot_kind":{},"default_brick":{},"active_brick":{},"is_modified":{},"treatment_summary":{},"input":{},"output":{},"local_max_diff":{},"local_mean_diff":{},"local_cosine":{}}}"#,
        json_str(&p.id),
        json_str(&p.label),
        json_str(p.slot_kind.as_str()),
        json_str(&p.default_brick),
        json_str(&p.active_brick),
        p.is_modified,
        json_str(&p.treatment_summary),
        serialize_tensor_summary(&p.input),
        serialize_tensor_summary(&p.output),
        p.local_max_diff,
        p.local_mean_diff,
        p.local_cosine,
    )
}

fn serialize_tensor_summary(t: &TensorSummary) -> String {
    let sample: Vec<String> = t.sample.iter().map(|v| format!("{v:.4}")).collect();
    format!(
        r#"{{"shape":{},"numel":{},"min":{:.5},"max":{:.5},"mean":{:.5},"sample":[{}]}}"#,
        json_str(&t.shape),
        t.numel,
        t.min,
        t.max,
        t.mean,
        sample.join(","),
    )
}

fn serialize_compare_report(cmp: &CompareReport, preset: &str, dim: usize, k_pos: usize) -> String {
    format!(
        r#"{{"preset":{},"dim":{},"k_pos":{},"baseline_name":{},"candidate_name":{},"diff":{{"max_abs_diff":{},"mean_abs_diff":{},"cosine_similarity":{}}},"baseline":{},"candidate":{}}}"#,
        json_str(preset),
        dim,
        k_pos,
        json_str(&cmp.baseline_name),
        json_str(&cmp.candidate_name),
        cmp.max_abs_diff,
        cmp.mean_abs_diff,
        cmp.cosine_similarity,
        serialize_scheduled_report(&cmp.baseline, cmp.baseline_kv_bytes_per_elem),
        serialize_scheduled_report(&cmp.candidate, cmp.candidate_kv_bytes_per_elem),
    )
}

fn serialize_scheduled_report(rep: &ScheduledLabReport, kv_bytes_per_elem: f32) -> String {
    let uops_count = rep.raw_graph.toposort(rep.raw_root).len();
    let ir_raw = rep.raw_graph.dump(rep.raw_root);
    let kernels_json: Vec<String> = rep
        .schedule
        .kernels
        .iter()
        .map(|k| {
            let inputs: Vec<String> = k
                .inputs
                .iter()
                .map(|i| match i {
                    KernelInput::ExternalParam { name, .. } => json_str(name),
                    KernelInput::Intermediate { kernel_idx } => {
                        json_str(&format!("buf_k{kernel_idx}"))
                    }
                })
                .collect();
            let rewrites: Vec<String> = k
                .rewrite
                .events
                .iter()
                .map(|e| json_str(&e.to_string()))
                .collect();
            let c_code =
                CRenderer::render_function(&k.rewrite.graph, k.rewrite.root, &k.fn_name);
            let metal_code = MetalRenderer::render_function(
                &k.rewrite.graph,
                k.rewrite.root,
                &k.fn_name,
                k.inputs.len(),
            );
            format!(
                r#"{{"index":{},"fn_name":{},"inputs":[{}],"out_shape":{},"output_bytes":{},"rewrites":[{}],"c_code":{},"metal_code":{}}}"#,
                k.index,
                json_str(&k.fn_name),
                inputs.join(","),
                json_str(&k.out_shape.to_string()),
                k.output_bytes(),
                rewrites.join(","),
                json_str(&c_code),
                json_str(&metal_code),
            )
        })
        .collect();

    let vals: Vec<String> = rep
        .output
        .data
        .iter()
        .take(64)
        .map(|x| format!("{x:.6}"))
        .collect();

    let gpu_name = metal_device_name().unwrap_or_default();
    format!(
        r#"{{"uops_count":{},"ir_raw":{},"kernels":[{}],"intermediate_bytes":{},"kv_bytes_per_elem":{},"compile_ms":{:.3},"exec_us":{:.3},"oracle_error":{},"c_source":{},"metal_device":{},"output_values":[{}]}}"#,
        uops_count,
        json_str(&ir_raw),
        kernels_json.join(","),
        rep.schedule.intermediate_bytes(),
        kv_bytes_per_elem,
        rep.compile_time.as_secs_f64() * 1000.0,
        rep.exec_time.as_secs_f64() * 1_000_000.0,
        rep.max_abs_error,
        json_str(&rep.c_source),
        json_str(&gpu_name),
        vals.join(","),
    )
}

fn opt_usize_json(v: Option<usize>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
