# glassbox-llm

Laboratoire transparent de compilation de tenseurs et d'inférence LLM en **Rust pur** (**zéro dépendance Cargo externe**), conçu comme un crossover entre :
- **ZML** (surface : tenseurs à axes nommés, états explicites) ;
- **[`gemma4-zml-probe`](https://github.com/TheCause/gemma4-zml-probe)** (mon laboratoire précédent basé sur ZML, d'où vient le socle modulaire `EngineModel<B: Brick>` avec `IdentityBrick` comme oracle de non-régression byte-à-byte) ;
- **tinygrad** (cœur : IR `UOp` en DAG interné, `PatternMatcher`, scheduler multi-noyaux, générateurs de code **C (CPU)** et **Metal Shading Language (GPU Apple Silicon)**).

## Ce que contient le dépôt

- **Compilateur transparent (6 étages inspectables)** : `src/shape.rs`, `src/uop.rs`, `src/tensor.rs`, `src/rewrite.rs`, `src/schedule.rs`, `src/render_c.rs`, `src/render_metal.rs`.
- **Exécution native CPU & GPU Metal** : `src/runtime.rs` (`cc -shared -O2` + `dlopen`), `src/runtime_metal.rs` + `src/metal_bridge.m` (exécution réelle sur GPU Apple Silicon).
- **Architectures multi-modèles & briques modulaires** : `src/brick.rs`, `src/blueprint.rs`, `src/layer.rs` — import direct de `config.json` Hugging Face et briques interchangeables sur chaque étape du pipeline (normalisation `RMSNorm` / identité, attention `Full` / `SlidingWindow`, cache K/V `QuantV` / `QuantKV` / `TurboQuant` avec matrice orthogonale de Hadamard, état récurrent `DeltaNet`, FFN `SwiGLU` / `ReLU` / identité, plus `IdentityBrick`).
- **Inférence réelle Qwen2.5-0.5B-Instruct** : `src/safetensors.rs` (lecteur natif F32/F16/BF16), `src/tokenizer.rs` (BPE ByteLevel), `src/qwen_engine.rs` (24 couches complètes + Apple Accelerate `cblas_sgemm`).
- **Établi visuel local (IHM drag & drop)** : `src/server.rs` + `ui/index.html` — comparer A (baseline) vs B (tes briques), inspecter entrée / traitement / sortie / Δ local sur chaque étape, lire le code C et les shaders Metal générés, et exécuter sur GPU Metal.

## Démonstration vidéo

https://github.com/user-attachments/assets/bff5622f-22f3-4376-9253-79835a7bec09

*(1080p, voix off FR normalisée + sous-titres FR intégrés — également disponible en local dans [`docs/demo.mp4`](docs/demo.mp4).)*

## Démarrage rapide

### 1. Lancer la suite de tests (CPU + GPU Metal sur macOS)
```bash
cargo test --release
```

### 2. Tester les démos CLI du compilateur
```bash
cargo run --example labo
cargo run --example labo_bricks
```

### 3. Lancer l'établi visuel avec le vrai `Qwen2.5-0.5B-Instruct`
Télécharge d'abord les 3 fichiers du modèle (Apache-2.0, ~950 Mo) :
```bash
mkdir -p models/Qwen2.5-0.5B-Instruct
curl -fSL -o models/Qwen2.5-0.5B-Instruct/config.json https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/config.json
curl -fSL -o models/Qwen2.5-0.5B-Instruct/tokenizer.json https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json
curl -fSL -o models/Qwen2.5-0.5B-Instruct/model.safetensors https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors
```
*(Tu peux aussi pointer vers un autre emplacement via `TINYGRAD_QWEN_DIR=/chemin/vers/modele`.)*

Puis lance le serveur local en mode `--release` :
```bash
cargo run --release --example labo_ui
```
Et ouvre `http://127.0.0.1:7878` dans ton navigateur.

## Architecture
Voir [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Licence
MIT — voir [`LICENSE`](LICENSE).
