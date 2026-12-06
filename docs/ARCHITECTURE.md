# Architecture — `glassbox-llm` (laboratoire crossover ZML × tinygrad)

*Références d'inspiration :*
- `tinygrad` (`https://github.com/tinygrad/tinygrad`, commit `70b43da8`) : `tinygrad/uop/ops.py`, `tinygrad/codegen/__init__.py`, `tinygrad/renderer/cstyle.py`
- `ZML` (`https://github.com/zml/zml`) : `zml/shape.zig`, `zml/tensor.zig`, `zml/buffer.zig`
- Pattern modulaire `EngineModel(Brick)` + `IdentityBrick` (gate E1 byte-à-byte sur le graphe compilé) + briques de quantification KV cache (`TurboQuantVBrick`).

## 1. Objectif du projet

Construire un **laboratoire visuel transparent en Rust pur** (zéro Bazel, zéro MLIR, zéro XLA, zéro Python) permettant de :
1. **Brancher des briques expérimentales** (KV cache, TurboQuant, quantifications, récurrences) sur un **moteur invariant** sans jamais copier le moteur.
2. **Voir et comparer chaque étage de la pile** entre une baseline (`IdentityBrick`) et une brique candidate : IR `UOp` brut, réécritures `PatternMatcher`, plan multi-noyaux, code C / Metal généré, erreur numérique, similarité cosinus et empreinte mémoire.

## 2. Les 6 étages de la pile (tous inspectables)

```text
[Étage 1] Front-end ZML + Brick : Tensor à axes nommés + EngineModel<B: Brick>
              │
              ▼  lowering (alignement par nom d'axe, broadcast explicite, réductions)
[Étage 2] IR UOp brut           : DAG interné (Const, Param, ALU, Abs, Round, ReduceSum/Max)
              │
              ▼  Scheduler multi-noyaux (matérialisation des réductions partagées/enchaînées)
[Étage 3] PatternMatcher        : passes par noyau (pliage constantes, identités, FMA)
              │
              ▼  Codegen
[Étage 4] Code généré           : Source C (Jalon 0–1) / Metal (Jalon 4) lisible en clair
              │
              ▼  Compilation + chargement dynamique (`cc -shared -O2` + `dlopen`)
[Étage 5] Exécution native      : Exécution séquentielle des noyaux + buffers intermédiaires
              │
              ▼  Vérification & Comparaison A/B
[Étage 6] Oracle & A/B          : Écart max vs oracle + comparaison IdentityBrick vs Brick
```

## 3. Pattern modulaire `EngineModel<B: Brick>` en Rust

- **`trait Brick`** : méthodes par défaut = identité (`post_v_norm`, `post_k_rope`, `post_scores`).
- **`IdentityBrick`** : implémentation vide → produit un **graphe `UOp` et un code C strictement identiques byte-à-byte** à un bloc sans brique (Gate **E1** automatisé dans `cargo test`).
- **Comparateur A/B (`CompareReport`)** : exécute `IdentityBrick` vs une brique candidate sur les mêmes entrées, mesure l'écart max/moyen, la similarité cosinus, le nombre de noyaux et la taille des buffers intermédiaires.

## 4. Feuille de route par jalons

- **Jalon 0 (livré)** : Socle vertical CPU/C — `Shape` à axes nommés, `Graph`/`UOp`, `PatternMatcher` tracé, `CRenderer`, `CpuRuntime` (`cc` + `dlopen`), oracle de référence, `examples/labo.rs`.
- **Jalon 1 (livré)** : Scheduler multi-noyaux (`src/schedule.rs`), `softmax` / `AttentionBlock<B: Brick>` (`src/brick.rs`), Gate E1 byte-à-byte (`IdentityBrick`), `CompareReport` A/B, `examples/labo_bricks.rs`.
- **Jalon 2 (livré)** : Catalogue de briques KV Cache & **TurboQuant** (`TurboQuantVBrick` avec matrice orthogonale de Hadamard + quantification dans l'espace tourné, `QuantVBrick`, `QuantKVBrick`, `SlidingWindowBrick`), prouvé supérieur au naïf sur outliers LLM dans `tests/bricks.rs`.
- **Jalon 3 (livré)** : **IHM locale (établi visuel)** — serveur HTTP embarqué zéro dépendance (`src/server.rs`, `examples/labo_ui.rs`) + interface web locale (`ui/index.html`) pour brancher/paramétrer les briques, lancer A vs B et inspecter les 5 onglets (Plan multi-noyaux, Code C, IR `UOp`, Réécritures `PatternMatcher`, Valeurs A vs B).
- **Jalon 4 (livré)** : **Backend Metal natif (Apple Silicon M1/M4)** (`src/render_metal.rs`, `src/runtime_metal.rs`, `src/metal_bridge.m`, `build.rs`) — génération MSL lisible + exécution GPU réelle, comparatif `|GPU Metal - CPU C|` dans les tests (`tests/metal.rs`) et dans l'IHM (`Code C (CPU)` / `Shader Metal (GPU)` / `Exécuter sur GPU Metal`), en plus du moteur **Qwen2.5-0.5B-Instruct réel** (`src/qwen_engine.rs`, `src/tokenizer.rs`, `src/safetensors.rs`).
