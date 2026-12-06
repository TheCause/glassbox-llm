pub mod blueprint;
pub mod brick;
pub mod layer;
pub mod qwen_engine;
pub mod render_c;
pub mod render_metal;
pub mod rewrite;
pub mod runtime;
pub mod runtime_metal;
pub mod safetensors;
pub mod schedule;
pub mod server;
pub mod shape;
pub mod tensor;
pub mod tokenizer;
pub mod uop;

use std::fmt::Write as _;
use std::time::Duration;

use crate::render_c::CRenderer;
use crate::rewrite::{PatternMatcher, RewriteResult};
use crate::runtime::{eval_oracle, max_abs_diff, Buffer, CompiledKernel};
use crate::tensor::{Builder, Tensor};
use crate::uop::{Graph, UOpId};

/// Rapport complet produit par le mode laboratoire :
/// capture l'état exact de chacun des 6 étages de la pile.
pub struct LabReport {
    pub title: String,
    pub raw_graph: Graph,
    pub raw_root: UOpId,
    pub rewrite: RewriteResult,
    pub c_source: String,
    pub compile_time: Duration,
    pub exec_time: Duration,
    pub output: Buffer,
    pub oracle: Buffer,
    pub max_abs_error: f32,
}

impl LabReport {
    /// Exécute toute la pile (Front-end -> UOp brut -> PatternMatcher -> Codegen C -> Exécution -> Oracle).
    pub fn run(
        title: impl Into<String>,
        builder: &Builder,
        output_tensor: &Tensor,
        inputs: &[&Buffer],
    ) -> Result<Self, String> {
        let title = title.into();
        let raw_graph = builder.snapshot_graph();
        let raw_root = output_tensor.id;

        // Étape 2 -> 3 : Réécriture par motifs (tinygrad PatternMatcher)
        let matcher = PatternMatcher::standard();
        let rewrite = matcher.rewrite(&raw_graph, raw_root);

        // Étape 4 : Codegen C lisible
        let fn_name = "tinygrad_kernel";
        let c_source = CRenderer::render(&rewrite.graph, rewrite.root, fn_name);

        // Étape 5 : Compilation `cc -shared -O2` + exécution via `dlopen`
        let kernel = CompiledKernel::compile(&c_source, fn_name)?;
        let out_shape = rewrite.graph.node(rewrite.root).shape.clone();
        let (output, exec_time) = kernel.execute(inputs, out_shape);

        // Étape 6 : Vérification contre l'oracle interprété sur le graphe BRUT
        let oracle = eval_oracle(&raw_graph, raw_root, inputs);
        let max_abs_error = max_abs_diff(&output, &oracle);

        Ok(Self {
            title,
            raw_graph,
            raw_root,
            rewrite,
            c_source,
            compile_time: kernel.compile_time,
            exec_time,
            output,
            oracle,
            max_abs_error,
        })
    }

    /// Formate les 6 étages en une sortie claire pour inspection dans le terminal.
    pub fn render_report(&self) -> String {
        let mut s = String::new();
        let bar = "========================================================================";
        writeln!(s, "{bar}").unwrap();
        writeln!(s, "LABORATOIRE glassbox-llm — {}", self.title).unwrap();
        writeln!(s, "{bar}\n").unwrap();

        writeln!(s, "[Étage 1 & 2] IR UOp brut ({} nœuds accessibles)", self.raw_graph.toposort(self.raw_root).len()).unwrap();
        s.push_str(&self.raw_graph.dump(self.raw_root));
        writeln!(s).unwrap();

        writeln!(
            s,
            "[Étage 3] PatternMatcher ({} passe(s), {} réécriture(s) déclenchée(s))",
            self.rewrite.passes,
            self.rewrite.events.len()
        )
        .unwrap();
        if self.rewrite.events.is_empty() {
            writeln!(s, "  (aucune réécriture déclenchée)").unwrap();
        } else {
            for ev in &self.rewrite.events {
                writeln!(s, "  {ev}").unwrap();
            }
        }
        writeln!(s).unwrap();

        writeln!(
            s,
            "[Étage 3b] IR UOp après réécriture ({} nœuds accessibles)",
            self.rewrite.graph.toposort(self.rewrite.root).len()
        )
        .unwrap();
        s.push_str(&self.rewrite.graph.dump(self.rewrite.root));
        writeln!(s).unwrap();

        writeln!(s, "[Étage 4] Code C généré (CRenderer)").unwrap();
        for line in self.c_source.lines() {
            writeln!(s, "  {line}").unwrap();
        }
        writeln!(s).unwrap();

        writeln!(
            s,
            "[Étage 5] Exécution CPU native (compile: {:.2?}, exec: {:.2?})",
            self.compile_time, self.exec_time
        )
        .unwrap();
        writeln!(s, "  sortie C : {}", self.output).unwrap();
        writeln!(s).unwrap();

        writeln!(s, "[Étage 6] Vérification contre l'oracle (sur graphe UOp brut)").unwrap();
        writeln!(s, "  oracle   : {}", self.oracle).unwrap();
        writeln!(s, "  écart max absolu : {:.3e}", self.max_abs_error).unwrap();
        writeln!(s, "{bar}").unwrap();
        s
    }
}
