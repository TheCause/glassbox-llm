use std::collections::HashMap;
use std::fmt::Write as _;

use crate::shape::Shape;
use crate::uop::{ConstValue, Graph, Op, UOpId};

/// Génère du code C lisible (CPU) à partir d'un graphe `UOp` à axes nommés.
/// Chaque axe nommé de la `Shape` (ZML) devient une variable de boucle explicite (`i_<nom>`).
pub struct CRenderer;

impl CRenderer {
    pub fn render(graph: &Graph, root: UOpId, fn_name: &str) -> String {
        let mut src = Self::render_headers();
        src.push_str(&Self::render_function(graph, root, fn_name));
        src
    }

    pub fn render_headers() -> String {
        "#include <math.h>\n#include <stddef.h>\n#include <float.h>\n\n".to_string()
    }

    /// Rend plusieurs noyaux dans un seul fichier C autonome.
    pub fn render_program(kernels: &[(&Graph, UOpId, &str)]) -> String {
        let mut src = Self::render_headers();
        for (i, (graph, root, fn_name)) in kernels.iter().enumerate() {
            if i > 0 {
                src.push('\n');
            }
            src.push_str(&Self::render_function(graph, *root, fn_name));
        }
        src
    }

    pub fn render_function(graph: &Graph, root: UOpId, fn_name: &str) -> String {
        let out_node = graph.node(root);
        let params = graph.params_for(root);

        let mut src = String::new();

        // Commentaire d'en-tête documentant les entrées et la sortie (utile en mode labo).
        writeln!(src, "// Kernel généré automatiquement par glassbox-llm (CRenderer)").unwrap();
        for (slot, name, id) in &params {
            writeln!(src, "//   in[{slot}] = {name} : {}", graph.node(*id).shape).unwrap();
        }
        writeln!(src, "//   out   = {} {}", out_node.dtype, out_node.shape).unwrap();

        writeln!(
            src,
            "void {fn_name}(const float* const* inputs, float* out) {{"
        )
        .unwrap();

        // Alias lisibles pour chaque buffer d'entrée.
        for (slot, name, _) in &params {
            let ident = sanitize_ident(name);
            writeln!(src, "  const float* {ident} = inputs[{slot}];").unwrap();
        }
        if !params.is_empty() {
            writeln!(src).unwrap();
        }

        // Ouverture des boucles externes sur les axes nommés de la sortie.
        let mut env: HashMap<String, String> = HashMap::new();
        let mut indent = 1usize;
        for axis in out_node.shape.axes() {
            let var = format!("i_{}", sanitize_ident(&axis.name));
            writeln!(
                src,
                "{}for (size_t {var} = 0; {var} < {}; {var}++) {{",
                "  ".repeat(indent),
                axis.size
            )
            .unwrap();
            env.insert(axis.name.clone(), var);
            indent += 1;
        }

        // Émission du corps de calcul pour la racine.
        let mut state = EmitState {
            graph,
            body: &mut src,
            next_tmp: 0,
        };
        let result_expr = state.emit_expr(root, &env, indent);

        // Écriture dans le buffer de sortie.
        let out_idx = render_flat_index(&out_node.shape, &env);
        writeln!(
            src,
            "{}out[{out_idx}] = {result_expr};",
            "  ".repeat(indent)
        )
        .unwrap();

        // Fermeture des boucles externes.
        for _ in out_node.shape.axes() {
            indent -= 1;
            writeln!(src, "{}}}", "  ".repeat(indent)).unwrap();
        }

        writeln!(src, "}}").unwrap();
        src
    }
}

struct EmitState<'a> {
    graph: &'a Graph,
    body: &'a mut String,
    next_tmp: usize,
}

impl<'a> EmitState<'a> {
    fn fresh(&mut self, prefix: &str) -> String {
        let name = format!("{prefix}_{}", self.next_tmp);
        self.next_tmp += 1;
        name
    }

    fn emit_expr(&mut self, id: UOpId, env: &HashMap<String, String>, indent: usize) -> String {
        let node = self.graph.node(id);
        match &node.op {
            Op::Param { name, .. } => {
                let ident = sanitize_ident(name);
                let idx = render_flat_index(&node.shape, env);
                format!("{ident}[{idx}]")
            }
            Op::Const(v) => render_const(*v),
            Op::Neg(a) => {
                let ea = self.emit_expr(*a, env, indent);
                format!("(-({ea}))")
            }
            Op::Exp(a) => {
                let ea = self.emit_expr(*a, env, indent);
                format!("expf({ea})")
            }
            Op::Abs(a) => {
                let ea = self.emit_expr(*a, env, indent);
                format!("fabsf({ea})")
            }
            Op::Round(a) => {
                let ea = self.emit_expr(*a, env, indent);
                format!("roundf({ea})")
            }
            Op::Sqrt(a) => {
                let ea = self.emit_expr(*a, env, indent);
                format!("sqrtf({ea})")
            }
            Op::Add(a, b) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                format!("({ea} + {eb})")
            }
            Op::Sub(a, b) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                format!("({ea} - {eb})")
            }
            Op::Mul(a, b) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                format!("({ea} * {eb})")
            }
            Op::Div(a, b) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                format!("({ea} / {eb})")
            }
            Op::Max(a, b) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                format!("fmaxf({ea}, {eb})")
            }
            Op::Min(a, b) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                format!("fminf({ea}, {eb})")
            }
            Op::MulAcc(a, b, c) => {
                let ea = self.emit_expr(*a, env, indent);
                let eb = self.emit_expr(*b, env, indent);
                let ec = self.emit_expr(*c, env, indent);
                format!("fmaf({ea}, {eb}, {ec})")
            }
            Op::ReduceSum { src, axis, size } => {
                let acc = self.fresh("acc");
                let rvar = format!("r_{}", sanitize_ident(axis));
                let pad = "  ".repeat(indent);
                writeln!(self.body, "{pad}float {acc} = 0.0f;").unwrap();
                writeln!(
                    self.body,
                    "{pad}for (size_t {rvar} = 0; {rvar} < {size}; {rvar}++) {{"
                )
                .unwrap();

                let mut inner_env = env.clone();
                inner_env.insert(axis.clone(), rvar);
                let inner_expr = self.emit_expr(*src, &inner_env, indent + 1);
                writeln!(self.body, "{}  {acc} += {inner_expr};", pad).unwrap();
                writeln!(self.body, "{pad}}}").unwrap();
                acc
            }
            Op::ReduceMax { src, axis, size } => {
                let acc = self.fresh("acc_max");
                let rvar = format!("r_{}", sanitize_ident(axis));
                let pad = "  ".repeat(indent);
                writeln!(self.body, "{pad}float {acc} = -FLT_MAX;").unwrap();
                writeln!(
                    self.body,
                    "{pad}for (size_t {rvar} = 0; {rvar} < {size}; {rvar}++) {{"
                )
                .unwrap();

                let mut inner_env = env.clone();
                inner_env.insert(axis.clone(), rvar);
                let inner_expr = self.emit_expr(*src, &inner_env, indent + 1);
                writeln!(self.body, "{}  {acc} = fmaxf({acc}, {inner_expr});", pad).unwrap();
                writeln!(self.body, "{pad}}}").unwrap();
                acc
            }
        }
    }
}

fn render_const(v: ConstValue) -> String {
    match v {
        ConstValue::F32(bits) => {
            let f = f32::from_bits(bits);
            if f.fract() == 0.0 {
                format!("{f:.1}f")
            } else {
                format!("{f}f")
            }
        }
        ConstValue::I32(i) => format!("{i}"),
        ConstValue::Bool(b) => if b { "1" } else { "0" }.to_string(),
    }
}

fn render_flat_index(shape: &Shape, env: &HashMap<String, String>) -> String {
    if shape.rank() == 0 {
        return "0".to_string();
    }
    let strides = shape.strides();
    let mut terms = Vec::new();
    for (axis, stride) in shape.axes().iter().zip(strides.iter()) {
        if axis.size == 1 {
            continue;
        }
        let var = env.get(&axis.name).unwrap_or_else(|| {
            panic!(
                "Variable de boucle introuvable pour l'axe '{}' (env={env:?})",
                axis.name
            )
        });
        if *stride == 1 {
            terms.push(var.clone());
        } else {
            terms.push(format!("{var} * {stride}"));
        }
    }
    if terms.is_empty() {
        "0".to_string()
    } else {
        terms.join(" + ")
    }
}

fn sanitize_ident(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}
