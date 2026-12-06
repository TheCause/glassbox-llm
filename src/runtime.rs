use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::shape::Shape;
use crate::uop::{ConstValue, Graph, Op, UOpId};

/// Buffer mémoire physique (séparé du `Tensor` symbolique, façon ZML `Buffer`).
#[derive(Debug, Clone)]
pub struct Buffer {
    pub shape: Shape,
    pub data: Vec<f32>,
}

impl Buffer {
    pub fn new(shape: Shape, data: Vec<f32>) -> Self {
        assert_eq!(
            shape.numel(),
            data.len(),
            "Taille de données incompatible : shape {} attend {} éléments, reçu {}",
            shape,
            shape.numel(),
            data.len()
        );
        Self { shape, data }
    }

    pub fn zeros(shape: Shape) -> Self {
        let n = shape.numel();
        Self {
            shape,
            data: vec![0.0; n],
        }
    }
}

impl fmt::Display for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Buffer(f32 {}, {:?})", self.shape, self.data)
    }
}

// Liaison FFI directe vers le chargeur dynamique POSIX (`dlopen`/`dlsym`/`dlclose`),
// sans dépendance Cargo externe (équivalent de `ctypes.CDLL` dans tinygrad).
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

const RTLD_NOW: c_int = 2;

type KernelFn = unsafe extern "C" fn(*const *const f32, *mut f32);

static KERNEL_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Noyau C compilé et chargé en mémoire.
pub struct CompiledKernel {
    handle: *mut c_void,
    func: KernelFn,
    temp_dir: PathBuf,
    pub compile_time: Duration,
}

impl CompiledKernel {
    pub fn compile(c_source: &str, fn_name: &str) -> Result<Self, String> {
        let t0 = Instant::now();
        let id = KERNEL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_dir = std::env::temp_dir().join(format!(
            "tinygrad_rust_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| format!("mkdir temp échoué : {e}"))?;

        let c_path = temp_dir.join("kernel.c");
        let lib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_path = temp_dir.join(format!("libkernel.{lib_ext}"));

        fs::write(&c_path, c_source).map_err(|e| format!("écriture kernel.c échouée : {e}"))?;

        let output = Command::new("cc")
            .arg("-shared")
            .arg("-O2")
            .arg("-fPIC")
            .arg("-o")
            .arg(&lib_path)
            .arg(&c_path)
            .arg("-lm")
            .output()
            .map_err(|e| format!("impossible de lancer `cc` : {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("Compilation C échouée :\n{stderr}\nSource:\n{c_source}"));
        }

        let c_lib_path = CString::new(lib_path.to_string_lossy().as_bytes())
            .map_err(|e| format!("chemin invalide : {e}"))?;
        let c_fn_name = CString::new(fn_name).map_err(|e| format!("symbole invalide : {e}"))?;

        let handle = unsafe { dlopen(c_lib_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(format!("dlopen a échoué sur {}", lib_path.display()));
        }

        let sym = unsafe { dlsym(handle, c_fn_name.as_ptr()) };
        if sym.is_null() {
            unsafe {
                dlclose(handle);
            }
            return Err(format!("dlsym introuvable pour '{fn_name}'"));
        }

        let func: KernelFn = unsafe { std::mem::transmute(sym) };
        Ok(Self {
            handle,
            func,
            temp_dir,
            compile_time: t0.elapsed(),
        })
    }

    /// Exécute le noyau compilé sur les buffers d'entrée (indexés par `slot`).
    pub fn execute(&self, inputs: &[&Buffer], out_shape: Shape) -> (Buffer, Duration) {
        let ptrs: Vec<*const f32> = inputs.iter().map(|b| b.data.as_ptr()).collect();
        let mut out = Buffer::zeros(out_shape);
        let t0 = Instant::now();
        unsafe {
            (self.func)(ptrs.as_ptr(), out.data.as_mut_ptr());
        }
        (out, t0.elapsed())
    }
}

impl Drop for CompiledKernel {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

/// Programme multi-noyaux compilé en une seule bibliothèque dynamique.
pub struct CompiledProgram {
    handle: *mut c_void,
    funcs: Vec<KernelFn>,
    temp_dir: PathBuf,
    pub compile_time: Duration,
}

impl CompiledProgram {
    pub fn compile(c_source: &str, fn_names: &[String]) -> Result<Self, String> {
        let t0 = Instant::now();
        let id = KERNEL_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_dir = std::env::temp_dir().join(format!(
            "tinygrad_rust_prog_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&temp_dir).map_err(|e| format!("mkdir temp échoué : {e}"))?;

        let c_path = temp_dir.join("program.c");
        let lib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_path = temp_dir.join(format!("libprogram.{lib_ext}"));

        fs::write(&c_path, c_source).map_err(|e| format!("écriture program.c échouée : {e}"))?;

        let output = Command::new("cc")
            .arg("-shared")
            .arg("-O2")
            .arg("-fPIC")
            .arg("-o")
            .arg(&lib_path)
            .arg(&c_path)
            .arg("-lm")
            .output()
            .map_err(|e| format!("impossible de lancer `cc` : {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("Compilation C multi-noyaux échouée :\n{stderr}\nSource:\n{c_source}"));
        }

        let c_lib_path = CString::new(lib_path.to_string_lossy().as_bytes())
            .map_err(|e| format!("chemin invalide : {e}"))?;
        let handle = unsafe { dlopen(c_lib_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(format!("dlopen a échoué sur {}", lib_path.display()));
        }

        let mut funcs = Vec::with_capacity(fn_names.len());
        for fn_name in fn_names {
            let c_fn_name =
                CString::new(fn_name.as_str()).map_err(|e| format!("symbole invalide : {e}"))?;
            let sym = unsafe { dlsym(handle, c_fn_name.as_ptr()) };
            if sym.is_null() {
                unsafe {
                    dlclose(handle);
                }
                return Err(format!("dlsym introuvable pour '{fn_name}'"));
            }
            let func: KernelFn = unsafe { std::mem::transmute(sym) };
            funcs.push(func);
        }

        Ok(Self {
            handle,
            funcs,
            temp_dir,
            compile_time: t0.elapsed(),
        })
    }

    pub fn call_kernel(&self, idx: usize, inputs: &[&Buffer], out: &mut Buffer) {
        let ptrs: Vec<*const f32> = inputs.iter().map(|b| b.data.as_ptr()).collect();
        unsafe {
            (self.funcs[idx])(ptrs.as_ptr(), out.data.as_mut_ptr());
        }
    }
}

impl Drop for CompiledProgram {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                dlclose(self.handle);
            }
        }
        let _ = fs::remove_dir_all(&self.temp_dir);
    }
}

/// Évaluateur de référence (oracle interprété en Rust pur) sur le graphe `UOp` brut.
/// Matérialise les nœuds de réduction (`ReduceSum` / `ReduceMax`) en ordre topologique
/// pour rester strictement linéaire même sur une couche Transformer complète à 10+ étapes.
pub fn eval_oracle(graph: &Graph, root: UOpId, inputs: &[&Buffer]) -> Buffer {
    let mut cache: HashMap<UOpId, Buffer> = HashMap::new();
    for id in graph.toposort(root) {
        let is_reduce = matches!(
            graph.node(id).op,
            Op::ReduceSum { .. } | Op::ReduceMax { .. }
        );
        if id == root || is_reduce {
            let buf = eval_buffer_with_cache(graph, id, inputs, &cache);
            cache.insert(id, buf);
        }
    }
    cache.remove(&root).expect("root évalué")
}

fn eval_buffer_with_cache(
    graph: &Graph,
    target: UOpId,
    inputs: &[&Buffer],
    cache: &HashMap<UOpId, Buffer>,
) -> Buffer {
    let out_shape = graph.node(target).shape.clone();
    let numel = out_shape.numel();
    let strides = out_shape.strides();
    let mut data = Vec::with_capacity(numel);

    for flat in 0..numel {
        let mut env = HashMap::new();
        let mut rem = flat;
        for (axis, stride) in out_shape.axes().iter().zip(strides.iter()) {
            let coord = rem / stride;
            rem %= stride;
            env.insert(axis.name.clone(), coord);
        }
        data.push(eval_node(graph, target, target, inputs, cache, &env));
    }

    Buffer::new(out_shape, data)
}

fn read_buf(buf: &Buffer, env: &HashMap<String, usize>) -> f32 {
    let strides = buf.shape.strides();
    let mut idx = 0usize;
    for (axis, stride) in buf.shape.axes().iter().zip(strides.iter()) {
        if axis.size > 1 {
            idx += env[&axis.name] * stride;
        }
    }
    buf.data[idx]
}

fn eval_node(
    graph: &Graph,
    id: UOpId,
    target: UOpId,
    inputs: &[&Buffer],
    cache: &HashMap<UOpId, Buffer>,
    env: &HashMap<String, usize>,
) -> f32 {
    if id != target {
        if let Some(buf) = cache.get(&id) {
            return read_buf(buf, env);
        }
    }
    let node = graph.node(id);
    match &node.op {
        Op::Param { slot, .. } => read_buf(inputs[*slot], env),
        Op::Const(ConstValue::F32(bits)) => f32::from_bits(*bits),
        Op::Const(ConstValue::I32(v)) => *v as f32,
        Op::Const(ConstValue::Bool(b)) => if *b { 1.0 } else { 0.0 },
        Op::Neg(a) => -eval_node(graph, *a, target, inputs, cache, env),
        Op::Exp(a) => eval_node(graph, *a, target, inputs, cache, env).exp(),
        Op::Abs(a) => eval_node(graph, *a, target, inputs, cache, env).abs(),
        Op::Round(a) => eval_node(graph, *a, target, inputs, cache, env).round(),
        Op::Sqrt(a) => eval_node(graph, *a, target, inputs, cache, env).sqrt(),
        Op::Add(a, b) => {
            eval_node(graph, *a, target, inputs, cache, env)
                + eval_node(graph, *b, target, inputs, cache, env)
        }
        Op::Sub(a, b) => {
            eval_node(graph, *a, target, inputs, cache, env)
                - eval_node(graph, *b, target, inputs, cache, env)
        }
        Op::Mul(a, b) => {
            eval_node(graph, *a, target, inputs, cache, env)
                * eval_node(graph, *b, target, inputs, cache, env)
        }
        Op::Div(a, b) => {
            eval_node(graph, *a, target, inputs, cache, env)
                / eval_node(graph, *b, target, inputs, cache, env)
        }
        Op::Max(a, b) => eval_node(graph, *a, target, inputs, cache, env)
            .max(eval_node(graph, *b, target, inputs, cache, env)),
        Op::Min(a, b) => eval_node(graph, *a, target, inputs, cache, env)
            .min(eval_node(graph, *b, target, inputs, cache, env)),
        Op::MulAcc(a, b, c) => eval_node(graph, *a, target, inputs, cache, env).mul_add(
            eval_node(graph, *b, target, inputs, cache, env),
            eval_node(graph, *c, target, inputs, cache, env),
        ),
        Op::ReduceSum { src, axis, size } => {
            let mut acc = 0.0f32;
            let mut inner_env = env.clone();
            for i in 0..*size {
                inner_env.insert(axis.clone(), i);
                acc += eval_node(graph, *src, target, inputs, cache, &inner_env);
            }
            acc
        }
        Op::ReduceMax { src, axis, size } => {
            let mut acc = f32::NEG_INFINITY;
            let mut inner_env = env.clone();
            for i in 0..*size {
                inner_env.insert(axis.clone(), i);
                acc = acc.max(eval_node(graph, *src, target, inputs, cache, &inner_env));
            }
            acc
        }
    }
}

/// Écart maximal absolu entre deux buffers (contrôle oracle).
pub fn max_abs_diff(a: &Buffer, b: &Buffer) -> f32 {
    assert_eq!(a.shape, b.shape, "Shapes différentes entre C et oracle");
    a.data
        .iter()
        .zip(b.data.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}
