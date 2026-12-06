use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::time::{Duration, Instant};

use crate::runtime::{eval_oracle, max_abs_diff, Buffer};
use crate::schedule::{KernelInput, Schedule};
use crate::uop::{Graph, UOpId};

#[cfg(target_os = "macos")]
extern "C" {
    fn tinygrad_metal_available(name_buf: *mut c_char, buf_len: c_int) -> c_int;
    fn tinygrad_metal_compile(
        msl_src: *const c_char,
        fn_names: *const *const c_char,
        n_fns: c_int,
        err_buf: *mut c_char,
        err_len: c_int,
    ) -> *mut c_void;
    fn tinygrad_metal_run(
        prog: *mut c_void,
        fn_idx: c_int,
        inputs: *const *const f32,
        in_lens: *const usize,
        n_inputs: c_int,
        output: *mut f32,
        out_len: usize,
    ) -> c_int;
    fn tinygrad_metal_free(prog: *mut c_void);
}

/// Retourne `Some(nom_du_gpu)` si un GPU Metal est disponible sur cette machine (ex. `"Apple M1 Max"`).
pub fn metal_device_name() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0i8; 256];
        let ok = unsafe { tinygrad_metal_available(buf.as_mut_ptr(), buf.len() as c_int) };
        if ok == 1 {
            let name = unsafe { CStr::from_ptr(buf.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            Some(name)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Programme Metal multi-noyaux compilé sur le GPU Apple Silicon.
pub struct CompiledMetalProgram {
    handle: *mut c_void,
    pub compile_time: Duration,
}

impl CompiledMetalProgram {
    pub fn compile(msl_source: &str, fn_names: &[String]) -> Result<Self, String> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (msl_source, fn_names);
            return Err("Metal n'est disponible que sur macOS".into());
        }

        #[cfg(target_os = "macos")]
        {
            let t0 = Instant::now();
            let c_src = CString::new(msl_source).map_err(|e| format!("MSL invalide : {e}"))?;
            let c_names: Vec<CString> = fn_names
                .iter()
                .map(|n| CString::new(n.as_str()).map_err(|e| format!("Nom invalide : {e}")))
                .collect::<Result<_, _>>()?;
            let ptrs: Vec<*const c_char> = c_names.iter().map(|s| s.as_ptr()).collect();

            let mut err_buf = [0i8; 1024];
            let handle = unsafe {
                tinygrad_metal_compile(
                    c_src.as_ptr(),
                    ptrs.as_ptr(),
                    ptrs.len() as c_int,
                    err_buf.as_mut_ptr(),
                    err_buf.len() as c_int,
                )
            };
            if handle.is_null() {
                let err = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                return Err(format!("{err}\n--- MSL ---\n{msl_source}"));
            }

            Ok(Self {
                handle,
                compile_time: t0.elapsed(),
            })
        }
    }

    pub fn call_kernel(&self, idx: usize, inputs: &[&Buffer], out: &mut Buffer) -> Result<(), String> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (idx, inputs, out);
            return Err("Metal non disponible".into());
        }

        #[cfg(target_os = "macos")]
        {
            let ptrs: Vec<*const f32> = inputs.iter().map(|b| b.data.as_ptr()).collect();
            let lens: Vec<usize> = inputs.iter().map(|b| b.data.len()).collect();
            let rc = unsafe {
                tinygrad_metal_run(
                    self.handle,
                    idx as c_int,
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    ptrs.len() as c_int,
                    out.data.as_mut_ptr(),
                    out.data.len(),
                )
            };
            if rc != 0 {
                return Err(format!("Exécution GPU Metal échouée (code {rc})"));
            }
            Ok(())
        }
    }
}

impl Drop for CompiledMetalProgram {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if !self.handle.is_null() {
            unsafe {
                tinygrad_metal_free(self.handle);
            }
        }
    }
}

/// Résultat d'exécution d'un graphe complet sur le GPU Metal + contrôle oracle.
pub struct MetalLabReport {
    pub device_name: String,
    pub msl_source: String,
    pub compile_time: Duration,
    pub exec_time: Duration,
    pub output: Buffer,
    pub max_abs_error: f32,
}

impl MetalLabReport {
    pub fn run(
        raw_graph: &Graph,
        raw_root: UOpId,
        external_inputs: &[&Buffer],
    ) -> Result<Self, String> {
        let device_name = metal_device_name()
            .ok_or_else(|| "Aucun GPU Metal détecté sur cette machine".to_string())?;
        let schedule = Schedule::build(raw_graph, raw_root);
        let msl_source = schedule.render_metal();
        let fn_names: Vec<String> = schedule.kernels.iter().map(|k| k.fn_name.clone()).collect();

        let prog = CompiledMetalProgram::compile(&msl_source, &fn_names)?;

        let t0 = Instant::now();
        let mut results: Vec<Buffer> = Vec::with_capacity(schedule.kernels.len());
        for k in &schedule.kernels {
            let k_inputs: Vec<&Buffer> = k
                .inputs
                .iter()
                .map(|inp| match inp {
                    KernelInput::ExternalParam { slot, .. } => external_inputs[*slot],
                    KernelInput::Intermediate { kernel_idx } => &results[*kernel_idx],
                })
                .collect();
            let mut out = Buffer::zeros(k.out_shape.clone());
            prog.call_kernel(k.index, &k_inputs, &mut out)?;
            results.push(out);
        }
        let exec_time = t0.elapsed();
        let output = results.pop().expect("au moins un noyau");

        let oracle = eval_oracle(raw_graph, raw_root, external_inputs);
        let max_abs_error = max_abs_diff(&output, &oracle);

        Ok(Self {
            device_name,
            msl_source,
            compile_time: prog.compile_time,
            exec_time,
            output,
            max_abs_error,
        })
    }
}
