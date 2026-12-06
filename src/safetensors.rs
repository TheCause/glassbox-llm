use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Métadonnées d'un tenseur dans l'en-tête d'un fichier `.safetensors`.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: (usize, usize),
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Lecteur natif `.safetensors` (format Hugging Face : 8 octets longueur header LE + JSON + données brutes).
/// Zéro dépendance Cargo externe ; supporte `F32`, `BF16` et `F16` (convertis proprement en `f32`).
#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    pub path: PathBuf,
    pub data_start: u64,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)
            .map_err(|e| format!("Impossible d'ouvrir {} : {e}", path.display()))?;

        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .map_err(|e| format!("Lecture taille header safetensors échouée : {e}"))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len > 64 * 1024 * 1024 {
            return Err(format!("Header safetensors anormalement grand : {header_len} o"));
        }

        let mut header_bytes = vec![0u8; header_len as usize];
        f.read_exact(&mut header_bytes)
            .map_err(|e| format!("Lecture header safetensors échouée : {e}"))?;
        let header_str = String::from_utf8(header_bytes)
            .map_err(|e| format!("Header safetensors non UTF-8 : {e}"))?;

        let tensors = parse_safetensors_header(&header_str)?;
        let mut index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }

        Ok(Self {
            path,
            data_start: 8 + header_len,
            tensors,
            index,
        })
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    /// Lit jusqu'à `max_elems` éléments d'un tenseur (convertis en `f32`), sans charger tout le fichier.
    pub fn read_slice_f32(&self, name: &str, max_elems: usize) -> Result<Vec<f32>, String> {
        let info = self
            .info(name)
            .ok_or_else(|| format!("Tenseur '{name}' introuvable dans {}", self.path.display()))?;

        let elem_bytes = match info.dtype.as_str() {
            "F32" => 4usize,
            "BF16" | "F16" => 2usize,
            other => return Err(format!("DType non supporté pour '{name}' : {other}")),
        };

        let total_elems = (info.data_offsets.1 - info.data_offsets.0) / elem_bytes;
        let count = total_elems.min(max_elems);
        let byte_count = count * elem_bytes;

        let mut f = File::open(&self.path)
            .map_err(|e| format!("Réouverture {} échouée : {e}", self.path.display()))?;
        f.seek(SeekFrom::Start(self.data_start + info.data_offsets.0 as u64))
            .map_err(|e| format!("Seek échoué : {e}"))?;

        let mut raw = vec![0u8; byte_count];
        f.read_exact(&mut raw)
            .map_err(|e| format!("Lecture tenseur '{name}' échouée : {e}"))?;

        let mut out = Vec::with_capacity(count);
        match info.dtype.as_str() {
            "F32" => {
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            "BF16" => {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f32::from_bits((bits as u32) << 16));
                }
            }
            "F16" => {
                for chunk in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    out.push(f16_to_f32(bits));
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }

    /// Cherche le premier tenseur dont le nom contient `needle` (ex. `"v_proj"`, `"embed_tokens"`).
    pub fn find_first_matching(&self, needle: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name.contains(needle))
    }
}

/// Conversion IEEE 754 binary16 (FP16) -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // Sous-normal
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            let f_exp = ((e + 127) as u32) << 23;
            let f_frac = m << 13;
            f32::from_bits(sign | f_exp | f_frac)
        }
    } else if exp == 31 {
        let f_exp = 0xffu32 << 23;
        let f_frac = frac << 13;
        f32::from_bits(sign | f_exp | f_frac)
    } else {
        let f_exp = (exp + 112) << 23;
        let f_frac = frac << 13;
        f32::from_bits(sign | f_exp | f_frac)
    }
}

/// Écrit un petit fichier `.safetensors` (utile pour les tests et la génération de fixtures).
pub fn write_safetensors_f32(
    path: impl AsRef<Path>,
    tensors: &[(&str, &[usize], &[f32])],
) -> Result<(), String> {
    use std::io::Write;
    let mut header_entries = Vec::new();
    let mut data_blob = Vec::new();

    for (name, shape, values) in tensors {
        let start = data_blob.len();
        for &v in *values {
            data_blob.extend_from_slice(&v.to_le_bytes());
        }
        let end = data_blob.len();
        let shape_str: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
        header_entries.push(format!(
            r#""{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[{start},{end}]}}"#,
            shape_str.join(",")
        ));
    }

    let header = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header.as_bytes();
    let mut f = File::create(path.as_ref())
        .map_err(|e| format!("Création safetensors échouée : {e}"))?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(header_bytes).map_err(|e| e.to_string())?;
    f.write_all(&data_blob).map_err(|e| e.to_string())?;
    Ok(())
}

// --- Parseur minimal du header JSON safetensors ---

fn parse_safetensors_header(json: &str) -> Result<Vec<TensorInfo>, String> {
    let bytes = json.as_bytes();
    let mut i = skip_ws(bytes, 0);
    if bytes.get(i) != Some(&b'{') {
        return Err("Header safetensors invalide : '{' attendu".into());
    }
    i += 1;
    let mut tensors = Vec::new();

    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b'}' {
            break;
        }
        let (key, next_i) = parse_string(json, i)?;
        i = skip_ws(bytes, next_i);
        if bytes.get(i) != Some(&b':') {
            return Err(format!("':' attendu après '{key}'"));
        }
        i = skip_ws(bytes, i + 1);

        let (obj_slice, after_obj) = extract_balanced_object(json, i)?;
        i = skip_ws(bytes, after_obj);
        if bytes.get(i) == Some(&b',') {
            i += 1;
        }

        if key == "__metadata__" {
            continue;
        }

        let dtype = extract_field_str(obj_slice, "dtype")
            .ok_or_else(|| format!("dtype manquant pour '{key}'"))?;
        let shape = extract_field_usize_array(obj_slice, "shape")
            .ok_or_else(|| format!("shape manquante pour '{key}'"))?;
        let offsets = extract_field_usize_array(obj_slice, "data_offsets")
            .ok_or_else(|| format!("data_offsets manquants pour '{key}'"))?;
        if offsets.len() != 2 {
            return Err(format!("data_offsets invalides pour '{key}'"));
        }
        tensors.push(TensorInfo {
            name: key,
            dtype,
            shape,
            data_offsets: (offsets[0], offsets[1]),
        });
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tensors)
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_string(s: &str, start: usize) -> Result<(String, usize), String> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return Err(format!("Chaîne attendue à l'offset {start}"));
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            out.push(bytes[i + 1] as char);
            i += 2;
        } else if b == b'"' {
            return Ok((out, i + 1));
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    Err("Chaîne non terminée dans le header safetensors".into())
}

fn extract_balanced_object(s: &str, start: usize) -> Result<(&str, usize), String> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return Err(format!("Objet '{{' attendu à l'offset {start}"));
    }
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (rel, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    let end = start + rel + 1;
                    return Ok((&s[start..end], end));
                }
            }
            _ => {}
        }
    }
    Err("Objet non fermé dans le header safetensors".into())
}

fn extract_field_str(obj: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let rest = &obj[pos + pat.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    parse_string(after, 0).ok().map(|(v, _)| v)
}

fn extract_field_usize_array(obj: &str, key: &str) -> Option<Vec<usize>> {
    let pat = format!("\"{key}\"");
    let pos = obj.find(&pat)?;
    let rest = &obj[pos + pat.len()..];
    let open = rest.find('[')?;
    let close = rest[open..].find(']')?;
    let inner = rest[open + 1..open + close].trim();
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|tok| tok.trim().parse::<usize>().ok())
        .collect()
}
