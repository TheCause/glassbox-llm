use std::collections::HashMap;
use std::fs;
use std::path::Path;

/// Tokenizer BPE ByteLevel (compatible `tokenizer.json` Hugging Face pour Qwen2.5 / Llama3 / GPT-2).
/// Zéro dépendance Cargo externe.
pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    special_tokens: Vec<(String, u32)>,
}

impl BpeTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let json = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Impossible de lire {} : {e}", path.as_ref().display()))?;

        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();

        let mut vocab = parse_vocab(&json)?;
        let special_tokens = parse_added_tokens(&json);
        for (tok, id) in &special_tokens {
            vocab.insert(tok.clone(), *id);
        }
        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }

        let merges = parse_merges(&json)?;

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            byte_to_char,
            char_to_byte,
            special_tokens,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // Vérifie si un token spécial commence ici.
            let mut matched_special = None;
            for (st, id) in &self.special_tokens {
                if !st.is_empty() && text[pos..].starts_with(st.as_str()) {
                    matched_special = Some((st.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched_special {
                out.push(id);
                pos += len;
                continue;
            }

            // Trouve la prochaine occurrence d'un token spécial (ou fin de chaîne).
            let mut next_special = text.len();
            for (st, _) in &self.special_tokens {
                if !st.is_empty() {
                    if let Some(rel) = text[pos..].find(st.as_str()) {
                        next_special = next_special.min(pos + rel);
                    }
                }
            }

            let segment = &text[pos..next_special];
            for piece in pretokenize(segment) {
                let encoded: String = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| self.byte_to_char[b as usize])
                    .collect();
                for tok in self.bpe(&encoded) {
                    if let Some(&id) = self.vocab.get(&tok) {
                        out.push(id);
                    }
                }
            }
            pos = next_special;
        }
        out
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return String::new();
        };
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return tok.clone();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let Some(tok) = self.id_to_token.get(id as usize) else {
                continue;
            };
            if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
                bytes.extend_from_slice(tok.as_bytes());
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        if symbols.len() <= 1 {
            return symbols;
        }

        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;

            for i in 0..(symbols.len() - 1) {
                let key = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }

            let Some(idx) = best_idx else {
                break;
            };

            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
            if symbols.len() <= 1 {
                break;
            }
        }

        symbols
    }
}

/// Pré-tokenisation légère style GPT-2/Qwen : regroupe un espace initial éventuel avec le mot suivant,
/// sépare les chiffres et les ponctuations.
fn pretokenize(s: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0usize;

    while i < chars.len() {
        let start = chars[i].0;
        let ch = chars[i].1;

        if ch == ' ' && i + 1 < chars.len() && chars[i + 1].1.is_alphabetic() {
            i += 1;
            while i < chars.len() && chars[i].1.is_alphabetic() {
                i += 1;
            }
        } else if ch.is_alphabetic() {
            i += 1;
            while i < chars.len() && chars[i].1.is_alphabetic() {
                i += 1;
            }
        } else if ch.is_ascii_digit() {
            // Qwen découpe les chiffres 1 par 1.
            i += 1;
        } else if ch.is_whitespace() {
            i += 1;
            while i < chars.len() && chars[i].1.is_whitespace() && chars[i].1 != '\n' {
                i += 1;
            }
        } else {
            i += 1;
        }

        let end = if i < chars.len() { chars[i].0 } else { s.len() };
        pieces.push(&s[start..end]);
    }
    pieces
}

fn build_byte_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c_u32) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c_u32).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

// --- Parseurs JSON streaming pour tokenizer.json ---

fn parse_vocab(json: &str) -> Result<HashMap<String, u32>, String> {
    let key = "\"vocab\"";
    let pos = json
        .find(key)
        .ok_or_else(|| "Champ \"vocab\" introuvable dans tokenizer.json".to_string())?;
    let bytes = json.as_bytes();
    let mut i = pos + key.len();
    while i < bytes.len() && bytes[i] != b'{' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err("Objet vocab invalide".into());
    }
    i += 1;

    let mut map = HashMap::with_capacity(160_000);
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b'}' {
            break;
        }
        let (tok, next_i) = parse_json_string(json, i)?;
        i = skip_ws(bytes, next_i);
        if bytes.get(i) != Some(&b':') {
            return Err("':' attendu dans vocab".into());
        }
        i = skip_ws(bytes, i + 1);
        let num_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let id: u32 = json[num_start..i]
            .parse()
            .map_err(|_| "ID entier invalide dans vocab".to_string())?;
        map.insert(tok, id);

        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b',') {
            i += 1;
        }
    }
    Ok(map)
}

fn parse_merges(json: &str) -> Result<HashMap<(String, String), usize>, String> {
    let key = "\"merges\"";
    let pos = json
        .find(key)
        .ok_or_else(|| "Champ \"merges\" introuvable dans tokenizer.json".to_string())?;
    let bytes = json.as_bytes();
    let mut i = pos + key.len();
    while i < bytes.len() && bytes[i] != b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err("Tableau merges invalide".into());
    }
    i += 1;

    let mut map = HashMap::with_capacity(160_000);
    let mut rank = 0usize;
    loop {
        i = skip_ws(bytes, i);
        if i >= bytes.len() || bytes[i] == b']' {
            break;
        }
        if bytes[i] == b'"' {
            // Format "a b"
            let (entry, next_i) = parse_json_string(json, i)?;
            i = next_i;
            if let Some((a, b)) = entry.split_once(' ') {
                map.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        } else if bytes[i] == b'[' {
            // Format ["a", "b"] (transformers >= 4.45)
            i = skip_ws(bytes, i + 1);
            let (a, next_i) = parse_json_string(json, i)?;
            i = skip_ws(bytes, next_i);
            if bytes.get(i) == Some(&b',') {
                i = skip_ws(bytes, i + 1);
            }
            let (b, next_i2) = parse_json_string(json, i)?;
            i = skip_ws(bytes, next_i2);
            if bytes.get(i) == Some(&b']') {
                i += 1;
            }
            map.insert((a, b), rank);
            rank += 1;
        } else {
            break;
        }
        i = skip_ws(bytes, i);
        if bytes.get(i) == Some(&b',') {
            i += 1;
        }
    }
    Ok(map)
}

fn parse_added_tokens(json: &str) -> Vec<(String, u32)> {
    let mut out = Vec::new();
    let Some(pos) = json.find("\"added_tokens\"") else {
        return out;
    };
    let bytes = json.as_bytes();
    let mut i = pos;
    while i < bytes.len() && bytes[i] != b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return out;
    }
    let start = i;
    let mut depth = 0usize;
    let mut end = start;
    for (rel, &b) in bytes[start..].iter().enumerate() {
        if b == b'[' {
            depth += 1;
        } else if b == b']' {
            depth -= 1;
            if depth == 0 {
                end = start + rel;
                break;
            }
        }
    }
    let slice = &json[start..=end];
    let mut cursor = 0usize;
    while let Some(id_pos) = slice[cursor..].find("\"id\"") {
        let abs = cursor + id_pos;
        let rest = &slice[abs + 4..];
        if let Some(colon) = rest.find(':') {
            let after_c = rest[colon + 1..].trim_start();
            let digits: String = after_c.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(id) = digits.parse::<u32>() {
                if let Some(c_pos) = rest.find("\"content\"") {
                    let c_rest = &rest[c_pos + 9..];
                    if let Some(c_col) = c_rest.find(':') {
                        let c_val = c_rest[c_col + 1..].trim_start();
                        if let Ok((content, _)) = parse_json_string(c_val, 0) {
                            out.push((content, id));
                        }
                    }
                }
            }
        }
        cursor = abs + 4;
    }
    out
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_json_string(s: &str, start: usize) -> Result<(String, usize), String> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return Err(format!("Guillemet attendu à {start}"));
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'"' => {
                    out.push('"');
                    i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    i += 1;
                }
                b'/' => {
                    out.push('/');
                    i += 1;
                }
                b'n' => {
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    out.push('\t');
                    i += 1;
                }
                b'u' if i + 4 < bytes.len() => {
                    let hex = &s[i + 1..i + 5];
                    if let Ok(code) = u32::from_str_radix(hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                    i += 5;
                }
                other => {
                    out.push(other as char);
                    i += 1;
                }
            }
        } else if b == b'"' {
            return Ok((out, i + 1));
        } else {
            // Décode un caractère UTF-8 complet.
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Err("Chaîne JSON non terminée".into())
}
