// Single-file .jnx-container (JNXC v1.0) + formaat-integriteit (laag 7).
// Zie SPEC.md, hoofdstuk "Single-file .jnx-containerformaat". Alle velden little-endian.
// Lezen/verifiëren gebeurt streaming (64 KiB-blokken) met File::seek, zodat grote containers
// met GGUF/gewichten nooit volledig in RAM hoeven.
use crate::sha256::{ct_eq, hex, hmac_sha256, sha256, unhex, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::process::exit;

pub const MAGIC: [u8; 8] = *b"JNXFILE\0";
pub const VERSION_MAJOR: u16 = 1;
pub const VERSION_MINOR: u16 = 0;
pub const HEADER_FIXED: usize = 64;
pub const SECTION_ENTRY: usize = 32;
pub const FLAG_SIGNED: u32 = 1;
pub const FLAG_HAS_GGUF: u32 = 2;
pub const FLAG_HAS_WEIGHTS: u32 = 4;
pub const KNOWN_FLAGS: u32 = FLAG_SIGNED | FLAG_HAS_GGUF | FLAG_HAS_WEIGHTS;
pub const MAX_CONTAINER_BYTES: u64 = 64 * 1024 * 1024 * 1024;
pub const MAX_SECTIONS: u32 = 1024;
const CHUNK: usize = 64 * 1024;

pub const SEC_SOURCE: u32 = 1;
pub const SEC_WEIGHTS: u32 = 2;
pub const SEC_GGUF: u32 = 3;
pub const SEC_PROFILE: u32 = 4;
pub const SEC_SIGNATURE: u32 = 5;

pub const SIG_ALG_HMAC: u8 = 1;
pub const SIG_ALG_ED25519: u8 = 2;
/// Domeinscheiding voor Ed25519: ondertekend wordt "JNXC-SIG-v1\0" || sha256(manifest).
pub const SIG_DOMAIN: &[u8] = b"JNXC-SIG-v1\0";
const ED_SIG_SIZE: u64 = 1 + 32 + 64;

fn kind_name(k: u32) -> &'static str {
    match k { SEC_SOURCE => "bron", SEC_WEIGHTS => "gewichten", SEC_GGUF => "gguf", SEC_PROFILE => "profiel", SEC_SIGNATURE => "handtekening", _ => "onbekend" }
}

fn rd_u16(b: &[u8], o: usize) -> u16 { u16::from_le_bytes([b[o], b[o + 1]]) }
fn rd_u32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) }
fn rd_u64(b: &[u8], o: usize) -> u64 { let mut a = [0u8; 8]; a.copy_from_slice(&b[o..o + 8]); u64::from_le_bytes(a) }

#[derive(Clone)]
pub struct Section { pub kind: u32, pub flags: u32, pub offset: u64, pub size: u64 }

#[derive(Clone, Copy, PartialEq)]
pub enum SigAlg { None, HmacLegacy, HmacTagged, Ed25519 }

pub struct Container {
    pub path: String,
    pub file: File,
    pub len: u64,
    pub flags: u32,
    pub major: u16,
    pub minor: u16,
    pub secs: Vec<Section>,
}

impl Container {
    pub fn section(&self, kind: u32) -> Option<&Section> { self.secs.iter().find(|s| s.kind == kind) }
    pub fn read_section(&mut self, s: &Section) -> std::io::Result<Vec<u8>> {
        let mut v = vec![0u8; s.size as usize];
        self.file.seek(SeekFrom::Start(s.offset))?;
        self.file.read_exact(&mut v)?;
        Ok(v)
    }
    pub fn sig_alg(&mut self) -> Result<SigAlg, String> {
        let s = match self.section(SEC_SIGNATURE) { Some(s) => s.clone(), None => return Ok(SigAlg::None) };
        match s.size {
            32 => Ok(SigAlg::HmacLegacy),
            33 => {
                let d = self.read_section(&s).map_err(|e| format!("kan handtekening niet lezen: {}", e))?;
                if d[0] == SIG_ALG_HMAC { Ok(SigAlg::HmacTagged) } else { Err(format!("onbekend handtekening-algoritme {}", d[0])) }
            }
            ED_SIG_SIZE => {
                let d = self.read_section(&s).map_err(|e| format!("kan handtekening niet lezen: {}", e))?;
                if d[0] == SIG_ALG_ED25519 { Ok(SigAlg::Ed25519) } else { Err(format!("onbekend handtekening-algoritme {}", d[0])) }
            }
            n => Err(format!("ongeldige grootte van de handtekeningsectie ({} bytes)", n)),
        }
    }
}

fn open_checked(path: &str) -> Result<(File, u64), String> {
    let f = File::open(path).map_err(|e| format!("kan {} niet lezen: {}", path, e))?;
    let len = f.metadata().map_err(|e| format!("kan {} niet lezen: {}", path, e))?.len();
    if len > MAX_CONTAINER_BYTES { return Err(format!("{}: bestand is groter dan de containerlimiet van 64 GiB", path)); }
    Ok((f, len))
}


/* ---- N13: volledige streaming GGUF v3-validatie (in lijn met runtime/jx_gguf.c) ---- */
const GGUF_MAX_TENSORS: u64 = 65536;
const GGUF_MAX_KV: u64 = 65536;
const GGUF_MAX_DIMS: u32 = 4;
const GGUF_MAX_STRING: u64 = 16 * 1024 * 1024;

struct GgufReader<'a> {
    file: &'a mut File,
    base: u64,
    len: u64,
    pos: u64,
}

impl<'a> GgufReader<'a> {
    fn need(&self, n: u64) -> Result<(), String> {
        if n > self.len.saturating_sub(self.pos) {
            return Err("GGUF-sectie is afgekapt (onverwacht einde)".into());
        }
        Ok(())
    }
    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.need(buf.len() as u64)?;
        self.file.seek(SeekFrom::Start(self.base + self.pos)).map_err(|e| format!("GGUF leesfout: {}", e))?;
        self.file.read_exact(buf).map_err(|e| format!("GGUF leesfout: {}", e))?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn skip(&mut self, n: u64) -> Result<(), String> {
        self.need(n)?;
        self.pos += n;
        Ok(())
    }
    fn u32(&mut self) -> Result<u32, String> { let mut b = [0u8; 4]; self.read_exact_bytes(&mut b)?; Ok(u32::from_le_bytes(b)) }
    fn u64(&mut self) -> Result<u64, String> { let mut b = [0u8; 8]; self.read_exact_bytes(&mut b)?; Ok(u64::from_le_bytes(b)) }
    fn read_string_checked(&mut self, keep: bool) -> Result<Option<String>, String> {
        let n = self.u64()?;
        if n > GGUF_MAX_STRING { return Err(format!("GGUF-string overschrijdt limiet ({} > {} bytes)", n, GGUF_MAX_STRING)); }
        self.need(n)?;
        if keep {
            let mut v = vec![0u8; n as usize];
            self.read_exact_bytes(&mut v)?;
            if v.contains(&0) { return Err("GGUF-string bevat een verboden NUL-byte".into()); }
            let s = String::from_utf8(v).map_err(|_| "GGUF-string is geen geldige UTF-8".to_string())?;
            Ok(Some(s))
        } else {
            // Stream-check op NUL-bytes in 64 KiB-blokken zonder grote allocatie
            self.file.seek(SeekFrom::Start(self.base + self.pos)).map_err(|e| format!("GGUF leesfout: {}", e))?;
            let mut left = n;
            let mut buf = [0u8; CHUNK];
            while left > 0 {
                let take = left.min(CHUNK as u64) as usize;
                self.file.read_exact(&mut buf[..take]).map_err(|e| format!("GGUF leesfout: {}", e))?;
                if buf[..take].contains(&0) { return Err("GGUF-string bevat een verboden NUL-byte".into()); }
                left -= take as u64;
            }
            self.pos += n;
            Ok(None)
        }
    }
    fn skip_scalar(&mut self, vt: u32) -> Result<(), String> {
        match vt {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4 | 5 | 6 => self.skip(4),
            10 | 11 | 12 => self.skip(8),
            8 => { self.read_string_checked(false)?; Ok(()) }
            _ => Err(format!("niet-ondersteund GGUF metadata-waardetype {}", vt)),
        }
    }
    fn skip_value(&mut self, vt: u32, depth: u32) -> Result<(), String> {
        if vt == 9 {
            if depth > 4 { return Err("GGUF metadata-array overschrijdt maximale nestdiepte (4)".into()); }
            let et = self.u32()?;
            let n = self.u64()?;
            if n > self.len.saturating_sub(self.pos) { return Err("GGUF metadata-arraylengte buiten bestandsgrenzen".into()); }
            for _ in 0..n { self.skip_value(et, depth + 1)?; }
            return Ok(());
        }
        self.skip_scalar(vt)
    }
}

fn gguf_type_block(t: u32) -> Option<(u64, u64)> {
    match t {
        0 => Some((1, 4)),    // F32
        1 => Some((1, 2)),    // F16
        8 => Some((32, 34)),  // Q8_0
        30 => Some((1, 2)),   // BF16
        43 => Some((1, 1)),   // F8_E4M3
        _ => None,
    }
}

pub fn validate_gguf_stream(file: &mut File, base: u64, len: u64) -> Result<(), String> {
    if len > MAX_CONTAINER_BYTES { return Err("GGUF-sectie is groter dan de 64 GiB-limiet".into()); }
    if len < 24 { return Err("GGUF-sectie is te klein (< 24 bytes)".into()); }
    let mut r = GgufReader { file, base, len, pos: 0 };
    let mut magic = [0u8; 4];
    r.read_exact_bytes(&mut magic)?;
    if &magic != b"GGUF" { return Err("geen GGUF-bestand (magic 'GGUF' ontbreekt)".into()); }
    let version = r.u32()?;
    if version != 3 { return Err(format!("niet-ondersteunde GGUF-versie {} (alleen v3 wordt ondersteund)", version)); }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > GGUF_MAX_TENSORS { return Err(format!("te veel GGUF-tensors ({} > {})", n_tensors, GGUF_MAX_TENSORS)); }
    if n_kv > GGUF_MAX_KV { return Err(format!("te veel GGUF metadata-items ({} > {})", n_kv, GGUF_MAX_KV)); }
    let mut alignment: u64 = 32;
    for _ in 0..n_kv {
        let key = r.read_string_checked(true)?.unwrap_or_default();
        let vt = r.u32()?;
        if key == "general.alignment" {
            if vt != 4 { return Err("GGUF general.alignment moet type uint32 (4) zijn".into()); }
            let a = r.u32()? as u64;
            if a == 0 || (a & (a - 1)) != 0 || a > 65536 {
                return Err(format!("ongeldige GGUF general.alignment ({})", a));
            }
            alignment = a;
        } else {
            r.skip_value(vt, 0)?;
        }
    }
    let mut names = std::collections::HashSet::with_capacity(n_tensors as usize);
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.read_string_checked(true)?.unwrap_or_default();
        if !names.insert(name.clone()) {
            return Err(format!("dubbele GGUF-tensornaam '{}'", name));
        }
        let n_dims = r.u32()?;
        if n_dims < 1 || n_dims > GGUF_MAX_DIMS {
            return Err(format!("ongeldig aantal dimensies ({}) voor GGUF-tensor '{}'", n_dims, name));
        }
        let mut n_elems: u64 = 1;
        let mut dim0: u64 = 1;
        for d in 0..n_dims {
            let dv = r.u64()?;
            if dv == 0 { return Err(format!("nuldimensie in GGUF-tensor '{}'", name)); }
            if d == 0 { dim0 = dv; }
            n_elems = n_elems.checked_mul(dv).ok_or_else(|| format!("integer-overflow in elementtelling van GGUF-tensor '{}'", name))?;
        }
        let ttype = r.u32()?;
        let offset = r.u64()?;
        let (be, bb) = gguf_type_block(ttype).ok_or_else(|| format!("niet-ondersteund GGUF-tensortype {} voor '{}'", ttype, name))?;
        if dim0 % be != 0 { return Err(format!("GGUF-tensor '{}' dim[0] ({}) is geen veelvoud van blokgrootte {}", name, dim0, be)); }
        let n_bytes = (n_elems / be).checked_mul(bb).ok_or_else(|| format!("integer-overflow in bytegrootte van GGUF-tensor '{}'", name))?;
        if offset % alignment != 0 { return Err(format!("GGUF-tensor '{}' offset {} is niet uitgelijnd op {}", name, offset, alignment)); }
        spans.push((offset, n_bytes));
    }
    let data_offset = r.pos.checked_add(alignment - 1)
        .map(|v| (v / alignment) * alignment)
        .ok_or_else(|| "integer-overflow bij GGUF data_offset".to_string())?;
    if data_offset > len { return Err("GGUF-datasektie begint voorbij het einde van het bestand".into()); }
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
    for (off, nb) in spans {
        if off > len - data_offset { return Err("GGUF-tensoroffset valt buiten bestandsgrenzen".into()); }
        let start = data_offset + off;
        if nb > len - start { return Err("GGUF-tensordata valt buiten bestandsgrenzen".into()); }
        if nb > 0 { intervals.push((start, start + nb)); }
    }
    intervals.sort_unstable_by_key(|&(s, _)| s);
    for w in intervals.windows(2) {
        if w[0].1 > w[1].0 { return Err("GGUF-tensors overlappen elkaar in de datasektie".into()); }
    }
    Ok(())
}

pub fn file_is_container(path: &str) -> bool {
    let mut m = [0u8; 8];
    match File::open(path).and_then(|mut f| f.read_exact(&mut m)) { Ok(()) => m == MAGIC, Err(_) => false }
}

/// Streamt het bestand in 64 KiB-blokken; bytes in bereiken (offset, lengte) worden als nul gehasht.
fn stream_hash(file: &mut File, len: u64, zero: &[(u64, u64)], mut sink: impl FnMut(&[u8])) -> std::io::Result<()> {
    file.seek(SeekFrom::Start(0))?;
    let mut buf = vec![0u8; CHUNK];
    let mut pos = 0u64;
    while pos < len {
        let want = (len - pos).min(CHUNK as u64) as usize;
        file.read_exact(&mut buf[..want])?;
        for &(zo, zl) in zero {
            let (a, b) = (zo.max(pos), (zo + zl).min(pos + want as u64));
            if a < b { for x in buf[(a - pos) as usize..(b - pos) as usize].iter_mut() { *x = 0; } }
        }
        sink(&buf[..want]);
        pos += want as u64;
    }
    Ok(())
}

fn zero_ranges(secs: &[Section], with_sig: bool) -> Vec<(u64, u64)> {
    let mut z = vec![(32u64, 32u64)];
    if with_sig { for s in secs { if s.kind == SEC_SIGNATURE { z.push((s.offset, s.size)); } } }
    z
}

fn stream_sha256(file: &mut File, len: u64, zero: &[(u64, u64)]) -> std::io::Result<[u8; 32]> {
    let mut h = Sha256::new();
    stream_hash(file, len, zero, |b| h.update(b))?;
    Ok(h.finish())
}

/// HMAC-SHA256 streaming: twee SHA-256-passen over het bestand.
fn stream_hmac(file: &mut File, len: u64, zero: &[(u64, u64)], key: &[u8]) -> std::io::Result<[u8; 32]> {
    let mut k = [0u8; 64];
    if key.len() > 64 { k[..32].copy_from_slice(&sha256(key)); } else { k[..key.len()].copy_from_slice(key); }
    let mut inner = Sha256::new();
    let ipad: Vec<u8> = k.iter().map(|b| b ^ 0x36).collect();
    inner.update(&ipad);
    stream_hash(file, len, zero, |b| inner.update(b))?;
    let ih = inner.finish();
    let mut outer = Sha256::new();
    let opad: Vec<u8> = k.iter().map(|b| b ^ 0x5c).collect();
    outer.update(&opad);
    outer.update(&ih);
    Ok(outer.finish())
}

/// Parseert en valideert header + sectietabel en controleert de SHA-256 streaming.
pub fn open_container(path: &str) -> Result<Container, String> {
    let (mut file, len) = open_checked(path)?;
    if len < HEADER_FIXED as u64 { return Err("bestand is te klein voor een JNX-containerheader".into()); }
    let mut hd = [0u8; HEADER_FIXED];
    file.read_exact(&mut hd).map_err(|e| format!("kan {} niet lezen: {}", path, e))?;
    let b = &hd[..];
    if b[..8] != MAGIC { return Err("ongeldige magic bytes (verwacht 'JNXFILE\\0')".into()); }
    let major = rd_u16(b, 8);
    let minor = rd_u16(b, 10);
    if major != VERSION_MAJOR { return Err(format!("niet-ondersteunde containerversie {}.{} (ondersteund: {}.{})", major, minor, VERSION_MAJOR, VERSION_MINOR)); }
    let flags = rd_u32(b, 12);
    if flags & !KNOWN_FLAGS != 0 { return Err(format!("onbekende verplichte vlagbits in flags 0x{:x}", flags)); }
    let count = rd_u32(b, 16);
    if count > MAX_SECTIONS { return Err(format!("te veel secties ({})", count)); }
    let header_size = rd_u32(b, 20) as u64;
    let want_header = HEADER_FIXED as u64 + SECTION_ENTRY as u64 * count as u64;
    if header_size != want_header { return Err(format!("header_size {} komt niet overeen met 64 + 32 * secties ({})", header_size, want_header)); }
    let file_size = rd_u64(b, 24);
    if file_size != len { return Err(format!("file_size {} komt niet overeen met werkelijke grootte {}", file_size, len)); }
    if header_size > len { return Err("sectietabel valt buiten het bestand".into()); }
    let mut table = vec![0u8; SECTION_ENTRY * count as usize];
    file.read_exact(&mut table).map_err(|e| format!("kan {} niet lezen: {}", path, e))?;
    let mut secs: Vec<Section> = Vec::new();
    for i in 0..count as usize {
        let o = i * SECTION_ENTRY;
        let s = Section { kind: rd_u32(&table, o), flags: rd_u32(&table, o + 4), offset: rd_u64(&table, o + 8), size: rd_u64(&table, o + 16) };
        if rd_u64(&table, o + 24) != 0 { return Err(format!("sectie {}: gereserveerd veld is niet nul", i)); }
        if s.kind == 0 || s.kind > SEC_SIGNATURE { return Err(format!("sectie {}: onbekend sectietype {}", i, s.kind)); }
        if s.flags != 0 { return Err(format!("sectie {}: onbekende sectievlaggen", i)); }
        let end = s.offset.checked_add(s.size).ok_or_else(|| format!("sectie {}: offset + grootte loopt over", i))?;
        if s.offset < header_size || end > len { return Err(format!("sectie {}: valt buiten het bestand of overlapt de header", i)); }
        if s.offset % 8 != 0 { return Err(format!("sectie {}: offset is niet 8-byte uitgelijnd", i)); }
        for p in &secs {
            let pend = p.offset + p.size;
            if s.size > 0 && p.size > 0 && s.offset < pend && p.offset < end { return Err(format!("sectie {}: overlapt een andere sectie", i)); }
            if p.kind == s.kind { return Err(format!("sectie {}: dubbel sectietype {}", i, s.kind)); }
        }
        if s.kind == SEC_SIGNATURE && !(s.size == 32 || s.size == 33 || s.size == ED_SIG_SIZE) {
            return Err("handtekeningsectie moet 32 bytes (HMAC-SHA256), 33 bytes (algoritme 1 + HMAC-SHA256) of 97 bytes (algoritme 2 + Ed25519) zijn".into());
        }
        secs.push(s);
    }
    let digest = stream_sha256(&mut file, len, &zero_ranges(&secs, false)).map_err(|e| format!("kan {} niet lezen: {}", path, e))?;
    if !ct_eq(&hd[32..64], &digest) { return Err("SHA-256 checksum klopt niet: bestand is beschadigd of gemanipuleerd".into()); }
    let has_sig = secs.iter().any(|s| s.kind == SEC_SIGNATURE);
    if has_sig != (flags & FLAG_SIGNED != 0) { return Err("vlag SIGNED en aanwezigheid van de handtekeningsectie komen niet overeen".into()); }
    if secs.iter().any(|s| s.kind == SEC_GGUF) != (flags & FLAG_HAS_GGUF != 0) { return Err("vlag HAS_GGUF komt niet overeen met de secties".into()); }
    if secs.iter().any(|s| s.kind == SEC_WEIGHTS) != (flags & FLAG_HAS_WEIGHTS != 0) { return Err("vlag HAS_WEIGHTS komt niet overeen met de secties".into()); }
    if !secs.iter().any(|s| s.kind == SEC_SOURCE) { return Err("verplichte bronsectie (runtime-logica) ontbreekt".into()); }
    let mut c = Container { path: path.to_string(), file, len, flags, major, minor, secs };
    if has_sig { c.sig_alg()?; }
    if let Some(g) = c.section(SEC_GGUF).cloned() { validate_gguf_stream(&mut c.file, g.offset, g.size)?; }
    Ok(c)
}

fn manifest_digest(c: &mut Container) -> Result<[u8; 32], String> {
    let z = zero_ranges(&c.secs, true);
    stream_sha256(&mut c.file, c.len, &z).map_err(|e| format!("kan {} niet lezen: {}", c.path, e))
}

fn ed_message(manifest: &[u8; 32]) -> Vec<u8> { let mut m = SIG_DOMAIN.to_vec(); m.extend_from_slice(manifest); m }

fn load_key(key_file: Option<&str>, required: bool) -> Option<Vec<u8>> {
    let raw: Option<Vec<u8>> = if let Some(p) = key_file {
        match std::fs::read(p) { Ok(b) => Some(b), Err(e) => { eprintln!("jnx: kan sleutelbestand {} niet lezen: {}", p, e); exit(2); } }
    } else {
        std::env::var("JNX_SIGNING_KEY").ok().map(|s| s.into_bytes())
    };
    match raw {
        Some(mut k) => {
            while matches!(k.last(), Some(b'\n') | Some(b'\r')) { k.pop(); }
            if k.len() < 16 { eprintln!("jnx: sleutel is te kort (minimaal 16 bytes vereist)"); exit(1); }
            Some(k)
        }
        None => { if required { eprintln!("jnx: geen sleutel: geef --key-file <pad> of zet JNX_SIGNING_KEY"); exit(1); } None }
    }
}

/// Leest een 32-byte Ed25519-sleutel (ruw 32 bytes, of 64 hex-tekens).
fn read_key32(path: &str, wat: &str) -> Result<[u8; 32], String> {
    let b = std::fs::read(path).map_err(|e| format!("kan {} {} niet lezen: {}", wat, path, e))?;
    let mut k = [0u8; 32];
    if b.len() == 32 { k.copy_from_slice(&b); return Ok(k); }
    let t = String::from_utf8_lossy(&b);
    if let Some(v) = unhex(t.trim()) { if v.len() == 32 { k.copy_from_slice(&v); return Ok(k); } }
    Err(format!("{} {} moet 32 ruwe bytes of 64 hex-tekens bevatten", wat, path))
}

fn build(sections: Vec<(u32, Vec<u8>)>, key: Option<&[u8]>) -> Vec<u8> {
    let count = sections.len() as u32 + if key.is_some() { 1 } else { 0 };
    let header_size = HEADER_FIXED + SECTION_ENTRY * count as usize;
    let mut body: Vec<u8> = Vec::new();
    let mut table: Vec<(u32, u64, u64)> = Vec::new();
    let mut flags = 0u32;
    for (k, d) in &sections {
        while (header_size + body.len()) % 8 != 0 { body.push(0); }
        table.push((*k, (header_size + body.len()) as u64, d.len() as u64));
        body.extend_from_slice(d);
        if *k == SEC_GGUF { flags |= FLAG_HAS_GGUF; }
        if *k == SEC_WEIGHTS { flags |= FLAG_HAS_WEIGHTS; }
    }
    if key.is_some() {
        while (header_size + body.len()) % 8 != 0 { body.push(0); }
        table.push((SEC_SIGNATURE, (header_size + body.len()) as u64, 32));
        body.extend_from_slice(&[0u8; 32]);
        flags |= FLAG_SIGNED;
    }
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION_MAJOR.to_le_bytes());
    out.extend_from_slice(&VERSION_MINOR.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&(header_size as u32).to_le_bytes());
    out.extend_from_slice(&((header_size + body.len()) as u64).to_le_bytes());
    out.extend_from_slice(&[0u8; 32]);
    for (k, off, size) in &table {
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
    }
    out.extend_from_slice(&body);
    if let Some(key) = key {
        let secs: Vec<Section> = table.iter().map(|(k, o, s)| Section { kind: *k, flags: 0, offset: *o, size: *s }).collect();
        let mut c = out.clone();
        for x in c[32..64].iter_mut() { *x = 0; }
        for s in &secs { if s.kind == SEC_SIGNATURE { for x in c[s.offset as usize..(s.offset + s.size) as usize].iter_mut() { *x = 0; } } }
        let mac = hmac_sha256(key, &c);
        for (k, o, _) in &table { if *k == SEC_SIGNATURE { out[*o as usize..*o as usize + 32].copy_from_slice(&mac); } }
    }
    let mut c = out.clone();
    for x in c[32..64].iter_mut() { *x = 0; }
    let d = sha256(&c);
    out[32..64].copy_from_slice(&d);
    out
}

/// Leest alleen de indeling (sectietabel) van een net geschreven container; checksum is nog nul.
fn read_layout(path: &str) -> Result<Container, String> {
    let (mut file, len) = open_checked(path)?;
    let mut hd = [0u8; HEADER_FIXED];
    file.read_exact(&mut hd).map_err(|e| e.to_string())?;
    let count = rd_u32(&hd, 16);
    let mut table = vec![0u8; SECTION_ENTRY * count as usize];
    file.read_exact(&mut table).map_err(|e| e.to_string())?;
    let mut secs = Vec::new();
    for i in 0..count as usize {
        let o = i * SECTION_ENTRY;
        secs.push(Section { kind: rd_u32(&table, o), flags: 0, offset: rd_u64(&table, o + 8), size: rd_u64(&table, o + 16) });
    }
    Ok(Container { path: path.to_string(), file, len, flags: rd_u32(&hd, 12), major: rd_u16(&hd, 8), minor: rd_u16(&hd, 10), secs })
}

/// Herschrijft een container streaming naar een tijdelijk bestand: kopieert alle secties behalve de
/// handtekening en reserveert (optioneel) een nieuwe handtekeningsectie van sig_len nulbytes.
fn rewrite(c: &mut Container, sig_len: Option<u64>) -> Result<String, String> {
    let keep: Vec<Section> = c.secs.iter().filter(|s| s.kind != SEC_SIGNATURE).cloned().collect();
    let count = keep.len() as u32 + if sig_len.is_some() { 1 } else { 0 };
    let header_size = HEADER_FIXED as u64 + SECTION_ENTRY as u64 * count as u64;
    let mut table: Vec<(u32, u64, u64)> = Vec::new();
    let mut pos = header_size;
    let mut flags = 0u32;
    for s in &keep {
        pos = (pos + 7) / 8 * 8;
        table.push((s.kind, pos, s.size));
        pos += s.size;
        if s.kind == SEC_GGUF { flags |= FLAG_HAS_GGUF; }
        if s.kind == SEC_WEIGHTS { flags |= FLAG_HAS_WEIGHTS; }
    }
    if let Some(sl) = sig_len {
        pos = (pos + 7) / 8 * 8;
        table.push((SEC_SIGNATURE, pos, sl));
        pos += sl;
        flags |= FLAG_SIGNED;
    }
    let total = pos;
    let tmp = format!("{}.jnx-tmp-{}", c.path, std::process::id());
    let _ = std::fs::remove_file(&tmp);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    let mut out = opts.open(&tmp).map_err(|e| format!("kan {} niet schrijven: {}", tmp, e))?;
    let werr = |e: std::io::Error| format!("schrijffout in {}: {}", tmp, e);
    let mut hdr = Vec::new();
    hdr.extend_from_slice(&MAGIC);
    hdr.extend_from_slice(&c.major.to_le_bytes());
    hdr.extend_from_slice(&c.minor.to_le_bytes());
    hdr.extend_from_slice(&flags.to_le_bytes());
    hdr.extend_from_slice(&count.to_le_bytes());
    hdr.extend_from_slice(&(header_size as u32).to_le_bytes());
    hdr.extend_from_slice(&total.to_le_bytes());
    hdr.extend_from_slice(&[0u8; 32]);
    for (k, off, size) in &table {
        hdr.extend_from_slice(&k.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        hdr.extend_from_slice(&size.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
    }
    out.write_all(&hdr).map_err(werr)?;
    let mut written = header_size;
    let mut buf = vec![0u8; CHUNK];
    for (i, s) in keep.iter().enumerate() {
        let off = table[i].1;
        if off > written { out.write_all(&vec![0u8; (off - written) as usize]).map_err(werr)?; written = off; }
        c.file.seek(SeekFrom::Start(s.offset)).map_err(werr)?;
        let mut left = s.size;
        while left > 0 {
            let n = left.min(CHUNK as u64) as usize;
            c.file.read_exact(&mut buf[..n]).map_err(werr)?;
            out.write_all(&buf[..n]).map_err(werr)?;
            left -= n as u64;
        }
        written += s.size;
    }
    if total > written { out.write_all(&vec![0u8; (total - written) as usize]).map_err(werr)?; }
    out.flush().map_err(werr)?;
    Ok(tmp)
}

fn finish_rewrite(tmp: &str, dest: &str, sig_bytes: Option<&[u8]>) -> Result<(), String> {
    let mut nc = read_layout(tmp)?;
    if let Some(sb) = sig_bytes {
        let s = nc.section(SEC_SIGNATURE).cloned().ok_or("interne fout: handtekeningsectie ontbreekt")?;
        if s.size != sb.len() as u64 { return Err("interne fout: handtekeninglengte klopt niet".into()); }
        let mut f = std::fs::OpenOptions::new().write(true).open(tmp).map_err(|e| format!("kan {} niet openen: {}", tmp, e))?;
        f.seek(SeekFrom::Start(s.offset)).map_err(|e| e.to_string())?;
        f.write_all(sb).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
    }
    let z = zero_ranges(&nc.secs, false);
    let d = stream_sha256(&mut nc.file, nc.len, &z).map_err(|e| e.to_string())?;
    drop(nc);
    let mut f = std::fs::OpenOptions::new().write(true).open(tmp).map_err(|e| format!("kan {} niet openen: {}", tmp, e))?;
    f.seek(SeekFrom::Start(32)).map_err(|e| e.to_string())?;
    f.write_all(&d).map_err(|e| e.to_string())?;
    f.sync_all().map_err(|e| e.to_string())?;
    drop(f);
    std::fs::rename(tmp, dest).map_err(|e| { let _ = std::fs::remove_file(tmp); format!("kan {} niet vervangen: {}", dest, e) })
}

fn sidecar_path(p: &str) -> String { format!("{}.jxsig", p) }

fn sidecar_text(data: &[u8], key: Option<&[u8]>) -> String {
    let mut s = format!("JNXSIG1\nsha256 {}\n", hex(&sha256(data)));
    if let Some(k) = key { s.push_str(&format!("hmac-sha256 {}\n", hex(&hmac_sha256(k, data)))); }
    s
}

fn read_small(path: &str) -> Vec<u8> {
    match std::fs::read(path) { Ok(b) => b, Err(e) => { eprintln!("jnx: kan {} niet lezen: {}", path, e); exit(2); } }
}

fn write_streaming_container(out_path: &str, inputs: &[(u32, &str, u64)], key: Option<&[u8]>) -> Result<u64, String> {
    let count = inputs.len() as u32 + if key.is_some() { 1 } else { 0 };
    let header_size = (HEADER_FIXED + SECTION_ENTRY * count as usize) as u64;
    let mut table: Vec<(u32, u64, u64)> = Vec::with_capacity(count as usize);
    let mut cur = header_size;
    let mut flags = 0u32;
    for &(kind, _, sz) in inputs {
        let pad = (8 - (cur % 8)) % 8;
        cur = cur.checked_add(pad).ok_or("container-offset overflow")?;
        table.push((kind, cur, sz));
        cur = cur.checked_add(sz).ok_or("container-grootte overflow")?;
        if kind == SEC_GGUF { flags |= FLAG_HAS_GGUF; }
        if kind == SEC_WEIGHTS { flags |= FLAG_HAS_WEIGHTS; }
    }
    let mut sig_offset: Option<u64> = None;
    if key.is_some() {
        let pad = (8 - (cur % 8)) % 8;
        cur = cur.checked_add(pad).ok_or("container-offset overflow")?;
        sig_offset = Some(cur);
        table.push((SEC_SIGNATURE, cur, 32));
        cur = cur.checked_add(32).ok_or("container-grootte overflow")?;
        flags |= FLAG_SIGNED;
    }
    if cur > MAX_CONTAINER_BYTES { return Err("container overschrijdt de 64 GiB-limiet".into()); }

    // Header (64 bytes, checksum op [32..64] tijdelijk nullen) + sectietabel
    let mut hdr = Vec::with_capacity(header_size as usize);
    hdr.extend_from_slice(&MAGIC);
    hdr.extend_from_slice(&VERSION_MAJOR.to_le_bytes());
    hdr.extend_from_slice(&VERSION_MINOR.to_le_bytes());
    hdr.extend_from_slice(&flags.to_le_bytes());
    hdr.extend_from_slice(&count.to_le_bytes());
    hdr.extend_from_slice(&(header_size as u32).to_le_bytes());
    hdr.extend_from_slice(&cur.to_le_bytes());
    hdr.extend_from_slice(&[0u8; 32]);
    for &(kind, off, sz) in &table {
        hdr.extend_from_slice(&kind.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        hdr.extend_from_slice(&sz.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
    }

    let mut out = std::fs::OpenOptions::new()
        .read(true).write(true).create(true).truncate(true)
        .open(out_path)
        .map_err(|e| format!("kan {} niet schrijven: {}", out_path, e))?;

    let mut hasher = Sha256::new();
    let zeros = [0u8; 8];
    let mut pos: u64 = 0;

    out.write_all(&hdr).map_err(|e| format!("schrijffout: {}", e))?;
    hasher.update(&hdr);
    pos += hdr.len() as u64;

    let mut buf = [0u8; CHUNK];
    for (&(_, path, expected_sz), &(_, sec_off, _)) in inputs.iter().zip(table.iter()) {
        if sec_off > pos {
            let pad = (sec_off - pos) as usize;
            out.write_all(&zeros[..pad]).map_err(|e| format!("schrijffout: {}", e))?;
            hasher.update(&zeros[..pad]);
            pos += pad as u64;
        }
        let mut f = File::open(path).map_err(|e| format!("kan {} niet lezen: {}", path, e))?;
        let mut copied: u64 = 0;
        loop {
            let n = f.read(&mut buf).map_err(|e| format!("leesfout op {}: {}", path, e))?;
            if n == 0 { break; }
            out.write_all(&buf[..n]).map_err(|e| format!("schrijffout: {}", e))?;
            hasher.update(&buf[..n]);
            copied += n as u64;
            pos += n as u64;
        }
        if copied != expected_sz {
            return Err(format!("bestand {} veranderde van grootte tijdens streaming pack", path));
        }
    }

    if let (Some(k), Some(soff)) = (key, sig_offset) {
        if soff > pos {
            let pad = (soff - pos) as usize;
            out.write_all(&zeros[..pad]).map_err(|e| format!("schrijffout: {}", e))?;
            hasher.update(&zeros[..pad]);
            pos += pad as u64;
        }
        let sig_zero = [0u8; 32];
        out.write_all(&sig_zero).map_err(|e| format!("schrijffout: {}", e))?;
        hasher.update(&sig_zero);
        let _ = pos;
        let _manifest = hasher.finish();
        // Bereken HMAC-SHA256 streaming over bestand met checksum en signature genuld (identiek aan stream_hmac)
        let z = vec![(32u64, 32u64), (soff, 32u64)];
        let mac = stream_hmac(&mut out, cur, &z, k).map_err(|e| format!("HMAC-fout: {}", e))?;
        out.seek(SeekFrom::Start(soff)).map_err(|e| e.to_string())?;
        out.write_all(&mac).map_err(|e| e.to_string())?;
        let checksum = stream_sha256(&mut out, cur, &[(32, 32)]).map_err(|e| format!("SHA-256-fout: {}", e))?;
        out.seek(SeekFrom::Start(32)).map_err(|e| e.to_string())?;
        out.write_all(&checksum).map_err(|e| e.to_string())?;
    } else {
        let checksum = hasher.finish();
        out.seek(SeekFrom::Start(32)).map_err(|e| e.to_string())?;
        out.write_all(&checksum).map_err(|e| e.to_string())?;
    }
    out.sync_all().map_err(|e| e.to_string())?;
    Ok(cur)
}

/// jnx pack <bron.jnx> -o <uit.jnx> [--weights <bin>] [--gguf <model.gguf>] [--profile <profiel>] [--key-file <pad>] [--force]
pub fn cmd_pack(args: &[String]) -> ! {
    let mut pos: Vec<&str> = Vec::new();
    let mut out: Option<&str> = None;
    let mut weights: Option<&str> = None;
    let mut gguf: Option<&str> = None;
    let mut profile: Option<&str> = None;
    let mut key_file: Option<&str> = None;
    let mut sign = false;
    let mut force = false;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let slot = |i: &mut usize| -> &str { *i += 1; match args.get(*i) { Some(v) => v.as_str(), None => { eprintln!("jnx pack: waarde ontbreekt na {}", a); exit(2); } } };
        match a {
            "-o" => out = Some(slot(&mut i)),
            "--weights" => weights = Some(slot(&mut i)),
            "--gguf" => gguf = Some(slot(&mut i)),
            "--profile" => profile = Some(slot(&mut i)),
            "--key-file" => { key_file = Some(slot(&mut i)); sign = true; }
            "--sign" => sign = true,
            "--force" => force = true,
            _ if a.starts_with('-') => { eprintln!("jnx pack: onbekende optie {}", a); exit(2); }
            _ => pos.push(a),
        }
        i += 1;
    }
    if pos.len() != 1 || out.is_none() { eprintln!("gebruik: jnx pack <bron.jnx> -o <uit.jnx> [--weights <bin>] [--gguf <model.gguf>] [--profile <bestand>] [--sign] [--key-file <pad>] [--force]"); exit(2); }
    let o = out.unwrap_or("");
    if let Err(e) = crate::validate_output_path(o, force) { eprintln!("jnx pack: {}", e); exit(1); }

    // Valideer bronbestand (<= 16 MiB, geen NUL, geldige UTF-8)
    let src_meta = match std::fs::metadata(pos[0]) { Ok(m) => m, Err(e) => { eprintln!("jnx pack: kan {} niet lezen: {}", pos[0], e); exit(2); } };
    if src_meta.len() > crate::MAX_SOURCE_BYTES { eprintln!("jnx pack: {}: bron is groter dan de 16 MB-limiet", pos[0]); exit(1); }
    let src = read_small(pos[0]);
    if src.contains(&0) { eprintln!("jnx pack: {}: bron bevat een NUL-byte", pos[0]); exit(1); }
    if std::str::from_utf8(&src).is_err() { eprintln!("jnx pack: {}: bron is geen geldige UTF-8", pos[0]); exit(1); }
    let mut inputs: Vec<(u32, &str, u64)> = vec![(SEC_SOURCE, pos[0], src.len() as u64)];
    drop(src);

    if let Some(w) = weights {
        let sz = match std::fs::metadata(w) { Ok(m) => m.len(), Err(e) => { eprintln!("jnx pack: kan {} niet lezen: {}", w, e); exit(2); } };
        inputs.push((SEC_WEIGHTS, w, sz));
    }
    if let Some(g) = gguf {
        let mut gf = match File::open(g) { Ok(f) => f, Err(e) => { eprintln!("jnx pack: kan {} niet lezen: {}", g, e); exit(2); } };
        let sz = match gf.metadata() { Ok(m) => m.len(), Err(e) => { eprintln!("jnx pack: kan {} niet lezen: {}", g, e); exit(2); } };
        if let Err(e) = validate_gguf_stream(&mut gf, 0, sz) { eprintln!("jnx pack: {}: {}", g, e); exit(1); }
        inputs.push((SEC_GGUF, g, sz));
    }
    if let Some(p) = profile {
        let sz = match std::fs::metadata(p) { Ok(m) => m.len(), Err(e) => { eprintln!("jnx pack: kan {} niet lezen: {}", p, e); exit(2); } };
        inputs.push((SEC_PROFILE, p, sz));
    }
    let key = if sign { load_key(key_file, true) } else { None };
    match write_streaming_container(o, &inputs, key.as_deref()) {
        Ok(total) => {
            println!("{}: container geschreven ({} bytes, {})", o, total, if key.is_some() { "met HMAC-SHA256-handtekening" } else { "zonder handtekening" });
            exit(0)
        }
        Err(e) => { let _ = std::fs::remove_file(o); eprintln!("jnx pack: {}", e); exit(2); }
    }
}

/// jnx sign <bestand> [--key-file <pad>] [--checksum-only] [--ed25519 <privesleutel>]
pub fn cmd_sign(args: &[String]) -> ! {
    let mut file: Option<&str> = None;
    let mut key_file: Option<&str> = None;
    let mut ed_key: Option<&str> = None;
    let mut checksum_only = false;
    let mut force = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--key-file" => { i += 1; key_file = args.get(i).map(|s| s.as_str()); if key_file.is_none() { eprintln!("jnx sign: pad ontbreekt na --key-file"); exit(2); } }
            "--ed25519" => { i += 1; ed_key = args.get(i).map(|s| s.as_str()); if ed_key.is_none() { eprintln!("jnx sign: pad ontbreekt na --ed25519"); exit(2); } }
            "--checksum-only" => checksum_only = true,
            "--force" => force = true,
            a if a.starts_with('-') => { eprintln!("jnx sign: onbekende optie {}", a); exit(2); }
            a => { if file.is_some() { eprintln!("jnx sign: te veel bestanden"); exit(2); } file = Some(a); }
        }
        i += 1;
    }
    let file = match file { Some(f) => f, None => { eprintln!("gebruik: jnx sign <bestand.jnx> [--key-file <pad>] [--checksum-only] [--ed25519 <privesleutel>]"); exit(2); } };
    if ed_key.is_some() && (key_file.is_some() || checksum_only) { eprintln!("jnx sign: --ed25519 kan niet samen met --key-file of --checksum-only"); exit(2); }
    if file_is_container(file) {
        let mut c = match open_container(file) { Ok(c) => c, Err(e) => { eprintln!("jnx sign: {}: {}", file, e); exit(1); } };
        if let Some(kp) = ed_key {
            let seed = match read_key32(kp, "Ed25519-privesleutel") { Ok(k) => k, Err(e) => { eprintln!("jnx sign: {}", e); exit(1); } };
            let tmp = match rewrite(&mut c, Some(ED_SIG_SIZE)) { Ok(t) => t, Err(e) => { eprintln!("jnx sign: {}", e); exit(2); } };
            drop(c);
            let mut nc = match read_layout(&tmp) { Ok(v) => v, Err(e) => { let _ = std::fs::remove_file(&tmp); eprintln!("jnx sign: {}", e); exit(2); } };
            let m = match manifest_digest(&mut nc) { Ok(d) => d, Err(e) => { let _ = std::fs::remove_file(&tmp); eprintln!("jnx sign: {}", e); exit(2); } };
            drop(nc);
            let pk = crate::ed25519::public_key(&seed);
            let sg = crate::ed25519::sign(&seed, &ed_message(&m));
            let mut sb = vec![SIG_ALG_ED25519];
            sb.extend_from_slice(&pk);
            sb.extend_from_slice(&sg);
            if let Err(e) = finish_rewrite(&tmp, file, Some(&sb)) { eprintln!("jnx sign: {}", e); exit(2); }
            println!("{}: container ondertekend (SHA-256 + Ed25519, publieke sleutel {})", file, hex(&pk));
            exit(0)
        }
        let key = if checksum_only { None } else { load_key(key_file, false) };
        let tmp = match rewrite(&mut c, key.as_ref().map(|_| 32u64)) { Ok(t) => t, Err(e) => { eprintln!("jnx sign: {}", e); exit(2); } };
        drop(c);
        let mut sb: Option<Vec<u8>> = None;
        if let Some(k) = &key {
            let mut nc = match read_layout(&tmp) { Ok(v) => v, Err(e) => { let _ = std::fs::remove_file(&tmp); eprintln!("jnx sign: {}", e); exit(2); } };
            let z = zero_ranges(&nc.secs, true);
            let mac = match stream_hmac(&mut nc.file, nc.len, &z, k) { Ok(m) => m, Err(e) => { let _ = std::fs::remove_file(&tmp); eprintln!("jnx sign: {}", e); exit(2); } };
            sb = Some(mac.to_vec());
        }
        if let Err(e) = finish_rewrite(&tmp, file, sb.as_deref()) { eprintln!("jnx sign: {}", e); exit(2); }
        println!("{}: container ondertekend ({})", file, if key.is_some() { "SHA-256 + HMAC-SHA256" } else { "alleen SHA-256 checksum" });
        exit(0)
    }
    if ed_key.is_some() { eprintln!("jnx sign: --ed25519 werkt alleen op een single-file JNX-container (maak die eerst met 'jnx pack')"); exit(2); }
    let data = read_small(file);
    let key = if checksum_only { None } else { load_key(key_file, false) };
    let sp = sidecar_path(file);
    if let Err(e) = crate::validate_output_path(&sp, force) { eprintln!("jnx sign: {}", e); exit(1); }
    if let Err(e) = std::fs::write(&sp, sidecar_text(&data, key.as_deref())) { eprintln!("jnx sign: kan {} niet schrijven: {}", sp, e); exit(2); }
    println!("{}: geschreven ({})", sp, if key.is_some() { "SHA-256 + HMAC-SHA256" } else { "alleen SHA-256 checksum" });
    exit(0)
}

pub enum SigCheck { Valid(String), Invalid(String), Unchecked(String), Absent }

/// Controleert de handtekening van een geopende container.
pub fn check_signature(c: &mut Container, key: Option<&[u8]>, pubkey: Option<&[u8; 32]>) -> SigCheck {
    let alg = match c.sig_alg() { Ok(a) => a, Err(e) => return SigCheck::Invalid(e) };
    let s = match c.section(SEC_SIGNATURE).cloned() { Some(s) => s, None => return SigCheck::Absent };
    let data = match c.read_section(&s) { Ok(d) => d, Err(e) => return SigCheck::Invalid(format!("kan handtekening niet lezen: {}", e)) };
    match alg {
        SigAlg::None => SigCheck::Absent,
        SigAlg::HmacLegacy | SigAlg::HmacTagged => {
            let mac = if alg == SigAlg::HmacLegacy { &data[..] } else { &data[1..] };
            match key {
                Some(k) => {
                    let z = zero_ranges(&c.secs, true);
                    let want = match stream_hmac(&mut c.file, c.len, &z, k) { Ok(m) => m, Err(e) => return SigCheck::Invalid(format!("leesfout: {}", e)) };
                    if ct_eq(mac, &want) { SigCheck::Valid("HMAC-SHA256-handtekening geldig".into()) } else { SigCheck::Invalid("HMAC-SHA256-handtekening klopt niet".into()) }
                }
                None => SigCheck::Unchecked("HMAC-SHA256-handtekening aanwezig maar niet gecontroleerd (geen sleutel)".into()),
            }
        }
        SigAlg::Ed25519 => {
            let mut embedded = [0u8; 32]; embedded.copy_from_slice(&data[1..33]);
            let mut sg = [0u8; 64]; sg.copy_from_slice(&data[33..97]);
            match pubkey {
                Some(pk) => {
                    if !ct_eq(pk, &embedded) { return SigCheck::Invalid("Ed25519-handtekening is gemaakt met een andere publieke sleutel dan --pubkey".into()); }
                    let m = match manifest_digest(c) { Ok(d) => d, Err(e) => return SigCheck::Invalid(e) };
                    if crate::ed25519::verify(pk, &ed_message(&m), &sg) { SigCheck::Valid(format!("Ed25519-handtekening geldig (publieke sleutel {})", hex(pk))) }
                    else { SigCheck::Invalid("Ed25519-handtekening klopt niet".into()) }
                }
                None => SigCheck::Unchecked(format!("Ed25519-handtekening aanwezig maar niet gecontroleerd (geef --pubkey <bestand>; ingebedde sleutel {})", hex(&embedded))),
            }
        }
    }
}

/// jnx verify <bestand> [--key-file <pad>] [--require-signature] [--pubkey <publieke sleutel>]
pub fn cmd_verify(args: &[String]) -> ! {
    let mut file: Option<&str> = None;
    let mut key_file: Option<&str> = None;
    let mut pubkey_file: Option<&str> = None;
    let mut require_sig = false;
    let mut checksum_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--key-file" => { i += 1; key_file = args.get(i).map(|s| s.as_str()); if key_file.is_none() { eprintln!("jnx verify: pad ontbreekt na --key-file"); exit(2); } }
            "--pubkey" => { i += 1; pubkey_file = args.get(i).map(|s| s.as_str()); if pubkey_file.is_none() { eprintln!("jnx verify: pad ontbreekt na --pubkey"); exit(2); } }
            "--require-signature" => require_sig = true,
            "--checksum-only" => checksum_only = true,
            a if a.starts_with('-') => { eprintln!("jnx verify: onbekende optie {}", a); exit(2); }
            a => { if file.is_some() { eprintln!("jnx verify: te veel bestanden"); exit(2); } file = Some(a); }
        }
        i += 1;
    }
    let file = match file { Some(f) => f, None => { eprintln!("gebruik: jnx verify <bestand.jnx> [--key-file <pad>] [--pubkey <publieke sleutel>] [--require-signature]"); exit(2); } };
    let pubkey = pubkey_file.map(|p| match read_key32(p, "Ed25519-publieke sleutel") { Ok(k) => k, Err(e) => { eprintln!("jnx verify: {}", e); exit(1); } });
    if file_is_container(file) {
        let mut c = match open_container(file) { Ok(c) => c, Err(e) => { println!("{}: ONGELDIG: {}", file, e); exit(1); } };
        let key = if key_file.is_some() { load_key(key_file, true) } else if pubkey.is_none() { load_key(None, false) } else { None };
        let sig_txt = match check_signature(&mut c, key.as_deref(), pubkey.as_ref()) {
            SigCheck::Valid(t) => t,
            SigCheck::Invalid(t) => { println!("{}: ONGELDIG: {}", file, t); exit(1); }
            SigCheck::Unchecked(t) => {
                if require_sig { println!("{}: ONGELDIG: handtekening niet gecontroleerd ({})", file, t); exit(1); }
                if !checksum_only {
                    println!("{}: NIET GECONTROLEERD: SHA-256 klopt, maar {} (geef --pubkey/--key-file om te verifiëren, of --checksum-only om alleen de checksum te controleren)", file, t);
                    exit(3);
                }
                format!("{} (alleen checksum gevraagd via --checksum-only)", t)
            }
            SigCheck::Absent => { if require_sig { println!("{}: ONGELDIG: handtekening vereist maar afwezig", file); exit(1); } "geen handtekening".into() }
        };
        let list = c.secs.iter().map(|s| format!("{}({} B)", kind_name(s.kind), s.size)).collect::<Vec<_>>().join(", ");
        println!("{}: GELDIG: SHA-256 klopt; {}; secties: {}", file, sig_txt, list);
        exit(0)
    }
    if pubkey.is_some() { println!("{}: ONGELDIG: --pubkey werkt alleen op een single-file JNX-container", file); exit(1); }
    let data = read_small(file);
    let sp = sidecar_path(file);
    let txt = match std::fs::read_to_string(&sp) { Ok(t) => t, Err(_) => { println!("{}: ONGELDIG: geen handtekeningbestand {} gevonden", file, sp); exit(1); } };
    let mut want_sha: Option<Vec<u8>> = None;
    let mut want_mac: Option<Vec<u8>> = None;
    let mut lines = txt.lines();
    if lines.next() != Some("JNXSIG1") { println!("{}: ONGELDIG: onbekend formaat van {}", file, sp); exit(1); }
    for l in lines {
        if let Some(h) = l.strip_prefix("sha256 ") { want_sha = unhex(h); }
        else if let Some(h) = l.strip_prefix("hmac-sha256 ") { want_mac = unhex(h); }
        else if !l.trim().is_empty() { println!("{}: ONGELDIG: onbekende regel in {}", file, sp); exit(1); }
    }
    match want_sha { Some(w) if ct_eq(&w, &sha256(&data)) => {} _ => { println!("{}: ONGELDIG: SHA-256 checksum klopt niet: bestand is beschadigd of gemanipuleerd", file); exit(1); } }
    let mut sig_txt = "geen handtekening";
    if let Some(w) = want_mac {
        match load_key(key_file, require_sig) {
            Some(k) => { if !ct_eq(&w, &hmac_sha256(&k, &data)) { println!("{}: ONGELDIG: HMAC-SHA256-handtekening klopt niet", file); exit(1); } sig_txt = "HMAC-SHA256-handtekening geldig"; }
            None => { sig_txt = "handtekening aanwezig maar niet gecontroleerd (geen sleutel)"; }
        }
    } else if require_sig { println!("{}: ONGELDIG: handtekening vereist maar afwezig", file); exit(1); }
    if require_sig && sig_txt.starts_with("handtekening aanwezig") { println!("{}: ONGELDIG: handtekening niet gecontroleerd", file); exit(1); }
    println!("{}: GELDIG: SHA-256 klopt; {}", file, sig_txt);
    exit(0)
}

/// jnx unpack <container.jnx> --list
pub fn cmd_unpack(args: &[String]) -> ! {
    let file = match args.first() { Some(f) => f.as_str(), None => { eprintln!("gebruik: jnx unpack <container.jnx> --list"); exit(2); } };
    match open_container(file) {
        Ok(c) => {
            println!("container {} versie {}.{} flags 0x{:x}", file, c.major, c.minor, c.flags);
            for s in &c.secs { println!("  sectie {:<12} offset {:>8} grootte {:>8}", kind_name(s.kind), s.offset, s.size); }
            exit(0)
        }
        Err(e) => { println!("{}: ONGELDIG: {}", file, e); exit(1) }
    }
}

fn write_private(path: &str, data: &[u8]) -> std::io::Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
    let mut f = opts.open(path)?;
    f.write_all(data)?;
    f.sync_all()
}

/// jnx keygen <pad>: schrijft een nieuwe Ed25519-privesleutel (32 bytes, 0600 op Unix) en <pad>.pub.
pub fn cmd_keygen(args: &[String]) -> ! {
    if args.len() != 1 || args[0].starts_with('-') { eprintln!("gebruik: jnx keygen <pad>"); exit(2); }
    let path = &args[0];
    let pubp = format!("{}.pub", path);
    if std::path::Path::new(path).symlink_metadata().is_ok() || std::path::Path::new(&pubp).symlink_metadata().is_ok() { eprintln!("jnx keygen: {} of {} bestaat al; weiger te overschrijven", path, pubp); exit(1); }
    let mut seed = [0u8; 32];
    #[cfg(unix)]
    {
        if let Err(e) = File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut seed)) { eprintln!("jnx keygen: kan geen toeval uit /dev/urandom lezen: {}", e); exit(2); }
    }
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        extern "system" { fn BCryptGenRandom(alg: *mut core::ffi::c_void, buf: *mut u8, len: u32, flags: u32) -> i32; }
        let st = unsafe { BCryptGenRandom(std::ptr::null_mut(), seed.as_mut_ptr(), 32, 2) };
        if st != 0 { eprintln!("jnx keygen: BCryptGenRandom mislukt ({})", st); exit(2); }
    }
    #[cfg(not(any(unix, windows)))]
    { eprintln!("jnx keygen: geen veilige toevalsbron op dit platform"); exit(2); }
    let pk = crate::ed25519::public_key(&seed);
    if let Err(e) = write_private(path, &seed) { eprintln!("jnx keygen: kan {} niet schrijven: {}", path, e); exit(2); }
    if let Err(e) = std::fs::write(&pubp, pk) { let _ = std::fs::remove_file(path); eprintln!("jnx keygen: kan {} niet schrijven: {}", pubp, e); exit(2); }
    println!("{}: Ed25519-privesleutel geschreven (0600 op Unix); publieke sleutel {} in {}", path, hex(&pk), pubp);
    exit(0)
}

pub enum RunSource { Ok(Vec<u8>, String), Refused(String), Invalid(String) }

/// Leest de bron uit een container voor jnx run: integriteit, verplichte handtekeningcontrole,
/// bronlimiet en NUL-controle.
pub fn source_for_run(path: &str, allow_unsigned: bool, key_file: Option<&str>, pubkey_file: Option<&str>, max_source: u64) -> RunSource {
    let mut c = match open_container(path) { Ok(c) => c, Err(e) => return RunSource::Invalid(e) };
    let pubkey = match pubkey_file { Some(p) => match read_key32(p, "Ed25519-publieke sleutel") { Ok(k) => Some(k), Err(e) => return RunSource::Refused(e) }, None => None };
    let key: Option<Vec<u8>> = if let Some(p) = key_file {
        match std::fs::read(p) {
            Ok(mut k) => { while matches!(k.last(), Some(b'\n') | Some(b'\r')) { k.pop(); } if k.len() < 16 { return RunSource::Refused("sleutel is te kort (minimaal 16 bytes vereist)".into()); } Some(k) }
            Err(e) => return RunSource::Refused(format!("kan sleutelbestand {} niet lezen: {}", p, e)),
        }
    } else { None };
    let status = match check_signature(&mut c, key.as_deref(), pubkey.as_ref()) {
        SigCheck::Valid(t) => t,
        SigCheck::Invalid(t) => return RunSource::Invalid(t),
        SigCheck::Absent => {
            if !allow_unsigned { return RunSource::Refused("container is niet ondertekend; onderteken hem of gebruik --allow-unsigned (alleen voor lokale ontwikkeling)".into()); }
            "niet ondertekend, toegestaan via --allow-unsigned".into()
        }
        SigCheck::Unchecked(t) => {
            if !allow_unsigned { return RunSource::Refused(format!("{}; geef de sleutel of gebruik --allow-unsigned (alleen voor lokale ontwikkeling)", t)); }
            format!("{}, toegestaan via --allow-unsigned", t)
        }
    };
    let s = match c.section(SEC_SOURCE).cloned() { Some(s) => s, None => return RunSource::Invalid("bronsectie ontbreekt".into()) };
    if s.size > max_source { return RunSource::Invalid(format!("bronsectie is {} bytes, groter dan de 16 MB-limiet ({})", s.size, max_source)); }
    let src = match c.read_section(&s) { Ok(v) => v, Err(e) => return RunSource::Invalid(format!("kan bronsectie niet lezen: {}", e)) };
    if let Some(p) = src.iter().position(|b| *b == 0) { return RunSource::Invalid(format!("bronsectie bevat een NUL-byte op positie {}", p)); }
    if std::str::from_utf8(&src).is_err() { return RunSource::Invalid("bronsectie is geen geldige UTF-8".into()); }
    RunSource::Ok(src, status)
}

#[cfg(test)]
mod fuzz_tests {
    use super::*;
    use std::io::Write;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(2685821657736338717u64)
        }
    }

    fn make_valid_gguf() -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(b"GGUF");
        v.extend_from_slice(&3u32.to_le_bytes());
        v.extend_from_slice(&1u64.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(b"w0");
        v.extend_from_slice(&2u32.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(&2u64.to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        while v.len() % 32 != 0 { v.push(0); }
        v.extend_from_slice(&[0u8; 16]);
        v
    }

    fn mutate(rng: &mut Rng, buf: &mut Vec<u8>) {
        let mode = rng.next() % 7;
        if buf.is_empty() {
            let n = ((rng.next() % 64) + 1) as usize;
            for _ in 0..n { buf.push((rng.next() & 0xFF) as u8); }
            return;
        }
        match mode {
            0 => {
                let n = ((rng.next() % 4) + 1) as usize;
                for _ in 0..n {
                    let pos = (rng.next() as usize) % buf.len();
                    buf[pos] ^= 1u8 << (rng.next() & 7);
                }
            }
            1 => {
                let new_len = (rng.next() as usize) % buf.len();
                buf.truncate(new_len);
            }
            2 => {
                const VALS: [u64; 6] = [0, 1, 65537, 0x7FFF_FFFF, 0x8000_0000_0000_0000, u64::MAX];
                if buf.len() >= 8 {
                    let pos = (rng.next() as usize) % (buf.len() - 7);
                    let b = VALS[(rng.next() as usize) % VALS.len()].to_le_bytes();
                    buf[pos..pos + 8].copy_from_slice(&b);
                }
            }
            3 => {
                const VALS: [u32; 6] = [0, 3, 5, 99, 0x7FFF_FFFF, u32::MAX];
                if buf.len() >= 4 {
                    let pos = (rng.next() as usize) % (buf.len() - 3);
                    let b = VALS[(rng.next() as usize) % VALS.len()].to_le_bytes();
                    buf[pos..pos + 4].copy_from_slice(&b);
                }
            }
            4 => {
                let add = ((rng.next() % 64) + 1) as usize;
                if buf.len() + add <= 8192 {
                    for _ in 0..add { buf.push((rng.next() & 0xFF) as u8); }
                }
            }
            5 => {
                let pos = (rng.next() as usize) % buf.len();
                let n = (((rng.next() % 32) + 1) as usize).min(buf.len() - pos);
                let fill = if (rng.next() & 1) == 0 { 0x00 } else { 0xFF };
                for b in &mut buf[pos..pos + n] { *b = fill; }
            }
            _ => {
                buf.clear();
                let n = (rng.next() % 256) as usize;
                for _ in 0..n { buf.push((rng.next() & 0xFF) as u8); }
            }
        }
    }

    #[test]
    fn fuzz_gguf_and_container_5500_cases() -> Result<(), Box<dyn std::error::Error>> {
        let mut rng = Rng(0x4A4E_5852_5553_5431);
        let pid = std::process::id();
        let gguf_path = std::env::temp_dir().join(format!("jnx_rfuzz_gguf_{}.bin", pid)).to_string_lossy().into_owned();
        let cont_path = std::env::temp_dir().join(format!("jnx_rfuzz_cont_{}.jnx", pid)).to_string_lossy().into_owned();

        let seed_gguf = make_valid_gguf();
        {
            let mut f = File::create(&gguf_path)?;
            f.write_all(&seed_gguf)?;
            drop(f);
            let mut rf = File::open(&gguf_path)?;
            assert!(validate_gguf_stream(&mut rf, 0, seed_gguf.len() as u64).is_ok());
        }

        let hmac_key = b"0123456789abcdef0123456789abcdef";
        let seed_cont_hmac = build(
            vec![
                (SEC_SOURCE, b"fn main() { print(1) }".to_vec()),
                (SEC_GGUF, seed_gguf.clone()),
            ],
            Some(hmac_key),
        );

        let ed_priv = [0x42u8; 32];
        let ed_pub = crate::ed25519::public_key(&ed_priv);
        let seed_cont_ed = {
            let unsigned = build(
                vec![
                    (SEC_SOURCE, b"fn main() { print(2) }".to_vec()),
                    (SEC_GGUF, seed_gguf.clone()),
                ],
                None,
            );
            std::fs::write(&cont_path, &unsigned)?;
            let mut c = open_container(&cont_path).map_err(std::io::Error::other)?;
            let tmp = rewrite(&mut c, Some(ED_SIG_SIZE)).map_err(std::io::Error::other)?;
            let mut tc = read_layout(&tmp).map_err(std::io::Error::other)?;
            let m = manifest_digest(&mut tc).map_err(std::io::Error::other)?;
            let sig = crate::ed25519::sign(&ed_priv, &ed_message(&m));
            let mut sig_sec = Vec::with_capacity(ED_SIG_SIZE as usize);
            sig_sec.push(SIG_ALG_ED25519);
            sig_sec.extend_from_slice(&ed_pub);
            sig_sec.extend_from_slice(&sig);
            finish_rewrite(&tmp, &cont_path, Some(&sig_sec)).map_err(std::io::Error::other)?;
            let mut c2 = open_container(&cont_path).map_err(std::io::Error::other)?;
            assert!(matches!(check_signature(&mut c2, None, Some(&ed_pub)), SigCheck::Valid(_)));
            std::fs::read(&cont_path)?
        };

        let mut gguf_cases = 0u64;
        for i in 0..2500 {
            let mut buf = seed_gguf.clone();
            mutate(&mut rng, &mut buf);
            if i % 3 == 0 { mutate(&mut rng, &mut buf); }
            let mut f = File::create(&gguf_path)?;
            f.write_all(&buf)?;
            drop(f);
            let mut rf = File::open(&gguf_path)?;
            let _ = validate_gguf_stream(&mut rf, 0, buf.len() as u64);
            gguf_cases += 1;
        }

        let mut cont_cases = 0u64;
        for i in 0..3000 {
            let is_ed = i >= 1500;
            let orig = if is_ed { &seed_cont_ed } else { &seed_cont_hmac };
            let mut buf = orig.clone();
            mutate(&mut rng, &mut buf);
            if i % 3 == 0 { mutate(&mut rng, &mut buf); }
            let mutated = buf != *orig;
            std::fs::write(&cont_path, &buf)?;
            if let Ok(mut c) = open_container(&cont_path) {
                let sc = if is_ed {
                    check_signature(&mut c, None, Some(&ed_pub))
                } else {
                    check_signature(&mut c, Some(hmac_key), None)
                };
                if mutated {
                    assert!(!matches!(sc, SigCheck::Valid(_)), "gemuteerde container mocht geen geldige handtekening opleveren!");
                }
            }
            cont_cases += 1;
        }

        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_file(&cont_path);
        assert_eq!(gguf_cases + cont_cases, 5500);
        Ok(())
    }
}
