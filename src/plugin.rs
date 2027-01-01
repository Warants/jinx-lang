// W1: veilig plugin-/bibliotheekladen (defensief).
//
// Regels vóór het laden van een gedeelde bibliotheek (.so/.dylib/.dll):
// 1. het pad moet absoluut zijn (relatieve paden zoals `./build/lib.so` of kale namen zoals
//    `plugin.dll` worden geweigerd, zodat de zoekvolgorde van de huidige werkmap geen rol speelt);
// 2. het pad moet gecanoniseerd zijn: `canonicalize(pad)` moet exact gelijk zijn aan het opgegeven
//    pad, dus geen `.`/`..`, geen dubbele scheidingstekens en geen symlink in enig paddeel;
// 3. het laatste paddeel mag geen symlink zijn (Unix: `symlink_metadata` + openen met `O_NOFOLLOW`);
//    op Windows worden reparse points (symlink/junction) via `FILE_ATTRIBUTE_REPARSE_POINT` geweigerd;
// 4. het moet een gewoon bestand zijn;
// 5. de SHA-256 van de inhoud (gelezen via het geopende bestand, streaming in blokken van 64 KiB)
//    moet exact overeenkomen met de opgegeven hash-pin (`--sha256 <hex>`); zonder pin wordt niets geladen.
//
// Windows (gedocumenteerd en geïmplementeerd onder `cfg(windows)`, niet live getest op de Linux-box):
// laden met `LoadLibraryExW(pad, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32)`,
// zodat noch de huidige werkmap noch PATH in de zoekvolgorde voor afhankelijkheden zit.
use crate::sha256::{ct_eq, hex, unhex, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

/// `O_NOFOLLOW` per Unix-platform.
#[cfg(any(target_os = "linux", target_os = "android"))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd", target_os = "dragonfly"))]
const O_NOFOLLOW: i32 = 0x0100;
#[cfg(all(unix, not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd", target_os = "dragonfly"))))]
const O_NOFOLLOW: i32 = 0;

#[cfg(windows)]
pub const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
#[cfg(windows)]
pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(lpLibFileName: *const u16, hFile: *mut core::ffi::c_void, dwFlags: u32) -> *mut core::ffi::c_void;
    fn FreeLibrary(hLibModule: *mut core::ffi::c_void) -> i32;
}

/// Geladen bibliotheek. Op Windows wordt de module bij Drop weer vrijgegeven.
pub struct PluginHandle {
    #[cfg(windows)]
    module: *mut core::ffi::c_void,
    #[cfg(not(windows))]
    _private: (),
}

#[cfg(windows)]
impl Drop for PluginHandle {
    fn drop(&mut self) {
        if !self.module.is_null() { unsafe { FreeLibrary(self.module); } }
    }
}

fn open_nofollow(p: &Path) -> std::io::Result<File> {
    let mut o = std::fs::OpenOptions::new();
    o.read(true);
    #[cfg(unix)]
    o.custom_flags(O_NOFOLLOW);
    o.open(p)
}

/// Controleert pad en hash-pin. Geeft bij succes het geopende (en gecontroleerde) bestand terug.
pub fn verify_plugin(path: &str, sha256_pin: &str) -> Result<File, String> {
    let p = Path::new(path);
    if !p.is_absolute() {
        return Err(format!("plugin-pad '{}' is relatief; alleen een absoluut, gecanoniseerd pad is toegestaan", path));
    }
    let pin = match unhex(sha256_pin.trim()) {
        Some(v) if v.len() == 32 => v,
        _ => return Err("ongeldige SHA-256-pin: verwacht 64 hexadecimale tekens".into()),
    };
    let meta = std::fs::symlink_metadata(p).map_err(|e| format!("plugin-pad '{}' niet leesbaar: {}", path, e))?;
    if meta.file_type().is_symlink() {
        return Err(format!("plugin-pad '{}' is een symlink; symlinks worden geweigerd", path));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(format!("plugin-pad '{}' is een reparse point (symlink/junction); geweigerd", path));
        }
    }
    let real: PathBuf = std::fs::canonicalize(p).map_err(|e| format!("plugin-pad '{}' kan niet worden gecanoniseerd: {}", path, e))?;
    if real.as_os_str() != p.as_os_str() {
        return Err(format!("plugin-pad '{}' is niet gecanoniseerd (canoniek: '{}'); symlinks, '.' en '..' worden geweigerd", path, real.display()));
    }
    if !meta.is_file() {
        return Err(format!("plugin-pad '{}' is geen gewoon bestand", path));
    }
    let mut f = open_nofollow(p).map_err(|e| format!("plugin '{}' kan niet worden geopend (O_NOFOLLOW): {}", path, e))?;
    let fm = f.metadata().map_err(|e| format!("plugin '{}': metadata niet leesbaar: {}", path, e))?;
    if !fm.is_file() {
        return Err(format!("plugin-pad '{}' is geen gewoon bestand", path));
    }
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("plugin '{}' leesfout: {}", path, e))?;
        if n == 0 { break; }
        h.update(&buf[..n]);
    }
    let got = h.finish();
    if !ct_eq(&got, &pin) {
        return Err(format!("SHA-256 van plugin '{}' komt niet overeen met de pin (berekend {}, verwacht {}); laden geweigerd", path, hex(&got), hex(&pin)));
    }
    Ok(f)
}

/// Verifieert en laadt daarna pas de bibliotheek. Op Unix wordt niet via `dlopen` geladen door de
/// compiler zelf (geen libc-koppeling nodig voor `plugin-verify`); de C11-lader
/// `runtime/jx_plugin_load.c` doet dezelfde controles en laadt vervolgens via `/proc/self/fd/<fd>`
/// (Linux) het al gecontroleerde bestand. Op Windows wordt `LoadLibraryExW` met veilige zoekvlaggen gebruikt.
pub fn load_plugin(path: &str, sha256_pin: &str) -> Result<PluginHandle, String> {
    let _f = verify_plugin(path, sha256_pin)?;
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = Path::new(path).as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let m = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if m.is_null() { return Err(format!("LoadLibraryExW kon '{}' niet laden", path)); }
        return Ok(PluginHandle { module: m });
    }
    #[cfg(not(windows))]
    {
        Ok(PluginHandle { _private: () })
    }
}

/// `jinx plugin-verify <absoluut-pad> --sha256 <hex>` en `jinx plugin-hash <absoluut-pad>`.
pub fn cmd_plugin(cmd: &str, args: &[String]) -> ! {
    use std::process::exit;
    let mut path: Option<&str> = None;
    let mut pin: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--sha256" {
            i += 1;
            match args.get(i) { Some(v) if pin.is_none() => pin = Some(v.as_str()), _ => { eprintln!("jinx {}: --sha256 verwacht één hexadecimale waarde", cmd); exit(2); } }
        } else if let Some(v) = a.strip_prefix("--sha256=") {
            if pin.is_some() { eprintln!("jinx {}: --sha256 dubbel opgegeven", cmd); exit(2); }
            pin = Some(v);
        } else if a.starts_with('-') || path.is_some() {
            eprintln!("gebruik: jinx plugin-verify <absoluut-pad> --sha256 <hex>\n        jinx plugin-hash <absoluut-pad>");
            exit(2);
        } else {
            path = Some(a);
        }
        i += 1;
    }
    let path = match path { Some(p) => p, None => { eprintln!("gebruik: jinx plugin-verify <absoluut-pad> --sha256 <hex>\n        jinx plugin-hash <absoluut-pad>"); exit(2); } };
    if cmd == "plugin-hash" {
        // Alleen de hash van een absoluut, gecanoniseerd, niet-symlink bestand tonen (zelfde padregels).
        if !Path::new(path).is_absolute() { eprintln!("jinx plugin-hash: plugin-pad '{}' is relatief; alleen een absoluut, gecanoniseerd pad is toegestaan", path); exit(1); }
        let meta = match std::fs::symlink_metadata(path) { Ok(m) => m, Err(e) => { eprintln!("jinx plugin-hash: {}", e); exit(1); } };
        if meta.file_type().is_symlink() || !meta.is_file() { eprintln!("jinx plugin-hash: '{}' is een symlink of geen gewoon bestand", path); exit(1); }
        if std::fs::canonicalize(path).map(|r| r.as_os_str() != std::ffi::OsStr::new(path)).unwrap_or(true) { eprintln!("jinx plugin-hash: '{}' is niet gecanoniseerd", path); exit(1); }
        let mut f = match open_nofollow(Path::new(path)) { Ok(f) => f, Err(e) => { eprintln!("jinx plugin-hash: {}", e); exit(1); } };
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            match f.read(&mut buf) { Ok(0) => break, Ok(n) => h.update(&buf[..n]), Err(e) => { eprintln!("jinx plugin-hash: leesfout: {}", e); exit(1); } }
        }
        println!("{}", hex(&h.finish()));
        exit(0);
    }
    let pin = match pin { Some(p) => p, None => { eprintln!("jinx plugin-verify: hash-pin ontbreekt; geef --sha256 <hex> op (zonder pin wordt een plugin nooit geaccepteerd)"); exit(1); } };
    match load_plugin(path, pin) {
        Ok(_h) => { println!("plugin {}: GELDIG (absoluut, gecanoniseerd, geen symlink, SHA-256 komt overeen met de pin)", path); exit(0); }
        Err(e) => { eprintln!("jinx plugin-verify: geweigerd: {}", e); exit(1); }
    }
}
