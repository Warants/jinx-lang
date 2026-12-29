// Windows: exclusieve tijdelijke map met een beschermde DACL (alleen de eigenaar), zero-dep Win32-FFI.
#[cfg(windows)]
mod win_temp {
    use core::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    #[repr(C)]
    struct SecurityAttributes { n_length: u32, lp_security_descriptor: *mut c_void, b_inherit_handle: i32 }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateDirectoryW(path: *const u16, attrs: *const SecurityAttributes) -> i32;
        fn GetFileAttributesW(path: *const u16) -> u32;
        fn LocalFree(mem: *mut c_void) -> *mut c_void;
        fn GetLastError() -> u32;
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl: *const u16, revision: u32, sd: *mut *mut c_void, size: *mut u32) -> i32;
    }
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
    const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;
    const ERROR_ALREADY_EXISTS: u32 = 183;

    fn wide(p: &Path) -> Vec<u16> { p.as_os_str().encode_wide().chain(std::iter::once(0)).collect() }
    fn wide_str(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }

    fn err(msg: String) -> std::io::Error { std::io::Error::new(std::io::ErrorKind::PermissionDenied, msg) }

    /// Controleert dat de basismap een per-gebruiker tempmap is: geen C:\\Windows\\Temp en geen reparse point.
    fn check_base(base: &Path) -> std::io::Result<()> {
        let norm = base.to_string_lossy().replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
        let win = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into()).replace('/', "\\").trim_end_matches('\\').to_ascii_lowercase();
        if norm == format!("{}\\temp", win) || norm.ends_with("\\windows\\temp") {
            return Err(err(format!("tijdelijke basismap {} is een gedeelde systeemmap; zet TMP/TEMP op een eigen map", base.display())));
        }
        let attrs = unsafe { GetFileAttributesW(wide(base).as_ptr()) };
        if attrs == INVALID_FILE_ATTRIBUTES { return Err(std::io::Error::last_os_error()); }
        if attrs & FILE_ATTRIBUTE_REPARSE_POINT != 0 { return Err(err(format!("tijdelijke basismap {} is een reparse point/symlink", base.display()))); }
        if std::fs::symlink_metadata(base).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
            return Err(err(format!("tijdelijke basismap {} is een symlink", base.display())));
        }
        Ok(())
    }

    /// Maakt de map exclusief aan met SDDL "D:P(A;OICI;FA;;;OW)": beschermde DACL, geen overerving, alleen eigenaar volledig.
    pub fn create_private_dir(base: &Path, path: &Path) -> std::io::Result<()> {
        check_base(base)?;
        unsafe {
            let mut sd: *mut c_void = std::ptr::null_mut();
            let sddl = wide_str("D:P(A;OICI;FA;;;OW)");
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.as_ptr(), 1, &mut sd, std::ptr::null_mut()) == 0 {
                return Err(std::io::Error::last_os_error());
            }
            let sa = SecurityAttributes { n_length: std::mem::size_of::<SecurityAttributes>() as u32, lp_security_descriptor: sd, b_inherit_handle: 0 };
            let ok = CreateDirectoryW(wide(path).as_ptr(), &sa);
            let e = GetLastError();
            LocalFree(sd);
            if ok == 0 {
                if e == ERROR_ALREADY_EXISTS { return Err(std::io::Error::new(std::io::ErrorKind::AlreadyExists, "map bestaat al")); }
                return Err(std::io::Error::from_raw_os_error(e as i32));
            }
        }
        Ok(())
    }
}
