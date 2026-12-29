// Uitvoeringslimieten voor jinx run: timeout, eigen procesgroep, rlimits (Unix) en Job Object (Windows).
// Zero-dep: alleen std + directe libc/Win32-FFI.
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct Limits {
    /// Wandklok-timeout in seconden; 0 = uit.
    pub timeout_s: u64,
    /// Geheugenlimiet (adresruimte) in MiB; 0 = uit.
    pub max_mem_mb: u64,
    /// true bij --debug (ASan reserveert enorme virtuele adresruimte; RLIMIT_AS wordt dan niet gezet).
    pub debug: bool,
}

pub const DEFAULT_TIMEOUT_S: u64 = 30;
// 16 GiB: ruim boven de grootste region in de voorbeelden (2 GB) plus runtime-overhead; instelbaar via --max-mem-mb.
pub const DEFAULT_MAX_MEM_MB: u64 = 16384;
/// Maximale grootte van een door het programma geschreven bestand (1 GiB).
const MAX_FSIZE_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_OPEN_FILES: u64 = 256;

pub enum RunOutcome { Exited(ExitStatus), Timeout, Failed(String) }

#[cfg(unix)]
mod sys {
    use super::*;
    use std::os::unix::process::CommandExt;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rlimit { cur: u64, max: u64 }

    extern "C" {
        fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
        fn setpgid(pid: i32, pgid: i32) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
    }
    #[cfg(target_os = "linux")]
    extern "C" { fn prctl(option: i32, a2: u64, a3: u64, a4: u64, a5: u64) -> i32; }

    const RLIMIT_CPU: i32 = 0;
    const RLIMIT_FSIZE: i32 = 1;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const RLIMIT_NOFILE: i32 = 7;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const RLIMIT_NOFILE: i32 = 8;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const RLIMIT_AS: i32 = 9;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const RLIMIT_AS: i32 = 5;
    const SIGKILL: i32 = 9;

    fn set_limit(res: i32, value: u64) -> Result<(), String> {
        unsafe {
            let mut cur = Rlimit { cur: 0, max: 0 };
            if getrlimit(res, &mut cur) != 0 { return Err(format!("getrlimit({}) mislukt", res)); }
            // Nooit een bestaande hardere limiet versoepelen.
            let v = if cur.max != u64::MAX && value > cur.max { cur.max } else { value };
            let r = Rlimit { cur: v, max: v };
            if setrlimit(res, &r) != 0 { return Err(format!("setrlimit({}) mislukt", res)); }
        }
        Ok(())
    }

    pub fn prepare(cmd: &mut Command, lim: &Limits) {
        let lim = *lim;
        unsafe {
            cmd.pre_exec(move || {
                if setpgid(0, 0) != 0 { return Err(std::io::Error::last_os_error()); }
                let fail = |m: String| std::io::Error::new(std::io::ErrorKind::Other, m);
                if lim.max_mem_mb > 0 && !lim.debug {
                    set_limit(RLIMIT_AS, lim.max_mem_mb.saturating_mul(1024 * 1024)).map_err(fail)?;
                }
                if lim.timeout_s > 0 {
                    // CPU-tijd: timeout + 1 s speling; de wandklok-timeout blijft leidend.
                    set_limit(RLIMIT_CPU, lim.timeout_s.saturating_add(1)).map_err(fail)?;
                }
                set_limit(RLIMIT_NOFILE, MAX_OPEN_FILES).map_err(fail)?;
                set_limit(RLIMIT_FSIZE, MAX_FSIZE_BYTES).map_err(fail)?;
                #[cfg(target_os = "linux")]
                {
                    const PR_SET_NO_NEW_PRIVS: i32 = 38;
                    if prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 { return Err(std::io::Error::last_os_error()); }
                }
                Ok(())
            });
        }
    }

    pub fn kill_tree(child: &mut Child) {
        let pid = child.id() as i32;
        unsafe { kill(-pid, SIGKILL); }
        let _ = child.kill();
    }

    pub struct Job;
    pub fn attach_job(_child: &Child, _lim: &Limits) -> Result<Job, String> { Ok(Job) }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use core::ffi::c_void;
    type Handle = *mut c_void;

    #[repr(C)]
    struct BasicLimit {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    struct IoCounters { c: [u64; 6] }
    #[repr(C)]
    struct ExtendedLimit {
        basic: BasicLimit,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }
    const JOB_OBJECT_LIMIT_PROCESS_TIME: u32 = 0x0000_0002;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION: i32 = 9;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> Handle;
        fn SetInformationJobObject(job: Handle, class: i32, info: *mut c_void, len: u32) -> i32;
        fn AssignProcessToJobObject(job: Handle, process: Handle) -> i32;
        fn TerminateJobObject(job: Handle, code: u32) -> i32;
        fn CloseHandle(h: Handle) -> i32;
    }

    pub fn prepare(_cmd: &mut Command, _lim: &Limits) {}

    pub struct Job { h: Handle }
    impl Drop for Job { fn drop(&mut self) { unsafe { CloseHandle(self.h); } } }

    /// Job Object met geheugenlimiet en KILL_ON_JOB_CLOSE (hele procesboom stopt als jinx stopt).
    pub fn attach_job(child: &Child, lim: &Limits) -> Result<Job, String> {
        use std::os::windows::io::AsRawHandle;
        unsafe {
            let h = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
            if h.is_null() { return Err("CreateJobObjectW mislukt".into()); }
            let job = Job { h };
            let mut info: ExtendedLimit = std::mem::zeroed();
            info.basic.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if lim.max_mem_mb > 0 && !lim.debug {
                info.basic.limit_flags |= JOB_OBJECT_LIMIT_JOB_MEMORY;
                info.job_memory_limit = (lim.max_mem_mb as usize).saturating_mul(1024 * 1024);
            }
            if lim.timeout_s > 0 {
                info.basic.limit_flags |= JOB_OBJECT_LIMIT_PROCESS_TIME;
                info.basic.per_process_user_time = (lim.timeout_s.saturating_add(1) as i64).saturating_mul(10_000_000);
            }
            if SetInformationJobObject(h, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, &mut info as *mut ExtendedLimit as *mut c_void, std::mem::size_of::<ExtendedLimit>() as u32) == 0 {
                return Err("SetInformationJobObject mislukt".into());
            }
            if AssignProcessToJobObject(h, child.as_raw_handle() as Handle) == 0 { return Err("AssignProcessToJobObject mislukt".into()); }
            Ok(job)
        }
    }

    pub fn kill_tree(child: &mut Child) { let _ = child.kill(); }
    pub fn terminate_job(job: &Job) { unsafe { TerminateJobObject(job.h, 124); } }
}

#[cfg(not(any(unix, windows)))]
mod sys {
    use super::*;
    pub fn prepare(_cmd: &mut Command, _lim: &Limits) {}
    pub struct Job;
    pub fn attach_job(_child: &Child, _lim: &Limits) -> Result<Job, String> { Ok(Job) }
    pub fn kill_tree(child: &mut Child) { let _ = child.kill(); }
}

/// Start het programma met limieten en wacht met try_wait() tegen Instant.
pub fn run_limited(bin: &std::path::Path, lim: &Limits) -> RunOutcome {
    let mut cmd = Command::new(bin);
    sys::prepare(&mut cmd, lim);
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return RunOutcome::Failed(format!("jinx: cannot execute program: {}", e)),
    };
    let job = match sys::attach_job(&child, lim) {
        Ok(j) => j,
        Err(e) => { sys::kill_tree(&mut child); let _ = child.wait(); return RunOutcome::Failed(format!("jinx: kan uitvoeringslimieten niet instellen: {}", e)); }
    };
    let start = Instant::now();
    let deadline = if lim.timeout_s > 0 { Some(Duration::from_secs(lim.timeout_s)) } else { None };
    loop {
        match child.try_wait() {
            Ok(Some(st)) => { drop(job); return RunOutcome::Exited(st); }
            Ok(None) => {}
            Err(e) => { drop(job); return RunOutcome::Failed(format!("jinx: wachten op programma mislukt: {}", e)); }
        }
        if let Some(d) = deadline {
            if start.elapsed() >= d {
                #[cfg(windows)]
                sys::terminate_job(&job);
                sys::kill_tree(&mut child);
                let _ = child.wait();
                drop(job);
                return RunOutcome::Timeout;
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}
