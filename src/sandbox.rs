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
    #[cfg(target_os = "macos")]
    const RLIMIT_DATA: i32 = 2;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const RLIMIT_NOFILE: i32 = 7;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const RLIMIT_NOFILE: i32 = 8;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const RLIMIT_AS: i32 = 9;
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    const RLIMIT_AS: i32 = 5;
    const SIGKILL: i32 = 9;
    // Darwin RLIM_INFINITY is 2^63-1, not u64::MAX. Treat both as "no limit".
    const RLIM_INFINITY: u64 = if cfg!(target_os = "macos") { (1u64 << 63) - 1 } else { u64::MAX };
    // macOS rejects RLIMIT_NOFILE above OPEN_MAX (10240), even when the hard limit is higher.
    #[cfg(target_os = "macos")]
    const OPEN_MAX: u64 = 10240;

    fn set_limit(res: i32, value: u64) -> Result<(), std::io::Error> {
        unsafe {
            let mut cur = Rlimit { cur: 0, max: 0 };
            if getrlimit(res, &mut cur) != 0 { return Err(std::io::Error::last_os_error()); }
            // Nooit een bestaande hardere limiet versoepelen.
            let v = if cur.max != RLIM_INFINITY && cur.max != u64::MAX && value > cur.max { cur.max } else { value };
            #[cfg(target_os = "macos")]
            let v = if res == RLIMIT_NOFILE && v > OPEN_MAX { OPEN_MAX } else { v };
            let r = Rlimit { cur: v, max: v };
            if setrlimit(res, &r) != 0 { return Err(std::io::Error::last_os_error()); }
        }
        Ok(())
    }

    pub fn prepare(cmd: &mut Command, lim: &Limits) {
        let lim = *lim;
        unsafe {
            cmd.pre_exec(move || {
                if setpgid(0, 0) != 0 { return Err(std::io::Error::last_os_error()); }
                if lim.max_mem_mb > 0 && !lim.debug {
                    let bytes = lim.max_mem_mb.saturating_mul(1024 * 1024);
                    // Linux enforces RLIMIT_AS. Apple Silicon rejects RLIMIT_AS and RLIMIT_DATA
                    // with EINVAL, and older macOS accepts RLIMIT_AS without enforcing it.
                    // Try the kernel limits, then rely on the parent footprint watchdog.
                    #[cfg(target_os = "macos")]
                    {
                        let _ = set_limit(RLIMIT_AS, bytes);
                        let _ = set_limit(RLIMIT_DATA, bytes);
                    }
                    #[cfg(not(target_os = "macos"))]
                    set_limit(RLIMIT_AS, bytes)?;
                }
                if lim.timeout_s > 0 {
                    // CPU-tijd: timeout + 1 s speling; de wandklok-timeout blijft leidend.
                    set_limit(RLIMIT_CPU, lim.timeout_s.saturating_add(1))?;
                }
                set_limit(RLIMIT_NOFILE, MAX_OPEN_FILES)?;
                set_limit(RLIMIT_FSIZE, MAX_FSIZE_BYTES)?;
                #[cfg(target_os = "linux")]
                {
                    const PR_SET_NO_NEW_PRIVS: i32 = 38;
                    if prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 { return Err(std::io::Error::last_os_error()); }
                }
                Ok(())
            });
        }
    }

    /// Physical footprint of `pid` in bytes, or None if the process is already gone.
    /// Used on macOS because the kernel does not enforce an address-space cap.
    #[cfg(target_os = "macos")]
    pub fn phys_footprint(pid: u32) -> Option<u64> {
        // rusage_info_v2: uuid[16] + 8 u64 fields before ri_phys_footprint, then more counters.
        #[repr(C)]
        struct RUsageInfoV2 {
            uuid: [u8; 16],
            user_time: u64,
            system_time: u64,
            pkg_idle_wkups: u64,
            interrupt_wkups: u64,
            pageins: u64,
            wired_size: u64,
            resident_size: u64,
            phys_footprint: u64,
            rest: [u64; 10],
        }
        const RUSAGE_INFO_V2: i32 = 2;
        #[link(name = "proc")]
        extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RUsageInfoV2) -> i32;
        }
        let mut info = RUsageInfoV2 {
            uuid: [0; 16],
            user_time: 0,
            system_time: 0,
            pkg_idle_wkups: 0,
            interrupt_wkups: 0,
            pageins: 0,
            wired_size: 0,
            resident_size: 0,
            phys_footprint: 0,
            rest: [0; 10],
        };
        let rc = unsafe { proc_pid_rusage(pid as i32, RUSAGE_INFO_V2, &mut info) };
        if rc == 0 {
            return Some(info.phys_footprint.max(info.resident_size));
        }
        // Fallback when rusage is unavailable: resident size from proc_pidinfo.
        #[repr(C)]
        struct ProcTaskInfo {
            virtual_size: u64,
            resident_size: u64,
            total_user: u64,
            total_system: u64,
            threads_user: u64,
            threads_system: u64,
            policy: i32,
            faults: i32,
            pageins: i32,
            cow_faults: i32,
            messages_sent: i32,
            messages_received: i32,
            syscalls_mach: i32,
            syscalls_unix: i32,
            csw: i32,
            threadnum: i32,
            numrunning: i32,
            priority: i32,
        }
        const PROC_PIDTASKINFO: i32 = 4;
        #[link(name = "proc")]
        extern "C" {
            fn proc_pidinfo(pid: i32, flavor: i32, arg: u64, buffer: *mut ProcTaskInfo, buffersize: i32) -> i32;
        }
        let mut task = ProcTaskInfo {
            virtual_size: 0, resident_size: 0, total_user: 0, total_system: 0,
            threads_user: 0, threads_system: 0, policy: 0, faults: 0, pageins: 0,
            cow_faults: 0, messages_sent: 0, messages_received: 0, syscalls_mach: 0,
            syscalls_unix: 0, csw: 0, threadnum: 0, numrunning: 0, priority: 0,
        };
        let n = unsafe { proc_pidinfo(pid as i32, PROC_PIDTASKINFO, 0, &mut task, std::mem::size_of::<ProcTaskInfo>() as i32) };
        if n > 0 { Some(task.resident_size) } else { None }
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
    // Geef de runtime de geheugenlimiet door (JX_MAX_MEM_MB in MiB) zodat regio-allocaties bij
    // entering afgedwongen worden. Nodig omdat RLIMIT_AS op macOS niet werkt en de
    // phys_footprint-watchdog virtuele, ungeraakte regio's niet ziet.
    if lim.max_mem_mb > 0 && !lim.debug {
        cmd.env("JX_MAX_MEM_MB", lim.max_mem_mb.to_string());
    } else {
        // Do not inherit a stray JX_MAX_MEM_MB from the caller's environment.
        cmd.env_remove("JX_MAX_MEM_MB");
    }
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
        // Sample before try_wait so a short-lived allocation is still visible on macOS.
        #[cfg(target_os = "macos")]
        if lim.max_mem_mb > 0 && !lim.debug {
            if let Some(bytes) = sys::phys_footprint(child.id()) {
                let cap = lim.max_mem_mb.saturating_mul(1024 * 1024);
                if bytes >= cap {
                    sys::kill_tree(&mut child);
                    let _ = child.wait();
                    drop(job);
                    return RunOutcome::Failed(format!(
                        "jinx run: geheugenlimiet van {} MiB overschreden (macOS phys_footprint {} bytes; RLIMIT_AS wordt op macOS niet afgedwongen)",
                        lim.max_mem_mb, bytes
                    ));
                }
            }
        }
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
        #[cfg(target_os = "macos")]
        if lim.max_mem_mb > 0 && !lim.debug {
            std::thread::yield_now();
        } else {
            std::thread::sleep(Duration::from_millis(10));
        }
        #[cfg(not(target_os = "macos"))]
        std::thread::sleep(Duration::from_millis(10));
    }
}
