//! Host hardware, selected backend, process memory, and SHA-256 helpers.

use std::fs;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Compute lowercase hexadecimal SHA-256 for a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Compute lowercase hexadecimal SHA-256 for a file.
pub fn sha256_file(path: &std::path::Path) -> std::io::Result<String> {
    Ok(sha256_hex(&fs::read(path)?))
}

/// Host CPU, architecture, and memory information recorded with measurements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareInfo {
    /// Operating system name from `std::env::consts::OS`.
    pub os: String,
    /// CPU architecture from `std::env::consts::ARCH`.
    pub arch: String,
    /// Logical CPUs available to the process.
    pub logical_cpus: usize,
    /// Best-effort CPU model name (Linux `/proc/cpuinfo`).
    pub cpu_model: Option<String>,
    /// Best-effort total physical RAM in bytes (Linux `/proc/meminfo`).
    pub total_memory_bytes: Option<u64>,
}

impl HardwareInfo {
    /// Detect host hardware using standard-library values and `/proc` when available.
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            logical_cpus: std::thread::available_parallelism()
                .map(|count| count.get())
                .unwrap_or(1),
            cpu_model: read_cpu_model(),
            total_memory_bytes: read_total_memory_bytes(),
        }
    }
}

/// Selected inference/evaluation backend and precision recorded with a report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendInfo {
    /// Device argument/kind: `cpu` or `gpu`.
    pub device: String,
    /// Framework backend label: `burn-flex-cpu` or `burn-wgpu`.
    pub backend: String,
    /// Tensor compute dtype used by the model path.
    pub dtype: String,
    /// Burn framework version used by this repository build.
    pub burn: String,
}

/// Burn version pinned by the workspace and recorded in portable bundles.
pub const BURN_VERSION: &str = "0.22.1";

impl BackendInfo {
    /// Construct a backend record for the selected device label.
    pub fn for_device(device: &str) -> anyhow::Result<Self> {
        let (device, backend) = match device {
            "cpu" => ("cpu", "burn-flex-cpu"),
            "gpu" => ("gpu", "burn-wgpu"),
            other => anyhow::bail!("unsupported evaluation device {other:?}"),
        };
        Ok(Self {
            device: device.to_string(),
            backend: backend.to_string(),
            dtype: "F32".to_string(),
            burn: BURN_VERSION.to_string(),
        })
    }
}

/// Process memory samples in bytes; `None` means the platform value was unavailable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryInfo {
    /// Kernel-tracked peak resident set size for this process.
    pub peak_rss_bytes: Option<u64>,
    /// Resident set size sampled when the report was finalized.
    pub rss_bytes: Option<u64>,
    /// Size of the loaded `model.safetensors` file in bytes, when applicable.
    pub model_file_bytes: Option<u64>,
    /// Size of the loaded tokenizer artifact in bytes, when applicable.
    pub tokenizer_file_bytes: Option<u64>,
}

impl MemoryInfo {
    /// Capture current process memory along with known artifact sizes.
    pub fn capture(model_file_bytes: Option<u64>, tokenizer_file_bytes: Option<u64>) -> Self {
        let memory = ProcessMemory::read();
        Self {
            peak_rss_bytes: memory.peak_rss_bytes,
            rss_bytes: memory.rss_bytes,
            model_file_bytes,
            tokenizer_file_bytes,
        }
    }
}

/// Raw process memory readings from `/proc/self/status`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemory {
    /// Kernel high-water mark (`VmHWM`) in bytes.
    pub peak_rss_bytes: Option<u64>,
    /// Current resident set size (`VmRSS`) in bytes.
    pub rss_bytes: Option<u64>,
}

impl ProcessMemory {
    /// Read Linux process memory statistics; missing fields stay `None`.
    pub fn read() -> Self {
        let Ok(status) = fs::read_to_string("/proc/self/status") else {
            return Self::default();
        };
        let mut memory = Self::default();
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                memory.peak_rss_bytes = parse_kib_line(rest);
            } else if let Some(rest) = line.strip_prefix("VmRSS:") {
                memory.rss_bytes = parse_kib_line(rest);
            }
        }
        memory
    }
}

fn parse_kib_line(rest: &str) -> Option<u64> {
    let mut fields = rest.split_whitespace();
    let value: u64 = fields.next()?.parse().ok()?;
    let unit = fields.next()?;
    if unit != "kB" {
        return None;
    }
    value.checked_mul(1024)
}

fn read_cpu_model() -> Option<String> {
    let content = fs::read_to_string("/proc/cpuinfo").ok()?;
    content.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        if key.trim() == "model name" {
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_string())
        } else {
            None
        }
    })
}

fn read_total_memory_bytes() -> Option<u64> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    let line = content.lines().find(|line| line.starts_with("MemTotal:"))?;
    parse_kib_line(line.split_once(':')?.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_host_and_backend_identity() {
        let hardware = HardwareInfo::detect();
        assert_eq!(hardware.os, std::env::consts::OS);
        assert_eq!(hardware.arch, std::env::consts::ARCH);
        assert!(hardware.logical_cpus >= 1);
        let cpu = BackendInfo::for_device("cpu").unwrap();
        assert_eq!(cpu.device, "cpu");
        assert_eq!(cpu.backend, "burn-flex-cpu");
        assert_eq!(cpu.dtype, "F32");
        assert_eq!(cpu.burn, "0.22.1");
        let gpu = BackendInfo::for_device("gpu").unwrap();
        assert_eq!(gpu.backend, "burn-wgpu");
        assert!(BackendInfo::for_device("tpu").is_err());
    }

    #[test]
    fn memory_reads_do_not_underflow_and_hwm_bounds_rss() {
        let memory = ProcessMemory::read();
        if let (Some(peak), Some(rss)) = (memory.peak_rss_bytes, memory.rss_bytes)
            && cfg!(target_os = "linux")
        {
            assert!(peak >= rss, "peak {peak} should be at least rss {rss}");
        }
    }
}
