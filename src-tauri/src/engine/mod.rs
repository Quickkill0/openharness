pub mod installer;
pub mod native;
mod memory;
#[cfg(test)]
pub(crate) mod native_tests;
pub mod sidecar;
pub mod manager;
pub mod fit; // Slice D fills this

use serde::{Deserialize, Serialize};

pub const ENGINE_BUILD: &str = "b12182";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EngineVariant {
    #[serde(rename = "cuda-12.4")]
    CudaV12_4,
    Cpu,
}

impl EngineVariant {
    pub fn as_asset_slug(&self) -> &'static str {
        match self {
            Self::CudaV12_4 => "cuda-12.4",
            Self::Cpu => "cpu",
        }
    }

    pub fn as_db_str(&self) -> &'static str {
        self.as_asset_slug()
    }

    pub fn from_db_str(s: &str) -> Option<Self> {
        match s {
            "cuda-12.4" => Some(Self::CudaV12_4),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Pure detection from the driver's CUDA version (major, minor), or None when
/// no NVIDIA GPU is usable. The CUDA 12.4 build needs a driver that runs CUDA
/// 12.4 or newer: older 12.x drivers can't JIT the build's PTX kernels for
/// cards it has no native code for. Newer drivers (13.x) run 12.4 builds.
pub fn detect_variant(driver_cuda: Option<(u32, u32)>) -> EngineVariant {
    match driver_cuda {
        Some(v) if v >= (12, 4) => EngineVariant::CudaV12_4,
        _ => EngineVariant::Cpu,
    }
}

pub use manager::{EngineManagerHandle, EngineStatus, ModelLoadArgs, start};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_cuda_when_driver_runs_12_4() {
        assert_eq!(detect_variant(Some((12, 4))), EngineVariant::CudaV12_4);
        assert_eq!(detect_variant(Some((12, 8))), EngineVariant::CudaV12_4);
        assert_eq!(detect_variant(Some((13, 0))), EngineVariant::CudaV12_4);
    }

    #[test]
    fn detect_cpu_when_driver_too_old_or_no_gpu() {
        assert_eq!(detect_variant(Some((12, 2))), EngineVariant::Cpu);
        assert_eq!(detect_variant(Some((11, 8))), EngineVariant::Cpu);
        assert_eq!(detect_variant(None), EngineVariant::Cpu);
    }
}
