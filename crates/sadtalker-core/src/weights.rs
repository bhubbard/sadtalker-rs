use anyhow::{bail, Context, Result};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub num_elements: usize,
}

pub struct WeightsInspector;

impl WeightsInspector {
    /// Inspect a SafeTensors checkpoint file and return metadata for all contained tensors
    pub fn inspect_safetensors<P: AsRef<Path>>(path: P) -> Result<Vec<TensorInfo>> {
        let mut file = File::open(path.as_ref())
            .with_context(|| format!("Cannot open weights file {:?}", path.as_ref()))?;
        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer)?;

        let tensors = SafeTensors::deserialize(&buffer)
            .with_context(|| "Failed to parse SafeTensors buffer")?;

        let mut infos = Vec::new();
        for (name, view) in tensors.tensors() {
            let shape = view.shape().to_vec();
            let num_elements = shape.iter().product();
            let dtype = format!("{:?}", view.dtype());

            infos.push(TensorInfo {
                name,
                shape,
                dtype,
                num_elements,
            });
        }

        infos.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(infos)
    }

    /// Normalize a checkpoint directory path by trimming whitespace and surrounding quotes
    pub fn normalize_checkpoint_dir(directory: &str) -> Result<PathBuf> {
        let mut trimmed = directory.trim();
        if trimmed.len() >= 2
            && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
                || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
        {
            trimmed = &trimmed[1..trimmed.len() - 1];
        }
        if trimmed.is_empty() {
            bail!("Checkpoint directory path cannot be empty");
        }
        Ok(PathBuf::from(trimmed))
    }

    /// Validate that a SafeTensors checkpoint exists, is non-empty, parses cleanly,
    /// and contains all required top-level tensor groups (e.g. `audio2pose`, `audio2exp`).
    pub fn validate_safetensors<P: AsRef<Path>>(
        path: P,
        required_groups: &[&str],
    ) -> Result<Vec<TensorInfo>> {
        let p = path.as_ref();
        let meta = std::fs::metadata(p)
            .with_context(|| format!("Missing checkpoint file: {:?}", p))?;
        if !meta.is_file() || meta.len() == 0 {
            bail!("Checkpoint file is empty or not a regular file: {:?}", p);
        }

        let infos = Self::inspect_safetensors(p)?;
        if !required_groups.is_empty() {
            let groups: HashSet<&str> = infos
                .iter()
                .filter_map(|t| t.name.split('.').next())
                .collect();
            let missing: Vec<&&str> = required_groups
                .iter()
                .filter(|g| !groups.contains(**g))
                .collect();
            if !missing.is_empty() {
                bail!(
                    "Incomplete SadTalker checkpoint {:?}. Missing tensor groups: {:?}",
                    p,
                    missing
                );
            }
        }
        Ok(infos)
    }

    /// Discover available model checkpoints in designated directory
    pub fn list_checkpoints<P: AsRef<Path>>(dir: P) -> Vec<PathBuf> {
        let mut ckpts = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir.as_ref()) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(ext) = p.extension() {
                    if ext == "safetensors" || ext == "pth" || ext == "bin" {
                        ckpts.push(p);
                    }
                }
            }
        }
        ckpts.sort();
        ckpts
    }
}
