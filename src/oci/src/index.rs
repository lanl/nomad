use crate::{Annotations, digest, image::Image, layer::Layer};
use anyhow::{Result, ensure};
use oci_client::manifest::{
    ImageIndexEntry, OCI_IMAGE_INDEX_MEDIA_TYPE, OCI_IMAGE_MEDIA_TYPE, OciImageIndex,
    Platform as OciPlatform,
};
use pyo3::{exceptions::PyKeyError, prelude::*};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};

#[pyclass(frozen, eq, hash, get_all, from_py_object, module = "nomad_oci")]
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Platform {
    pub os: String,
    pub architecture: String,
    pub variant: Option<String>,
}

impl From<&OciPlatform> for Platform {
    fn from(p: &OciPlatform) -> Self {
        Self {
            os: p.os.to_string(),
            architecture: p.architecture.to_string(),
            variant: p.variant.clone(),
        }
    }
}

#[pymethods]
impl Platform {
    #[new]
    #[pyo3(signature = (os, architecture, variant=None))]
    fn new(os: String, architecture: String, variant: Option<String>) -> Result<Self> {
        ensure!(!os.is_empty() && !architecture.is_empty(), "empty platform");
        Ok(Self {
            os,
            architecture,
            variant,
        })
    }

    pub fn __str__(&self) -> String {
        let mut s = format!("{}/{}", self.os, self.architecture);
        if let Some(v) = &self.variant {
            s.push('/');
            s.push_str(v);
        }
        s
    }
}

impl Platform {
    pub fn metadata(&self) -> Result<OciPlatform> {
        Ok(serde_json::from_value(json!({
            "os": self.os, "architecture": self.architecture, "variant": self.variant
        }))?)
    }
}

#[pyclass(from_py_object, module = "nomad_oci")]
#[derive(Clone, Default)]
pub struct ImageIndex {
    pub images: BTreeMap<Platform, Image>,
    pub annotations: Option<Annotations>,
}

pub fn is_artifact(entry: &ImageIndexEntry) -> bool {
    entry.artifact_type.is_some()
        || entry.annotations.as_ref().is_some_and(|a| {
            a.contains_key("vnd.docker.reference.type")
                || a.contains_key("dev.cosignproject.cosign/signature")
        })
        || entry.platform.as_ref().is_some_and(|p| {
            p.os.to_string() == "unknown" && p.architecture.to_string() == "unknown"
        })
}

/// Serialize exactly the same OCI metadata for a registry and a local daemon.
/// The last manifest is the root (a single image or an index).
pub struct EncodedIndex {
    pub configs: BTreeMap<String, Vec<u8>>,
    pub manifests: Vec<(ImageIndexEntry, Vec<u8>)>,
}

impl ImageIndex {
    pub fn unique_layers(&self) -> impl Iterator<Item = &Layer> {
        let mut seen = HashSet::new();
        self.images
            .values()
            .flat_map(|image| &image.layers)
            .filter(move |layer| seen.insert(layer.digest()))
    }

    pub fn add(&mut self, image: Image) -> Result<()> {
        let platform = Platform::from(&image.platform);
        ensure!(
            !self.images.contains_key(&platform),
            "duplicate platform {}",
            platform.__str__()
        );
        self.insert(platform, image)
    }

    pub fn encode(&self) -> Result<EncodedIndex> {
        ensure!(!self.images.is_empty(), "cannot publish an empty index");
        let mut configs = BTreeMap::new();
        let mut manifests = vec![];
        for image in self.images.values() {
            let (manifest, config) = image.encode()?;
            configs.insert(manifest.config.digest.clone(), config);
            let bytes = serde_json::to_vec(&manifest)?;
            manifests.push((
                ImageIndexEntry {
                    media_type: OCI_IMAGE_MEDIA_TYPE.into(),
                    digest: digest(&bytes),
                    size: bytes.len() as i64,
                    platform: Some(image.platform.clone()),
                    annotations: image.entry_annotations.clone(),
                    artifact_type: None,
                },
                bytes,
            ));
        }
        if manifests.len() > 1 {
            let bytes = serde_json::to_vec(&OciImageIndex {
                schema_version: 2,
                media_type: Some(OCI_IMAGE_INDEX_MEDIA_TYPE.into()),
                manifests: manifests.iter().map(|(entry, _)| entry.clone()).collect(),
                annotations: self.annotations.clone(),
                artifact_type: None,
            })?;
            manifests.push((
                ImageIndexEntry {
                    media_type: OCI_IMAGE_INDEX_MEDIA_TYPE.into(),
                    digest: digest(&bytes),
                    size: bytes.len() as i64,
                    platform: None,
                    annotations: None,
                    artifact_type: None,
                },
                bytes,
            ));
        }
        Ok(EncodedIndex { configs, manifests })
    }
}

#[pymethods]
impl ImageIndex {
    #[new]
    pub fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn platforms(&self) -> Vec<Platform> {
        self.images.keys().cloned().collect()
    }

    fn resolve(&self, platform: Platform) -> PyResult<Image> {
        self.images
            .get(&platform)
            .cloned()
            .ok_or_else(|| PyKeyError::new_err(platform.__str__()))
    }

    pub fn insert(&mut self, platform: Platform, image: Image) -> Result<()> {
        ensure!(
            Platform::from(&image.platform) == platform,
            "image platform does not match {}",
            platform.__str__()
        );
        self.images.insert(platform, image);
        Ok(())
    }
}
