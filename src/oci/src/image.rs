use crate::{
    Annotations, digest,
    index::Platform,
    layer::{BlobSource, Layer},
};
use anyhow::{Context, Result, ensure};
use oci_client::{
    config::Rootfs,
    manifest::{
        IMAGE_CONFIG_MEDIA_TYPE, IMAGE_DOCKER_CONFIG_MEDIA_TYPE,
        IMAGE_DOCKER_LAYER_GZIP_MEDIA_TYPE, IMAGE_DOCKER_LAYER_TAR_MEDIA_TYPE,
        IMAGE_LAYER_GZIP_MEDIA_TYPE, IMAGE_LAYER_MEDIA_TYPE, OCI_IMAGE_MEDIA_TYPE, OciDescriptor,
        OciImageManifest, Platform as OciPlatform,
    },
};
use oci_spec::image::Digest;
use pyo3::prelude::*;
use serde_json::{Value, json};

#[pyclass(frozen, from_py_object, module = "nomad_oci")]
#[derive(Clone)]
pub struct Image {
    pub manifest: OciImageManifest,
    // ConfigFile omits extension fields, including Docker Healthcheck and some
    // platform fields. Keep the original JSON for lossless edits.
    pub config: Value,
    #[pyo3(get)]
    pub layers: Vec<Layer>,
    pub platform: OciPlatform,
    pub entry_annotations: Option<Annotations>,
}

impl Image {
    pub fn from_manifest(
        mut manifest: OciImageManifest,
        mut config: Value,
        advertised: Option<OciPlatform>,
        entry_annotations: Option<Annotations>,
        source: BlobSource,
    ) -> Result<Self> {
        ensure!(
            manifest.subject.is_none() && manifest.artifact_type.is_none(),
            "expected a runnable image, found an artifact"
        );
        ensure!(
            matches!(
                manifest.config.media_type.as_str(),
                IMAGE_CONFIG_MEDIA_TYPE | IMAGE_DOCKER_CONFIG_MEDIA_TYPE
            ),
            "unsupported image config media type"
        );
        let actual: OciPlatform =
            serde_json::from_value(config.clone()).context("missing or invalid image platform")?;
        let platform = if let Some(mut p) = advertised {
            ensure!(
                p.os == actual.os
                    && p.architecture == actual.architecture
                    && (actual.variant.is_none()
                        || p.variant.is_none()
                        || p.variant == actual.variant),
                "index platform disagrees with image config"
            );
            p.variant = p.variant.or(actual.variant);
            p.os_version = p.os_version.or(actual.os_version);
            p.os_features = p.os_features.or(actual.os_features);
            // The output may be a single manifest with no parent descriptor.
            if let Some(variant) = &p.variant {
                config["variant"] = json!(variant);
            }
            if let Some(version) = &p.os_version {
                config["os.version"] = json!(version);
            }
            if let Some(features) = &p.os_features {
                config["os.features"] = json!(features);
            }
            p
        } else {
            actual
        };
        let root: Rootfs = serde_json::from_value(config["rootfs"].clone())?;
        ensure!(
            root.r#type == "layers" && root.diff_ids.len() == manifest.layers.len(),
            "manifest layers and rootfs DiffIDs disagree"
        );
        let mut layers = Vec::with_capacity(root.diff_ids.len());
        for (desc, diff_id) in manifest.layers.iter_mut().zip(root.diff_ids) {
            ensure!(desc.size >= 0, "negative layer size");
            desc.digest
                .parse::<Digest>()
                .context("invalid layer digest")?;
            diff_id.parse::<Digest>().context("invalid DiffID")?;
            match desc.media_type.as_str() {
                IMAGE_DOCKER_LAYER_GZIP_MEDIA_TYPE => {
                    desc.media_type = IMAGE_LAYER_GZIP_MEDIA_TYPE.into()
                }
                IMAGE_DOCKER_LAYER_TAR_MEDIA_TYPE => {
                    desc.media_type = IMAGE_LAYER_MEDIA_TYPE.into()
                }
                _ => (),
            }
            layers.push(Layer {
                descriptor: desc.clone(),
                diff_id,
                source: source.clone(),
            });
        }
        Ok(Self {
            manifest,
            config,
            layers,
            platform,
            entry_annotations,
        })
    }

    pub fn encode(&self) -> Result<(OciImageManifest, Vec<u8>)> {
        let config = serde_json::to_vec(&self.config)?;
        let mut manifest = self.manifest.clone();
        manifest.media_type = Some(OCI_IMAGE_MEDIA_TYPE.into());
        manifest.config = OciDescriptor {
            digest: digest(&config),
            size: config.len() as i64,
            annotations: manifest.config.annotations,
            ..Default::default()
        };
        Ok((manifest, config))
    }
}

#[pymethods]
impl Image {
    /// Start with a scratch image. An optional config may supply runtime defaults.
    #[new]
    #[pyo3(signature = (platform, config_json=None))]
    fn new(platform: Platform, config_json: Option<&str>) -> Result<Self> {
        let mut config = match config_json {
            Some(s) => serde_json::from_str(s)?,
            None => json!({}),
        };
        ensure!(config.is_object(), "image config must be a JSON object");
        if let Some(fields) = config.as_object_mut() {
            fields.remove("variant");
        }
        config["os"] = json!(platform.os);
        config["architecture"] = json!(platform.architecture);
        if let Some(v) = &platform.variant {
            config["variant"] = json!(v);
        }
        config["rootfs"] = json!({"type": "layers", "diff_ids": []});
        Ok(Self {
            manifest: OciImageManifest::default(),
            config,
            layers: vec![],
            platform: platform.metadata()?,
            entry_annotations: None,
        })
    }

    #[getter]
    fn config_json(&self) -> String {
        self.config.to_string()
    }

    /// Replace the runtime defaults without changing rootfs or platform metadata.
    fn with_runtime_config(&self, config_json: &str) -> Result<Self> {
        let runtime: Value = serde_json::from_str(config_json)?;
        ensure!(runtime.is_object(), "runtime config must be a JSON object");
        let mut image = self.clone();
        image.config["config"] = runtime;
        Ok(image)
    }

    #[getter]
    fn annotations(&self) -> Annotations {
        self.manifest.annotations.clone().unwrap_or_default()
    }

    fn with_annotation(&self, key: String, value: String) -> Self {
        let mut image = self.clone();
        image
            .manifest
            .annotations
            .get_or_insert_default()
            .insert(key, value);
        image
    }

    fn with_layers(&self, layers: Vec<Layer>) -> Self {
        let mut image = self.clone();
        image.manifest.layers = layers.iter().map(|l| l.descriptor.clone()).collect();
        image.config["rootfs"]["diff_ids"] = Value::Array(
            layers
                .iter()
                .map(|l| Value::String(l.diff_id.clone()))
                .collect(),
        );
        if let Some(fields) = image.config.as_object_mut() {
            fields.remove("history");
        }
        image.layers = layers;
        image
    }

    fn append_layers(&self, layers: Vec<Layer>) -> Self {
        let mut all = self.layers.clone();
        all.extend(layers);
        self.with_layers(all)
    }

    fn layers_after(&self, base: &Image) -> Result<Vec<Layer>> {
        ensure!(
            Platform::from(&self.platform) == Platform::from(&base.platform),
            "base platform does not match"
        );
        ensure!(
            self.layers.len() >= base.layers.len()
                && self
                    .layers
                    .iter()
                    .zip(&base.layers)
                    .all(|(a, b)| a.digest() == b.digest() && a.diff_id == b.diff_id),
            "image does not share the ordered base layer digests and DiffIDs"
        );
        Ok(self.layers[base.layers.len()..].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn remote(diff_ids: &[String], advertised: Option<OciPlatform>) -> Result<Image> {
        let manifest = OciImageManifest {
            layers: vec![OciDescriptor {
                digest: digest(b"compressed"),
                media_type: IMAGE_DOCKER_LAYER_GZIP_MEDIA_TYPE.into(),
                size: 123,
                ..Default::default()
            }],
            ..Default::default()
        };
        let config = json!({
            "architecture":"arm64",
            "os":"linux",
            "config":{"Entrypoint":["/app"], "Other":{"custom":true}},
            "rootfs":{"type":"layers","diff_ids":diff_ids},
            "x-build": {"original": true},
        });
        Image::from_manifest(
            manifest,
            config,
            advertised,
            None,
            BlobSource::Remote("example.com/base:tag".parse()?),
        )
    }

    #[test]
    fn validate_diff_ids_even_when_descriptor_digests_match() -> Result<()> {
        let a = remote(&[digest(b"a")], None)?;
        let b = remote(&[digest(b"b")], None)?;
        assert!(b.layers_after(&a).is_err());
        assert!(remote(&[], None).is_err());
        assert!(remote(&["bad".into()], None).is_err());
        assert_eq!(a.layers[0].media_type(), IMAGE_LAYER_GZIP_MEDIA_TYPE);
        assert!(matches!(a.layers[0].source, BlobSource::Remote(_)));
        Ok(())
    }

    #[test]
    fn retain_platform_metadata_and_config_extensions() -> Result<()> {
        let mut platform: OciPlatform = serde_json::from_value(json!({
            "os": "linux", "architecture":"arm64", "variant":"v8",
            "os.version":"1", "os.features":["feature"]
        }))?;
        let image = remote(&[digest(b"a")], Some(platform.clone()))?;
        let changed = image.with_layers(vec![]);
        let (manifest, encoded) = changed.encode()?;
        assert_eq!(manifest.config.digest, digest(&encoded));
        assert_eq!(manifest.config.size as usize, encoded.len());
        assert!(manifest.layers.is_empty());
        assert_eq!(changed.config["config"], image.config["config"]);
        assert_eq!(changed.config["x-build"], image.config["x-build"]);
        assert_eq!(changed.config["variant"], "v8");
        assert_eq!(changed.config["os.features"], json!(["feature"]));
        assert_eq!(image.layers.len(), 1);
        platform.architecture = oci_spec::image::Arch::Amd64;
        assert!(remote(&[digest(b"a")], Some(platform)).is_err());
        Ok(())
    }
}
