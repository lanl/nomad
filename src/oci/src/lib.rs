//! Immutable image composition. The registry is only touched by Client methods.
mod archive;
mod client;
mod image;
mod index;
mod layer;
mod split;

use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

type Annotations = BTreeMap<String, String>;

fn digest(data: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(data)))
}

/// Compose and publish OCI images with lazy, disk-backed layers.
#[pymodule]
mod nomad_oci {
    #[pymodule_export]
    use super::{
        client::Client,
        image::Image,
        index::{ImageIndex, Platform},
        layer::Layer,
    };
}
