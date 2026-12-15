use crate::client::Remote;
use crate::{Annotations, archive};
use oci_client::manifest::OciDescriptor;
use pyo3::prelude::*;
use pyo3::types::PyType;
use std::{collections::BTreeMap, path::PathBuf, sync::Arc};
use tempfile::TempPath;

#[derive(Clone)]
pub enum BlobSource {
    Remote(Remote),
    // The last reference owns cleanup, including after a layer is re-annotated.
    Local(Arc<TempPath>),
    // A content store supplied by the caller. Open a stream only on demand.
    External(Arc<Py<PyAny>>),
}

#[pyclass(frozen, from_py_object, module = "nomad_oci")]
#[derive(Clone)]
pub struct Layer {
    pub descriptor: OciDescriptor,
    #[pyo3(get)]
    pub diff_id: String,
    pub source: BlobSource,
}

#[pymethods]
impl Layer {
    #[getter]
    pub fn digest(&self) -> &str {
        &self.descriptor.digest
    }

    #[getter]
    pub fn media_type(&self) -> &str {
        &self.descriptor.media_type
    }

    #[getter]
    pub fn size(&self) -> i64 {
        self.descriptor.size
    }

    #[getter]
    pub fn annotations(&self) -> Annotations {
        self.descriptor.annotations.clone().unwrap_or_default()
    }

    pub fn with_annotation(&self, key: String, value: String) -> Self {
        let mut result = self.clone();
        result
            .descriptor
            .annotations
            .get_or_insert_default()
            .insert(key, value);
        result
    }

    pub fn annotation(&self, key: &str) -> Option<&str> {
        self.descriptor
            .annotations
            .as_ref()?
            .get(key)
            .map(String::as_str)
    }

    #[classmethod]
    #[pyo3(signature = (source, destination, *, link_root=None, exclude_names=None))]
    fn from_directory(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        source: PathBuf,
        destination: PathBuf,
        link_root: Option<PathBuf>,
        exclude_names: Option<Vec<String>>,
    ) -> anyhow::Result<Self> {
        py.detach(|| {
            archive::directory(
                &source,
                &destination,
                link_root.as_deref(),
                exclude_names.as_deref().unwrap_or_default(),
            )
        })
    }

    #[classmethod]
    #[pyo3(signature = (files: "dict[str, bytes]"))]
    fn from_files(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        files: BTreeMap<String, Vec<u8>>,
    ) -> anyhow::Result<Self> {
        py.detach(|| archive::files(files))
    }
}
