use crate::{
    archive,
    image::Image,
    index::{ImageIndex, is_artifact},
    layer::{BlobSource, Layer},
};
use anyhow::{Context, Result, bail, ensure};
use docker_credential::{CredentialRetrievalError, DockerCredential};
use futures_util::{
    TryStreamExt,
    stream::{self, BoxStream},
};
use oci_client::{
    Client as Registry, Reference,
    client::{Certificate, CertificateEncoding, ClientConfig, ClientProtocol},
    errors::OciDistributionError,
    manifest::{
        IMAGE_MANIFEST_MEDIA_TYPE, ImageIndexEntry, OCI_IMAGE_MEDIA_TYPE, OciDescriptor,
        OciImageManifest, OciManifest,
    },
    secrets::RegistryAuth,
};
use pyo3::{prelude::*, pybacked::PyBackedBytes, types::PyBytes};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    io::{self, Read},
    path::PathBuf,
    str::FromStr,
    sync::Arc,
};
use tokio::{fs::File as AsyncFile, runtime::Runtime};
use tokio_util::{
    bytes::Bytes,
    io::{ReaderStream, StreamReader, SyncIoBridge},
};

#[pyclass(frozen, module = "nomad_oci")]
pub struct Client {
    https: Registry,
    http: Registry,
    runtime: Runtime,
    credentials: HashMap<String, (String, String)>,
}

/// Retain the transport alongside each lazy blob. A plaintext source must
/// never change the transport used for a different reference.
#[derive(Clone)]
pub struct Remote {
    reference: Reference,
    protocol: ClientProtocol,
}

impl FromStr for Remote {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        let (protocol, name) = match value.split_once("://") {
            Some(("http", name)) => (ClientProtocol::Http, name),
            Some(("https", name)) => (ClientProtocol::Https, name),
            Some(_) => bail!("expected an http:// or https:// registry URI"),
            None => {
                return Ok(Self {
                    reference: value.parse()?,
                    protocol: ClientProtocol::Https,
                });
            }
        };
        let (host, _) = name
            .split_once('/')
            .context("expected registry and repository")?;
        let mut reference: Reference = name.parse()?;
        if reference.registry() != host && host != "index.docker.io" {
            // Docker interprets a single-label hostname as a Docker Hub
            // namespace. A URI explicitly names the registry, even on a LAN.
            let (prefix, repo) = reference
                .repository()
                .split_once('/')
                .context("missing repository")?;
            ensure!(prefix == host, "invalid registry host");
            reference = if let Some(digest) = reference.digest() {
                Reference::with_digest(host.into(), repo.into(), digest.into())
            } else {
                Reference::with_tag(
                    host.into(),
                    repo.into(),
                    reference.tag().context("missing tag")?.into(),
                )
            };
        }
        Ok(Self {
            reference,
            protocol,
        })
    }
}

impl Remote {
    fn with_digest(&self, digest: String) -> Self {
        Self {
            reference: self.reference.clone_with_digest(digest),
            protocol: self.protocol.clone(),
        }
    }
}

fn certificates(bundle: Option<PathBuf>) -> Result<Vec<Certificate>> {
    let mut roots = vec![];
    if let Some(path) = bundle {
        let data = std::fs::read(&path).with_context(|| format!("read CA {}", path.display()))?;
        let chain = pem::parse_many(data)?;
        ensure!(
            !chain.is_empty(),
            "expected PEM certificates in {}",
            path.display()
        );
        for cert in chain {
            ensure!(cert.tag() == "CERTIFICATE", "expected a CA certificate");
            roots.push(Certificate {
                encoding: CertificateEncoding::Der,
                data: cert.into_contents(),
            });
        }
    }
    Ok(roots)
}

impl Client {
    fn registry(&self, remote: &Remote) -> &Registry {
        match remote.protocol {
            ClientProtocol::Http => &self.http,
            _ => &self.https,
        }
    }

    fn auth(&self, reference: &Reference) -> Result<RegistryAuth> {
        let host = reference.registry();
        if let Some((user, password)) = self.credentials.get(host) {
            return Ok(RegistryAuth::Basic(user.clone(), password.clone()));
        }
        let key = if host == "docker.io" {
            "https://index.docker.io/v1/"
        } else {
            host
        };
        match docker_credential::get_credential(key) {
            Ok(DockerCredential::UsernamePassword(u, p)) => Ok(RegistryAuth::Basic(u, p)),
            Ok(DockerCredential::IdentityToken(token)) => Ok(RegistryAuth::Bearer(token)),
            Err(
                CredentialRetrievalError::ConfigNotFound
                | CredentialRetrievalError::ConfigReadError
                | CredentialRetrievalError::NoCredentialConfigured
                | CredentialRetrievalError::HelperFailure { .. },
            ) => Ok(RegistryAuth::Anonymous),
            Err(_) => bail!("cannot read Docker credentials for {host}"),
        }
    }

    async fn authenticate(&self, remote: &Remote) -> Result<()> {
        self.registry(remote)
            .store_auth_if_needed(
                remote.reference.resolve_registry(),
                &self.auth(&remote.reference)?,
            )
            .await;
        Ok(())
    }

    async fn stream(
        &self,
        source: &BlobSource,
        desc: &OciDescriptor,
    ) -> Result<BoxStream<'static, io::Result<Bytes>>> {
        match source {
            BlobSource::Remote(remote) => {
                self.authenticate(remote).await?;
                Ok(Box::pin(
                    self.registry(remote)
                        .pull_blob_stream(&remote.reference, desc)
                        .await?,
                ))
            }
            BlobSource::Local(path) => {
                let file = AsyncFile::open(&**path).await?;
                Ok(Box::pin(ReaderStream::with_capacity(file, 1024 * 1024)))
            }
            BlobSource::External(open) => {
                // Only the iterator call needs the GIL. Keep a blocking reader
                // off the async I/O workers and request one chunk at a time.
                let iter = Python::attach(|py| {
                    Ok::<_, PyErr>(open.bind(py).call1((&desc.digest,))?.try_iter()?.unbind())
                })?;
                let state = (iter, Sha256::new(), desc.digest.clone());
                Ok(Box::pin(stream::try_unfold(
                    state,
                    |(iter, mut hash, digest)| async move {
                        tokio::task::spawn_blocking(move || {
                            let next = Python::attach(|py| {
                                iter.bind(py)
                                    .clone()
                                    .next()
                                    .map(|v| -> PyResult<_> { Ok(v?.extract::<PyBackedBytes>()?) })
                                    .transpose()
                            })
                            .map_err(io::Error::other)?;
                            if let Some(bytes) = next {
                                hash.update(&*bytes);
                                Ok(Some((Bytes::from_owner(bytes), (iter, hash, digest))))
                            } else if format!("sha256:{}", hex::encode(hash.finalize())) == digest {
                                Ok(None)
                            } else {
                                Err(io::Error::other(format!("incorrect digest for {digest}")))
                            }
                        })
                        .await?
                    },
                )))
            }
        }
    }

    async fn metadata(&self, source: &BlobSource, desc: &OciDescriptor) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let mut stream = self.stream(source, desc).await?;
        while let Some(chunk) = stream.try_next().await? {
            ensure!(
                data.len() + chunk.len() <= 16 * 1024 * 1024,
                "oversized image metadata"
            );
            data.extend_from_slice(&chunk);
        }
        ensure!(
            desc.size == -1 || data.len() as i64 == desc.size,
            "incorrect metadata size"
        );
        Ok(data)
    }

    async fn manifest(&self, source: &BlobSource, digest: &str) -> Result<OciManifest> {
        if let BlobSource::Remote(remote) = source {
            let auth = self.auth(&remote.reference)?;
            let reference = remote.reference.clone_with_digest(digest.into());
            Ok(self
                .registry(remote)
                .pull_manifest(&reference, &auth)
                .await?
                .0)
        } else {
            let desc = OciDescriptor {
                digest: digest.into(),
                size: -1,
                ..Default::default()
            };
            Ok(serde_json::from_slice(
                &self.metadata(source, &desc).await?,
            )?)
        }
    }

    async fn image(
        &self,
        source: &BlobSource,
        manifest: OciImageManifest,
        entry: Option<ImageIndexEntry>,
    ) -> Result<Image> {
        ensure!(
            (0..=16 * 1024 * 1024).contains(&manifest.config.size),
            "invalid image config size"
        );
        let data = self.metadata(source, &manifest.config).await?;
        let (platform, annotations) = entry
            .map(|e| (e.platform, e.annotations))
            .unwrap_or_default();
        Image::from_manifest(
            manifest,
            serde_json::from_slice(&data)?,
            platform,
            annotations,
            source.clone(),
        )
    }

    async fn fetch(&self, source: BlobSource, root: OciManifest) -> Result<ImageIndex> {
        let mut result = ImageIndex::new();
        match root {
            OciManifest::Image(manifest) => {
                result.add(self.image(&source, manifest, None).await?)?;
            }
            OciManifest::ImageIndex(index) => {
                result.annotations = index.annotations;
                for entry in index.manifests {
                    if is_artifact(&entry) {
                        continue;
                    }
                    ensure!(
                        matches!(
                            entry.media_type.as_str(),
                            OCI_IMAGE_MEDIA_TYPE | IMAGE_MANIFEST_MEDIA_TYPE
                        ),
                        "unsupported index entry {}",
                        entry.media_type
                    );
                    let OciManifest::Image(manifest) =
                        self.manifest(&source, &entry.digest).await?
                    else {
                        bail!("nested indexes are unsupported");
                    };
                    if manifest.subject.is_some() || manifest.artifact_type.is_some() {
                        continue;
                    }
                    result.add(self.image(&source, manifest, Some(entry)).await?)?;
                }
            }
        }
        ensure!(!result.images.is_empty(), "no runnable images");
        Ok(result)
    }

    async fn publish_layer(&self, target: &Remote, layer: &Layer) -> Result<()> {
        let dest = &target.reference;
        let registry = self.registry(target);
        let digest = layer.digest();
        if registry.blob_exists(dest, digest).await? {
            return Ok(());
        }
        if let BlobSource::Remote(source) = &layer.source
            && source.protocol == target.protocol
            && source.reference.registry() == dest.registry()
            && source.reference.repository() != dest.repository()
            && registry
                .mount_blob(dest, &source.reference, digest)
                .await
                .is_ok()
        {
            return Ok(());
        }
        let stream = self.stream(&layer.source, &layer.descriptor).await?;
        registry
            .push_blob_stream(
                dest,
                stream.map_err(OciDistributionError::from),
                digest,
                Some(layer.size().try_into()?),
            )
            .await?;
        Ok(())
    }

    async fn publish(&self, destination: Remote, index: ImageIndex) -> Result<String> {
        let dest = &destination.reference;
        let registry = self.registry(&destination);
        ensure!(dest.digest().is_none(), "publish to a tagged destination");
        let encoded = index.encode()?;
        self.authenticate(&destination).await?;
        for layer in index.unique_layers() {
            self.publish_layer(&destination, layer)
                .await
                .with_context(|| format!("publishing layer {}", layer.digest()))?;
        }
        for (hash, config) in encoded.configs {
            if !registry.blob_exists(dest, &hash).await? {
                registry.push_blob(dest, config, &hash).await?;
            }
        }
        let root = encoded.manifests.last().unwrap().0.digest.clone();
        for (entry, bytes) in encoded.manifests {
            let target = if entry.digest == root {
                dest.clone()
            } else {
                dest.clone_with_digest(entry.digest)
            };
            registry
                .push_manifest_raw(&target, bytes, entry.media_type.parse()?)
                .await?;
        }
        Ok(root)
    }

    pub fn reader(&self, layer: &Layer) -> Result<Box<dyn Read>> {
        if let BlobSource::Local(path) = &layer.source {
            return Ok(Box::new(std::fs::File::open(&**path)?));
        }
        self.runtime.block_on(async {
            let stream = self.stream(&layer.source, &layer.descriptor).await?;
            Ok(Box::new(SyncIoBridge::new(StreamReader::new(stream))) as Box<dyn Read>)
        })
    }

    fn read_layer<T>(
        &self,
        layer: &Layer,
        read: impl FnOnce(&mut dyn Read) -> Result<T>,
    ) -> Result<T> {
        let mut input = self.reader(layer)?.take(layer.size() as u64 + 1);
        let value = read(&mut input)?;
        // tar stops at the end marker. Consume any trailing bytes so
        // oci-client completes its verification of the blob digest.
        io::copy(&mut input, &mut io::sink())?;
        ensure!(input.limit() == 1, "incorrect layer size");
        Ok(value)
    }
}

#[pymethods]
impl Client {
    #[new]
    #[pyo3(signature = (*, credentials=None, extra_ca_bundle=None))]
    fn new(
        py: Python<'_>,
        credentials: Option<HashMap<String, (String, String)>>,
        extra_ca_bundle: Option<PathBuf>,
    ) -> Result<Self> {
        py.detach(|| {
            let registry = |protocol, extra_root_certificates| {
                Registry::try_from(ClientConfig {
                    protocol,
                    extra_root_certificates,
                    platform_resolver: None,
                    // A known Content-Length permits a single bounded-memory streaming PUT.
                    use_monolithic_push: true,
                    ..Default::default()
                })
            };
            Ok(Self {
                https: registry(ClientProtocol::Https, certificates(extra_ca_bundle)?)?,
                http: registry(ClientProtocol::Http, vec![])?,
                runtime: tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()?,
                credentials: credentials.unwrap_or_default(),
            })
        })
    }

    /// Pin a registry tag without reading any filesystem layers.
    fn resolve_digest(&self, py: Python<'_>, reference: &str) -> Result<String> {
        py.detach(|| {
            let source: Remote = reference.parse()?;
            let auth = self.auth(&source.reference)?;
            Ok(self.runtime.block_on(
                self.registry(&source)
                    .fetch_manifest_digest(&source.reference, &auth),
            )?)
        })
    }

    fn pull(&self, py: Python<'_>, reference: &str) -> Result<ImageIndex> {
        py.detach(|| {
            self.runtime.block_on(async {
                let source: Remote = reference.parse()?;
                let auth = self.auth(&source.reference)?;
                let (manifest, hash) = self
                    .registry(&source)
                    .pull_manifest(&source.reference, &auth)
                    .await?;
                self.fetch(BlobSource::Remote(source.with_digest(hash)), manifest)
                    .await
            })
        })
    }

    /// Open a content-addressed image using a lazy iterator of bytes per digest.
    fn pull_from(&self, py: Python<'_>, digest: &str, open_blob: Py<PyAny>) -> Result<ImageIndex> {
        py.detach(|| {
            self.runtime.block_on(async {
                let source = BlobSource::External(Arc::new(open_blob));
                let manifest = self.manifest(&source, digest).await?;
                self.fetch(source, manifest).await
            })
        })
    }

    fn push(&self, py: Python<'_>, reference: &str, index: ImageIndex) -> Result<String> {
        py.detach(|| {
            self.runtime
                .block_on(self.publish(reference.parse()?, index))
        })
    }

    /// Stream an OCI image layout to a binary writer. When the receiver
    /// shares the source content store, omit blobs already in that store.
    #[pyo3(signature = (reference, index, writer, *, include_external=true))]
    fn write_archive(
        &self,
        py: Python<'_>,
        reference: &str,
        index: ImageIndex,
        writer: Py<PyAny>,
        include_external: bool,
    ) -> Result<String> {
        py.detach(|| {
            archive::write_layout(self, reference.parse()?, index, writer, include_external)
        })
    }

    fn read_layer_file<'py>(
        &self,
        py: Python<'py>,
        layer: Layer,
        path: &str,
    ) -> Result<Bound<'py, PyBytes>> {
        let bytes = py.detach(|| {
            self.read_layer(&layer, |input| {
                archive::read_file(input, layer.media_type(), path)
            })
        })?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Split a regular-file tree by immediate subdirectory, grouping trees
    /// at or below the byte threshold. Each layer carries its directory hashes.
    fn split_directories(
        &self,
        py: Python<'_>,
        layer: Layer,
        directory: PathBuf,
        threshold: u64,
    ) -> Result<Vec<crate::split::Part>> {
        py.detach(|| {
            self.read_layer(&layer, |input| {
                crate::split::directories(input, &layer, &directory, threshold)
            })
        })
    }
}
