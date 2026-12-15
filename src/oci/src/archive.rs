//! Hash the tar stream and its deterministic gzip representation in a single pass.
use crate::{
    client::Client,
    index::ImageIndex,
    layer::{BlobSource, Layer},
};
use anyhow::{Context, Result, ensure};
use digest_io::HashWriter;
use flate2::{Compression, GzBuilder, read::MultiGzDecoder, write::GzEncoder};
use oci_client::{
    Reference,
    manifest::{
        IMAGE_LAYER_GZIP_MEDIA_TYPE, IMAGE_LAYER_MEDIA_TYPE, OCI_IMAGE_INDEX_MEDIA_TYPE,
        OciDescriptor, OciImageIndex,
    },
};
use pyo3::{prelude::*, types::PyBytes};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    os::unix::fs::PermissionsExt,
    path::{Component, Path},
    sync::Arc,
};
use tar::{Archive, Builder, Header, HeaderMode};
use tempfile::NamedTempFile;
use walkdir::WalkDir;

type Hashing<W> = HashWriter<Sha256, W>;
type Tar = Builder<Hashing<GzEncoder<Hashing<BufWriter<NamedTempFile>>>>>;

pub(crate) fn create(populate: impl FnOnce(&mut Tar) -> Result<()>) -> Result<Layer> {
    let out = Hashing::new(BufWriter::new(NamedTempFile::new()?));
    let gzip = GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(out, Compression::fast());
    let mut tar = Builder::new(Hashing::new(gzip));
    tar.mode(HeaderMode::Deterministic);
    tar.follow_symlinks(false);
    populate(&mut tar)?;
    let (diff_id, gzip) = tar.into_inner()?.into_parts();
    let (digest, out) = gzip.finish()?.into_parts();
    let file = out.into_inner().map_err(|e| e.into_error())?;
    Ok(Layer {
        descriptor: OciDescriptor {
            media_type: IMAGE_LAYER_GZIP_MEDIA_TYPE.into(),
            digest: format!("sha256:{}", hex::encode(digest.finalize())),
            size: file.as_file().metadata()?.len().try_into()?,
            ..Default::default()
        },
        diff_id: format!("sha256:{}", hex::encode(diff_id.finalize())),
        source: BlobSource::Local(Arc::new(file.into_temp_path())),
    })
}

pub(crate) fn validate(path: &Path) -> Result<()> {
    let name = path.to_str().context("non-UTF-8 archive path")?;
    ensure!(
        !name.contains(['\\', '\0'])
            && name
                .split('/')
                .all(|p| !matches!(p, "" | "." | "..") && !p.starts_with(".wh.")),
        "unsafe archive path {name:?}"
    );
    Ok(())
}

pub fn files(files: BTreeMap<String, Vec<u8>>) -> Result<Layer> {
    create(|tar| {
        for (name, bytes) in &files {
            let path = Path::new(name);
            validate(path)?;
            for parent in path.ancestors().skip(1) {
                ensure!(
                    !files.contains_key(parent.to_str().unwrap()),
                    "file/directory collision at {}",
                    parent.display()
                );
            }
            let mut h = Header::new_gnu();
            h.set_entry_type(tar::EntryType::Regular);
            h.set_uid(0);
            h.set_gid(0);
            h.set_size(bytes.len() as u64);
            h.set_mode(0o644);
            h.set_mtime(tar::DETERMINISTIC_TIMESTAMP);
            tar.append_data(&mut h, path, bytes.as_slice())?;
        }
        Ok(())
    })
}

fn internal_link(relative: &Path, target: &Path) -> bool {
    let mut depth = relative.components().count().saturating_sub(1);
    for component in target.components() {
        match component {
            Component::Normal(_) => depth += 1,
            Component::CurDir => (),
            Component::ParentDir if depth > 0 => depth -= 1,
            _ => return false,
        }
    }
    true
}

pub fn directory(
    source: &Path,
    destination: &Path,
    link_root: Option<&Path>,
    exclude_names: &[String],
) -> Result<Layer> {
    ensure!(
        source.is_dir(),
        "expected a directory: {}",
        source.display()
    );
    let source = source.canonicalize()?;
    let destination = destination.strip_prefix("/").unwrap_or(destination);
    if !destination.as_os_str().is_empty() {
        validate(destination)?;
    }
    let link_root = link_root.map(Path::canonicalize).transpose()?;
    create(|tar| {
        let entries = WalkDir::new(&source)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(|entry| {
                entry.depth() == 0
                    || !exclude_names
                        .iter()
                        .any(|n| entry.file_name() == n.as_str())
            });
        for entry in entries {
            let entry = entry?;
            if entry.depth() == 0 && destination.as_os_str().is_empty() {
                continue;
            }
            let mut path = entry.path().to_owned();
            let relative = path.strip_prefix(&source)?;
            let name = if entry.depth() == 0 {
                destination.to_owned()
            } else {
                destination.join(relative)
            };
            validate(&name)?;
            if entry.file_type().is_symlink() {
                let target = fs::read_link(&path)?;
                if internal_link(relative, &target) {
                    tar.append_path_with_name(&path, name)?;
                    continue;
                }
                // A caller can explicitly allow regular files in an external
                // content cache. Never traverse a linked directory.
                path = path.canonicalize()?;
                ensure!(
                    link_root
                        .as_ref()
                        .is_some_and(|root| path.starts_with(root))
                        && path.is_file(),
                    "symlink escapes source directory: {}",
                    name.display()
                );
            }
            let metadata = path.symlink_metadata()?;
            let mut h = Header::new_gnu();
            h.set_metadata_in_mode(&metadata, HeaderMode::Deterministic);
            // tar's default deterministic mode collapses 0751 and 0700 to 0755.
            h.set_mode(metadata.permissions().mode() & 0o777);
            if metadata.is_dir() {
                tar.append_data(&mut h, name, io::empty())?;
            } else {
                ensure!(
                    metadata.is_file(),
                    "unsupported file type: {}",
                    path.display()
                );
                let mut reader = File::open(&path)?.take(metadata.len());
                tar.append_data(&mut h, name, &mut reader)?;
                ensure!(
                    reader.limit() == 0 && reader.get_ref().metadata()?.len() == metadata.len(),
                    "file changed while archiving: {}",
                    path.display()
                );
            }
        }
        Ok(())
    })
}

pub(crate) fn decode<'a>(file: impl Read + 'a, media_type: &str) -> Result<Box<dyn Read + 'a>> {
    let reader = BufReader::new(file);
    Ok(match media_type {
        IMAGE_LAYER_GZIP_MEDIA_TYPE => Box::new(MultiGzDecoder::new(reader)),
        IMAGE_LAYER_MEDIA_TYPE => Box::new(reader),
        "application/vnd.oci.image.layer.v1.tar+zstd" => Box::new(zstd::Decoder::new(reader)?),
        _ => anyhow::bail!("unsupported compression: {media_type}"),
    })
}

/// Read only the requested regular file. Never unpack paths from the registry.
pub fn read_file(file: impl Read, media_type: &str, path: &str) -> Result<Vec<u8>> {
    let path = Path::new(path.strip_prefix('/').unwrap_or(path));
    validate(path)?;
    let mut archive = Archive::new(decode(file, media_type)?);
    let mut result = None;
    for entry in archive.entries()? {
        let mut entry = entry?;
        let name = entry.path()?;
        if name.strip_prefix(".").unwrap_or(&name) == path {
            ensure!(
                result.is_none() && entry.header().entry_type().is_file(),
                "ambiguous or non-regular archive entry {}",
                path.display()
            );
            ensure!(
                entry.size() <= 16 * 1024 * 1024,
                "metadata file exceeds 16 MiB"
            );
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes)?;
            result = Some(bytes);
        }
    }
    result.with_context(|| format!("missing layer file {}", path.display()))
}

struct Output(Py<PyAny>);

impl Write for Output {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        Python::attach(|py| -> PyResult<usize> {
            self.0
                .bind(py)
                .call_method1("write", (PyBytes::new(py, data),))?
                .extract()
        })
        .map_err(io::Error::other)
    }

    fn flush(&mut self) -> io::Result<()> {
        Python::attach(|py| self.0.call_method0(py, "flush"))
            .map(|_| ())
            .map_err(io::Error::other)
    }
}

pub fn write_layout(
    client: &Client,
    reference: Reference,
    index: ImageIndex,
    writer: Py<PyAny>,
    include_external: bool,
) -> Result<String> {
    let tag = reference.tag().context("expected a tagged image")?;
    let encoded = index.encode()?;
    let mut root = encoded.manifests.last().unwrap().0.clone();
    root.platform = None;
    root.annotations = Some(
        [
            ("io.containerd.image.name".into(), reference.whole()),
            ("org.opencontainers.image.ref.name".into(), tag.into()),
        ]
        .into(),
    );
    let hash = root.digest.clone();
    let selector = serde_json::to_vec(&OciImageIndex {
        schema_version: 2,
        media_type: Some(OCI_IMAGE_INDEX_MEDIA_TYPE.into()),
        manifests: vec![root],
        annotations: None,
        artifact_type: None,
    })?;
    let mut tar = Builder::new(BufWriter::with_capacity(1024 * 1024, Output(writer)));
    let mut append = |name: &str, size: u64, data: &mut dyn Read| -> Result<()> {
        let path = if name.contains(':') {
            format!("blobs/{}", name.replacen(':', "/", 1))
        } else {
            name.to_owned()
        };
        let mut header = Header::new_gnu();
        header.set_size(size);
        header.set_mode(0o644);
        let mut input = data.take(size + 1);
        tar.append_data(&mut header, path, &mut input)?;
        ensure!(input.limit() == 1, "incorrect size for {name}");
        Ok(())
    };
    let layout = br#"{"imageLayoutVersion":"1.0.0"}"#;
    append("oci-layout", layout.len() as u64, &mut &layout[..])?;
    append("index.json", selector.len() as u64, &mut &selector[..])?;
    for (hash, bytes) in encoded.configs {
        append(&hash, bytes.len() as u64, &mut &bytes[..])?;
    }
    for (entry, bytes) in encoded.manifests {
        append(&entry.digest, bytes.len() as u64, &mut &bytes[..])?;
    }
    for layer in index.unique_layers() {
        if include_external || !matches!(layer.source, BlobSource::External(_)) {
            append(
                layer.digest(),
                layer.size() as u64,
                &mut client.reader(layer)?,
            )?;
        }
    }
    tar.into_inner()?.flush()?;
    Ok(hash)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digest;
    use std::os::unix::fs::symlink;

    #[test]
    fn archive_metadata_digests_and_lifetime() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path();
        fs::create_dir(source.join("empty"))?;
        fs::write(source.join("run"), b"#!/bin/sh\n")?;
        fs::set_permissions(source.join("run"), fs::Permissions::from_mode(0o751))?;
        symlink("run", source.join("alias"))?;
        let layer = directory(source, Path::new("/opt/tool"), None, &[])?;
        fs::write(source.join("run"), b"#!/bin/sh\n")?;
        let second = directory(source, Path::new("opt/tool"), None, &[])?;
        assert_eq!(layer.digest(), second.digest());
        assert_eq!(layer.diff_id, second.diff_id);
        let BlobSource::Local(path) = &layer.source else {
            unreachable!()
        };
        let path = path.to_path_buf();
        let annotated = layer.with_annotation("key".into(), "v".into());
        assert_eq!(layer.annotation("key"), None);
        drop(layer);
        let data = fs::read(&path)?;
        assert_eq!(digest(&data), annotated.digest());
        assert_eq!(data.len() as i64, annotated.size());
        let mut tar = vec![];
        MultiGzDecoder::new(&data[..]).read_to_end(&mut tar)?;
        assert_eq!(digest(&tar), annotated.diff_id);
        let mut archive = Archive::new(&tar[..]);
        let mut names = vec![];
        for entry in archive.entries()? {
            let entry = entry?;
            names.push(entry.path()?.to_string_lossy().to_string());
            let h = entry.header();
            assert_eq!(
                (h.uid()?, h.gid()?, h.mtime()?),
                (0, 0, tar::DETERMINISTIC_TIMESTAMP)
            );
            if h.entry_type().is_symlink() {
                assert_eq!(&*entry.link_name()?.unwrap(), Path::new("run"));
            } else if h.entry_type().is_file() {
                assert_eq!(h.mode()?, 0o751);
            }
        }
        assert_eq!(
            names,
            [
                "opt/tool",
                "opt/tool/alias",
                "opt/tool/empty",
                "opt/tool/run"
            ]
        );
        drop(annotated);
        assert!(!path.exists());
        Ok(())
    }

    #[test]
    fn invalid_paths_and_collisions() -> Result<()> {
        for name in [
            "", "/etc/foo", "a/./b", "x//y", "x/../y", ".wh.file", "x\\y", "a\0b",
        ] {
            assert!(files(BTreeMap::from([(name.into(), vec![])])).is_err());
        }
        assert!(
            files(BTreeMap::from([
                ("a".into(), vec![]),
                ("a/b".into(), vec![])
            ]))
            .is_err()
        );
        let root = tempfile::tempdir()?;
        symlink("../outside", root.path().join("link"))?;
        assert!(directory(root.path(), Path::new("/tmp"), None, &[]).is_err());
        assert!(directory(root.path(), Path::new("/../x"), None, &[]).is_err());
        Ok(())
    }
}
