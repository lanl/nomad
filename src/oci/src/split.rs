//! Partition a data layer without ever extracting untrusted tar paths.
use crate::{archive, layer::Layer};
use anyhow::{Context, Result, ensure};
use digest_io::HashReader;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufWriter, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};
use tar::{Archive, EntryType, Header};

pub type Part = (BTreeMap<String, String>, Layer);

struct Entry {
    offset: u64,
    size: u64,
    mode: u32,
    kind: EntryType,
    hash: [u8; 32],
}

#[derive(Default)]
struct Directory {
    entries: BTreeMap<PathBuf, Entry>,
    size: u64,
}

fn part(data: &mut File, directories: BTreeMap<String, Directory>) -> Result<Part> {
    let mut hashes = BTreeMap::new();
    let layer = archive::create(|tar| {
        for (name, directory) in directories {
            // A directory can appear in differently grouped layers. Record a
            // stable fingerprint so a caller can detect conflicting contents.
            let mut hash = Sha256::new();
            for (path, item) in directory.entries {
                hash.update(path.as_os_str().as_encoded_bytes());
                hash.update([0, item.kind.as_byte()]);
                hash.update(item.mode.to_le_bytes());
                hash.update(item.hash);
                let mut header = Header::new_gnu();
                header.set_entry_type(item.kind);
                header.set_uid(0);
                header.set_gid(0);
                header.set_mode(item.mode);
                header.set_mtime(tar::DETERMINISTIC_TIMESTAMP);
                header.set_size(item.size);
                if item.size > 0 {
                    data.seek(SeekFrom::Start(item.offset))?;
                }
                let mut body = data.take(item.size);
                tar.append_data(&mut header, path, &mut body)?;
                ensure!(body.limit() == 0, "truncated split data");
            }
            hashes.insert(name, hex::encode(hash.finalize()));
        }
        Ok(())
    })?;
    Ok((hashes, layer))
}

/// Read the compressed source once. Keep only the directory index in memory.
/// A seekable spool lets us sort interleaved inputs and decide the partition
/// from the total regular-file bytes in each subtree.
pub fn directories(
    input: &mut dyn Read,
    layer: &Layer,
    directory: &Path,
    threshold: u64,
) -> Result<Vec<Part>> {
    let root = directory.strip_prefix("/").unwrap_or(directory);
    archive::validate(root)?;
    let decoded = archive::decode(input, layer.media_type())?;
    let mut tar = Archive::new(HashReader::<Sha256, _>::new(decoded));
    let mut directories = BTreeMap::<String, Directory>::new();
    let mut spool = BufWriter::new(tempfile::tempfile()?);
    let mut offset = 0;
    for member in tar.entries()? {
        let mut file = member?;
        let path = file.path()?;
        let path = path.to_str().context("non-UTF-8 archive path")?;
        let path = path.strip_prefix("./").unwrap_or(path);
        let kind = file.header().entry_type();
        let size = file.size();
        ensure!(
            kind.is_file() || (kind.is_dir() && size == 0),
            "expected regular files and directories, got {}",
            path
        );
        let path = if kind.is_dir() {
            path.strip_suffix('/').unwrap_or(path)
        } else {
            path
        };
        if kind.is_dir() && (path.is_empty() || path == ".") {
            continue;
        }
        let path = PathBuf::from(path);
        archive::validate(&path)?;
        if kind.is_dir() && root.starts_with(&path) {
            continue;
        }
        let relative = path
            .strip_prefix(root)
            .context("entry outside split directory")?;
        let mut components = relative.iter();
        let name = components.next().context("expected a subdirectory")?;
        ensure!(
            kind.is_dir() || components.next().is_some(),
            "expected a subdirectory"
        );
        let group = directories
            .entry(name.to_string_lossy().into_owned())
            .or_default();
        let mode = file.header().mode()? & 0o777;
        let mut body = HashReader::<Sha256, _>::new(&mut file);
        ensure!(
            io::copy(&mut body, &mut spool)? == size,
            "truncated archive entry"
        );
        let entry = Entry {
            offset,
            size,
            mode,
            kind,
            hash: body.finalize().into(),
        };
        ensure!(
            group.entries.insert(path, entry).is_none(),
            "duplicate archive entry"
        );
        offset += size;
        group.size += size;
    }
    let mut raw = tar.into_inner();
    io::copy(&mut raw, &mut io::sink())?;
    ensure!(
        format!("sha256:{}", hex::encode(raw.finalize())) == layer.diff_id,
        "incorrect layer DiffID"
    );
    let mut data = spool.into_inner().map_err(|e| e.into_error())?;
    let mut small = BTreeMap::new();
    let mut result = vec![];
    for (name, directory) in directories {
        for path in directory.entries.keys() {
            for parent in path.ancestors().skip(1) {
                if let Some(ancestor) = directory.entries.get(parent) {
                    ensure!(
                        ancestor.kind.is_dir(),
                        "file/directory collision at {}",
                        parent.display()
                    );
                }
            }
        }
        if directory.size > threshold {
            result.push(part(&mut data, BTreeMap::from([(name, directory)]))?);
        } else {
            small.insert(name, directory);
        }
    }
    if !small.is_empty() {
        result.push(part(&mut data, small)?);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{archive::create, layer::BlobSource};

    fn input(entries: &[(&str, &[u8])], timestamp: u64) -> Result<Layer> {
        create(|tar| {
            for (path, bytes) in entries {
                let mut header = Header::new_gnu();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o751);
                header.set_mtime(timestamp);
                header.set_uid(timestamp);
                tar.append_data(&mut header, path, *bytes)?;
            }
            Ok(())
        })
    }

    fn split(layer: &Layer) -> Result<Vec<Part>> {
        let BlobSource::Local(path) = &layer.source else {
            unreachable!()
        };
        directories(&mut File::open(&**path)?, layer, Path::new("/files"), 4)
    }

    #[test]
    fn deterministic_split_by_directory_size() -> Result<()> {
        let mut entries: [(&str, &[u8]); 4] = [
            ("files/a/one", b"abc"),
            ("files/b/exact", b"1234"),
            ("files/a/two", b"de"),
            ("files/c/tiny", b"."),
        ];
        let first = split(&input(&entries, 123)?)?;
        entries.reverse();
        let second = split(&input(&entries, 789)?)?;
        assert_eq!(first.len(), 2);
        assert_eq!(second.len(), 2);
        for ((names, layer), (other, other_layer)) in first.iter().zip(&second) {
            assert_eq!(names, other);
            assert_eq!(layer.digest(), other_layer.digest());
            assert_eq!(layer.diff_id, other_layer.diff_id);
        }
        assert_eq!(first[0].0.len(), 1);
        assert!(first[0].0.contains_key("a"));
        assert_eq!(first[1].0.len(), 2);
        let BlobSource::Local(path) = &first[0].1.source else {
            unreachable!()
        };
        let mut tar = Archive::new(archive::decode(
            File::open(&**path)?,
            first[0].1.media_type(),
        )?);
        let mut contents = vec![];
        for entry in tar.entries()? {
            let mut entry = entry?;
            assert_eq!(entry.header().mode()?, 0o751);
            assert_eq!(entry.header().uid()?, 0);
            entry.read_to_end(&mut contents)?;
        }
        assert_eq!(contents, b"abcde");
        Ok(())
    }

    #[test]
    fn reject_collisions_links_and_unrelated_files() -> Result<()> {
        for names in [
            ["files/x/a", "files/x/a"],
            ["files/x/a/b", "files/x/a"],
            ["files/x/a", "elsewhere/file"],
            ["files/x/a", "files/unexpected"],
            ["files/x/a", "files/x/.wh.other"],
        ] {
            let layer = input(&names.map(|name| (name, b"value".as_slice())), 0)?;
            assert!(split(&layer).is_err());
        }
        let link = create(|tar| {
            let mut header = Header::new_gnu();
            header.set_entry_type(EntryType::Symlink);
            header.set_size(0);
            tar.append_link(&mut header, "files/x/link", "/tmp/target")?;
            Ok(())
        })?;
        assert!(split(&link).is_err());
        let mut forged = input(&[("files/a/file", b"abc")], 0)?;
        forged.diff_id = crate::digest(b"incorrect");
        assert!(split(&forged).is_err());
        Ok(())
    }
}
