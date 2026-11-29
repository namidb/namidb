//! 3.6 c-replica: the object store a read replica serves from.
//!
//! A read replica follows a namespace another process writes. Whatever path
//! a request takes through the engine, the replica must never write a
//! namespace object: no manifest, pointer, WAL segment, SST, checkpoint or
//! sweep deletion. [`ReplicaStore`] wraps the real store and refuses every
//! mutation with `PermissionDenied`, except under `manifest/pins/` — the
//! retention leases a follower writes so the primary's sweep keeps the files
//! of the versions it reads (and deletes again when it lets go).
//!
//! The refusal is the last line: the replica's request paths refuse writes
//! long before they reach storage. Every refused call is counted
//! ([`refused_writes`]) so a path that slips through shows up in the
//! metrics instead of in the primary's namespace.

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use futures::stream::{BoxStream, StreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt as _, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
};

static REFUSED_WRITES: AtomicU64 = AtomicU64::new(0);

/// Mutations a [`ReplicaStore`] refused (process-wide).
pub fn refused_writes() -> u64 {
    REFUSED_WRITES.load(Ordering::Relaxed)
}

/// Whether `location` is a retention lease (`<ns>/manifest/pins/<id>.json`),
/// the one object family a follower writes.
pub fn is_lease_path(location: &Path) -> bool {
    let parts: Vec<_> = location.parts().collect();
    parts.len() >= 3 && {
        let n = parts.len();
        parts[n - 3].as_ref() == "manifest"
            && parts[n - 2].as_ref() == "pins"
            && parts[n - 1].as_ref().ends_with(".json")
    }
}

#[derive(Debug)]
struct ReplicaWriteRefused;

impl std::fmt::Display for ReplicaWriteRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("this server is a read replica and never writes namespace objects")
    }
}

impl std::error::Error for ReplicaWriteRefused {}

fn refuse(location: &Path) -> object_store::Error {
    REFUSED_WRITES.fetch_add(1, Ordering::Relaxed);
    tracing::warn!(path = %location, "read replica refused an object-store write");
    object_store::Error::PermissionDenied {
        path: location.to_string(),
        source: Box::new(ReplicaWriteRefused),
    }
}

/// Read-only view of an object store for a read replica: reads, lists and
/// HEADs pass through; writes, copies, renames and deletes are refused except
/// for retention leases ([`is_lease_path`]).
#[derive(Debug)]
pub struct ReplicaStore {
    inner: Arc<dyn ObjectStore>,
}

impl ReplicaStore {
    pub fn wrap(inner: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
        Arc::new(Self { inner })
    }
}

impl std::fmt::Display for ReplicaStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ReplicaStore({})", self.inner)
    }
}

#[async_trait::async_trait]
impl ObjectStore for ReplicaStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if !is_lease_path(location) {
            return Err(refuse(location));
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        _opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(refuse(location))
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        // Leases are deleted in the real store one by one (a follower holds
        // one); anything else is answered with a refusal for that path and
        // never reaches it.
        let inner = Arc::clone(&self.inner);
        locations
            .then(move |location| {
                let inner = Arc::clone(&inner);
                async move {
                    match location {
                        Ok(path) if is_lease_path(&path) => {
                            inner.delete(&path).await.map(|()| path)
                        }
                        Ok(path) => Err(refuse(&path)),
                        Err(e) => Err(e),
                    }
                }
            })
            .boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        _from: &Path,
        to: &Path,
        _options: CopyOptions,
    ) -> object_store::Result<()> {
        Err(refuse(to))
    }

    async fn rename_opts(
        &self,
        from: &Path,
        _to: &Path,
        _options: RenameOptions,
    ) -> object_store::Result<()> {
        Err(refuse(from))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::TryStreamExt;
    use object_store::memory::InMemory;
    use object_store::ObjectStoreExt;

    #[tokio::test]
    async fn only_leases_are_written_and_deleted() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let data = Path::from("ns/a/manifest/pointer/p1.json");
        inner
            .put(&data, PutPayload::from_static(b"x"))
            .await
            .unwrap();
        let store = ReplicaStore::wrap(Arc::clone(&inner));
        let before = refused_writes();

        // Reads pass.
        assert_eq!(store.get(&data).await.unwrap().bytes().await.unwrap(), "x");
        // Data writes, copies and deletes are refused and leave the inner
        // store untouched.
        let other = Path::from("ns/a/wal/00001.wal");
        let err = store.put(&other, PutPayload::from_static(b"y")).await;
        assert!(matches!(
            err,
            Err(object_store::Error::PermissionDenied { .. })
        ));
        assert!(store.copy(&data, &other).await.is_err());
        assert!(store.delete(&data).await.is_err());
        assert!(inner.head(&data).await.is_ok());
        assert!(inner.head(&other).await.is_err());

        // A lease is written and deleted.
        let lease = Path::from("ns/a/manifest/pins/0190-lease.json");
        store
            .put(&lease, PutPayload::from_static(b"{}"))
            .await
            .unwrap();
        assert!(inner.head(&lease).await.is_ok());
        let deleted: Vec<_> = store
            .delete_stream(futures::stream::iter([Ok(lease.clone()), Ok(data.clone())]).boxed())
            .collect()
            .await;
        assert_eq!(deleted.len(), 2);
        assert!(deleted
            .iter()
            .any(|r| r.as_ref().is_ok_and(|p| *p == lease)));
        assert!(deleted.iter().any(|r| r.is_err()));
        assert!(inner.head(&lease).await.is_err());
        assert!(inner.head(&data).await.is_ok());
        assert!(refused_writes() >= before + 4);
        let listed: Vec<_> = store.list(None).try_collect().await.unwrap();
        assert_eq!(listed.len(), 1);
    }

    #[test]
    fn lease_paths() {
        assert!(is_lease_path(&Path::from("t/a/manifest/pins/x.json")));
        assert!(is_lease_path(&Path::from("a/manifest/pins/build-1.json")));
        assert!(!is_lease_path(&Path::from("a/manifest/pointer/p1.json")));
        assert!(!is_lease_path(&Path::from("a/manifest/pins")));
        assert!(!is_lease_path(&Path::from("a/sst/manifest/pins/x.sst")));
    }
}
