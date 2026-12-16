//! The range cache's default eviction follows the store the process serves
//! (its own test binary: it sets process-wide state).

use namidb_storage::range_cache::{
    note_primary_store_uri, primary_store_locality, ImmutableRangeCache, RangeCacheConfig,
    RangeCacheEviction, StoreLocality,
};

#[tokio::test]
async fn the_first_store_recorded_decides_the_default_eviction() {
    assert_eq!(primary_store_locality(), StoreLocality::Unknown);
    // Unknown schemes record nothing.
    note_primary_store_uri("ftp://elsewhere");
    assert_eq!(primary_store_locality(), StoreLocality::Unknown);
    note_primary_store_uri("s3://bucket/prefix?ns=tenant");
    assert_eq!(primary_store_locality(), StoreLocality::Remote);
    // The first store wins.
    note_primary_store_uri("file:///data?ns=tenant");
    assert_eq!(primary_store_locality(), StoreLocality::Remote);

    // A small RAM tier (8 MiB) that would evict with LRU in front of a
    // local store evicts with S3-FIFO in front of the object store.
    let config = RangeCacheConfig::memory_only(8 * 1024 * 1024);
    assert_eq!(config.store, StoreLocality::Remote);
    assert_eq!(config.eviction, RangeCacheEviction::Auto);
    let cache = ImmutableRangeCache::open(config).await.unwrap();
    assert_eq!(cache.config().eviction, RangeCacheEviction::S3Fifo);
    cache.close().await.unwrap();

    let mut local = RangeCacheConfig::memory_only(8 * 1024 * 1024);
    local.store = StoreLocality::Local;
    let cache = ImmutableRangeCache::open(local).await.unwrap();
    assert_eq!(cache.config().eviction, RangeCacheEviction::Lru);
    cache.close().await.unwrap();
}
