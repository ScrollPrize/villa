#pragma once
#include "internal/Database.hpp"

namespace vc::objects::detail {
// Resolve an immutable reference in the transaction's pinned store scope.
// The predicate is a storage lookup, never a fallback to another version.
// Consumers use the same lookup whether the reference is local or borrowed.
inline sqlite3* resolveReference(sqlite3* db, const std::function<bool(sqlite3*)>& matches)
{
    if (matches(db)) return db;
    const auto pool = activeStatementPools.find(db);
    return pool != activeStatementPools.end() && pool->second->referenceSource
        ? pool->second->referenceSource(matches) : nullptr;
}
// Resolve an immutable object-keyed reference using compiled UUID shard routes
// when a collection scope is attached, avoiding sibling shard scans.
inline sqlite3* resolveObjectReference(sqlite3* db, const std::string& objectUuid,
                                       const std::function<bool(sqlite3*)>& matches)
{
    const auto pool = activeStatementPools.find(db);
    if (pool != activeStatementPools.end() && pool->second->objectReferenceSource)
        return pool->second->objectReferenceSource(objectUuid, matches);
    return matches(db) ? db : nullptr;
}
}
