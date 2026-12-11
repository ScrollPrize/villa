#include "SessionRecovery.hpp"

#include "VCSettings.hpp"
#include "vc/ui/VCCollection.hpp"

#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QFutureWatcher>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLockFile>
#include <QSaveFile>
#include <QSet>
#include <QSettings>
#include <QSysInfo>
#include <QTimer>
#include <QtConcurrent/QtConcurrentRun>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <set>
#include <fstream>
#include <memory>
#include <system_error>

namespace {

const QString kSessionPrefix = QStringLiteral("session-");
const QString kLockFile = QStringLiteral("session.lock");
const QString kRecordFile = QStringLiteral("session.json");
const QString kPointsFile = QStringLiteral("points.json");
constexpr int kRecordVersion = 1;
// The key under which a points copy names the voxels its points are in.
constexpr const char* kPointsVoxelsKey = "vc3d_recovery_volume";

std::string localPath(const QString& path)
{
    return QFile::encodeName(path).toStdString();
}

// Lock files this process holds through takeLock().
QSet<QString>& locksHeldHere()
{
    static QSet<QString> held;
    return held;
}

// Takes a session folder's lock, or returns null when a running VC3D holds
// it. QLockFile treats a lock whose process has died as stale and takes it
// over, which is how a crashed session shows up here. It cannot tell a dead
// process that had this process's PID (containers often reuse PIDs) from
// this one, so such a lock that this process does not hold is stale too.
std::shared_ptr<QLockFile> takeLock(const QString& directory)
{
    const QString path = QDir(directory).filePath(kLockFile);
    auto lock = std::make_unique<QLockFile>(path);
    lock->setStaleLockTime(0);
    if (!lock->tryLock(0)) {
        qint64 pid = 0;
        QString host;
        QString application;
        const bool deadTwin = !locksHeldHere().contains(path) &&
                              lock->getLockInfo(&pid, &host, &application) &&
                              pid == QCoreApplication::applicationPid() &&
                              host == QSysInfo::machineHostName();
        // Unreadable locks count as held, so nothing is offered or pruned.
        if (!deadTwin || !lock->removeStaleLockFile() || !lock->tryLock(0)) {
            return nullptr;
        }
    }
    locksHeldHere().insert(path);
    return std::shared_ptr<QLockFile>(lock.release(), [path](QLockFile* held) {
        locksHeldHere().remove(path);
        delete held;  // Unlocks
    });
}

bool heldByRunningSession(const QString& directory)
{
    return takeLock(directory) == nullptr;
}

bool isTemporaryCollection(const std::string& name)
{
    return SessionRecovery::temporaryCollections().contains(QString::fromStdString(name));
}

// Whether a recovery copy keeps a collection. Segment correction points
// (anchored collections) are left out, since the object store keeps them with
// their surface, and so are the seeding panel's temporary previews.
bool isRecoverable(const PointCollections::Collection& collection)
{
    return !collection.anchor2d && !isTemporaryCollection(collection.name);
}

// The part of the collections a recovery copy keeps, or null when that has
// no points. Only the kept collections are copied; `ids` gets their ids.
std::shared_ptr<const PointCollections> recoverablePoints(const PointCollections& live,
                                                          int* collections,
                                                          int* points,
                                                          std::set<uint64_t>* ids)
{
    auto copy = std::make_shared<PointCollections>(live.subset(isRecoverable));
    *collections = 0;
    *points = 0;
    ids->clear();
    for (const auto& [id, collection] : copy->getAllCollections()) {
        ++*collections;
        *points += static_cast<int>(collection.points.size());
        ids->insert(id);
    }
    return *points > 0 ? copy : nullptr;
}

// One background write: the points copy (or its removal), then the record.
struct SessionWrite
{
    QString directory;
    std::shared_ptr<const PointCollections> points;  // Null: no points to keep
    // The voxels of the points, written into the copy itself: the copy and
    // the record are replaced one after the other, and a crash in between
    // must not pair the points with another volume's voxels.
    nlohmann::json voxels;
    QByteArray record;
};

// Writes the points as PointCollections::saveToJSON does (its readers ignore
// other keys), with their voxels, in one pass: the path may be a pipe.
bool savePointsWithVoxels(const PointCollections& points, const std::string& path, const nlohmann::json& voxels)
{
    nlohmann::json document = nlohmann::json::object();
    document["vc_pointcollections_json_version"] = "1";  // PointCollections' format
    nlohmann::json collections = nlohmann::json::object();
    for (const auto& [id, collection] : points.getAllCollections()) {
        nlohmann::json entry;
        to_json(entry, collection);
        collections[std::to_string(id)] = std::move(entry);
    }
    document["collections"] = std::move(collections);
    document[kPointsVoxelsKey] = voxels;
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        return false;
    }
    out << document.dump(4);
    out.flush();
    if (!out.good()) {
        return false;
    }
    out.close();
    return !out.fail();
}

bool writeSession(const SessionWrite& job)
{
    const QString pointsPath = QDir(job.directory).filePath(kPointsFile);
    if (job.points) {
        // Write beside the copy and rename over it, so a crash mid-write
        // leaves the previous copy intact.
        const QString temporary = pointsPath + QStringLiteral(".tmp");
        bool saved = savePointsWithVoxels(*job.points, localPath(temporary), job.voxels);
        if (saved) {
            std::error_code error;
            std::filesystem::rename(localPath(temporary), localPath(pointsPath), error);
            saved = !error;
        }
        if (!saved) {
            QFile::remove(temporary);
            return false;
        }
    } else if (QFileInfo::exists(pointsPath) && !QFile::remove(pointsPath)) {
        return false;
    }
    QSaveFile file(QDir(job.directory).filePath(kRecordFile));
    return file.open(QIODevice::WriteOnly) && file.write(job.record) == job.record.size() && file.commit();
}

// Session folders under directory. Symbolic links are skipped, so pruning
// and Discard never delete what a link points to.
QFileInfoList sessionFolders(const QString& directory)
{
    return QDir(directory).entryInfoList({kSessionPrefix + QStringLiteral("*")},
                                         QDir::Dirs | QDir::NoDotAndDotDot | QDir::NoSymLinks);
}

// A folder that another VC3D may be creating right now: it has no record yet
// and changed in the last minute. begin() makes the folder before it takes
// the lock, so in between such a folder looks like a crashed session's.
// Pruning and listing leave it alone, and do not even try its lock, which
// would make that VC3D's begin() fail.
constexpr int kFreshFolderSeconds = 60;

bool mayBeStarting(const QFileInfo& folder)
{
    if (QFileInfo::exists(QDir(folder.absoluteFilePath()).filePath(kRecordFile))) {
        return false;
    }
    const QDateTime changed = folder.lastModified();
    return changed.isValid() && changed.secsTo(QDateTime::currentDateTime()) < kFreshFolderSeconds;
}

SessionRecovery::LeftoverSession readLeftover(const QString& directory)
{
    SessionRecovery::LeftoverSession session;
    session.directory = directory;
    QFile file(QDir(directory).filePath(kRecordFile));
    if (file.open(QIODevice::ReadOnly)) {
        const QJsonObject record = QJsonDocument::fromJson(file.readAll()).object();
        session.projectPath = record.value(QStringLiteral("project")).toString();
        session.segmentId = record.value(QStringLiteral("segment")).toString();
        session.started = QDateTime::fromString(record.value(QStringLiteral("started")).toString(), Qt::ISODate);
        session.updated = QDateTime::fromString(record.value(QStringLiteral("updated")).toString(), Qt::ISODate);
        session.collectionCount = record.value(QStringLiteral("collections")).toInt();
        session.pointCount = record.value(QStringLiteral("points")).toInt();
        const QJsonObject volume = record.value(QStringLiteral("volume")).toObject();
        session.volumeId = volume.value(QStringLiteral("id")).toString();
        session.annotationVolume = volume.value(QStringLiteral("annotation_volume")).toString();
        const double scale = volume.value(QStringLiteral("scale")).toDouble(1.0);
        session.annotationScale = std::isfinite(scale) && scale > 0 ? scale : 1.0;
    }
    if (!session.updated.isValid()) {
        session.updated = QFileInfo(directory).lastModified();
    }
    // A copy that names its voxels is in those, whatever the record says: the
    // record may be from the write before it, when VC3D stopped in between.
    // Copies written before VC3D named them use the record's.
    if (QFile points(QDir(directory).filePath(kPointsFile)); points.open(QIODevice::ReadOnly)) {
        const QJsonObject copy = QJsonDocument::fromJson(points.readAll()).object();
        if (const QJsonValue named = copy.value(QString::fromLatin1(kPointsVoxelsKey)); named.isObject()) {
            const QJsonObject volume = named.toObject();
            session.volumeId = volume.value(QStringLiteral("id")).toString();
            session.annotationVolume = volume.value(QStringLiteral("annotation_volume")).toString();
            const double scale = volume.value(QStringLiteral("scale")).toDouble(1.0);
            session.annotationScale = std::isfinite(scale) && scale > 0 ? scale : 1.0;
            // And it holds what it holds, whatever the record counted.
            const QJsonObject collections = copy.value(QStringLiteral("collections")).toObject();
            session.collectionCount = int(collections.size());
            session.pointCount = 0;
            for (auto it = collections.constBegin(); it != collections.constEnd(); ++it) {
                session.pointCount += int(it.value().toObject().value(QStringLiteral("points")).toObject().size());
            }
        }
    }
    return session;
}

} // namespace

QString SessionRecovery::LeftoverSession::pointsFile() const
{
    return QDir(directory).filePath(kPointsFile);
}

bool SessionRecovery::LeftoverSession::hasPoints() const
{
    return pointCount > 0 && QFileInfo::exists(pointsFile());
}

const QStringList& SessionRecovery::temporaryCollections()
{
    // SeedingWidget's path peaks: recomputed on demand.
    static const QStringList names{QStringLiteral("seeding_peaks")};
    return names;
}

SessionRecovery::SessionRecovery(QString directory, QObject* parent)
    : QObject(parent)
    , _directory(std::move(directory))
    , _saveTimer(new QTimer(this))
    , _writeWatcher(new QFutureWatcher<bool>(this))
{
    _saveTimer->setSingleShot(true);
    connect(_saveTimer, &QTimer::timeout, this, &SessionRecovery::flush);
    connect(_writeWatcher, &QFutureWatcher<bool>::finished, this, [this]() {
        collectWrite();
        if (_flushPending) {
            flush();
        }
    });
}

SessionRecovery::~SessionRecovery()
{
    // Leave the folder complete, as a crash after the write would.
    if (_write.isValid()) {
        _write.waitForFinished();
    }
}

QString SessionRecovery::defaultDirectory()
{
    return QDir(QFileInfo(vc3d::settingsFilePath()).absolutePath()).filePath(QStringLiteral("recovery"));
}

bool SessionRecovery::enabledInSettings()
{
    const QSettings settings(vc3d::settingsFilePath(), QSettings::IniFormat);
    return settings
        .value(vc3d::settings::backup::SESSION_RECOVERY, vc3d::settings::backup::SESSION_RECOVERY_DEFAULT)
        .toBool();
}

bool SessionRecovery::begin(VCCollection* collection)
{
    if (_lock) {
        return true;
    }
    const QDateTime now = QDateTime::currentDateTimeUtc();
    const QString name = kSessionPrefix + now.toString(QStringLiteral("yyyyMMdd-HHmmss-zzz-")) +
                         QString::number(QCoreApplication::applicationPid());
    const QString directory = QDir(_directory).filePath(name);
    auto lock = QDir().mkpath(directory) ? takeLock(directory) : nullptr;
    if (!lock) {
        _writeFailed = true;
        emit writeFailed(tr("Could not create the crash recovery folder %1. Crash recovery is off "
                            "until VC3D restarts.")
                             .arg(QDir::toNativeSeparators(directory)));
        return false;
    }
    _lock = std::move(lock);
    _sessionDir = directory;
    _started = now;

    _collection = collection;
    if (collection) {
        // Changes to segment correction points and the temporary previews
        // alone leave the copy as it is, and are not copied.
        const auto changedIn = [this](uint64_t id) {
            if (isCopied(id)) {
                scheduleSave();
            }
        };
        connect(collection, &VCCollection::collectionChanged, this, changedIn);
        connect(collection, &VCCollection::collectionsAdded, this, [this](const std::vector<uint64_t>& ids) {
            if (std::any_of(ids.begin(), ids.end(), [this](uint64_t id) { return isCopied(id); })) {
                scheduleSave();
            }
        });
        connect(collection, &VCCollection::collectionRemoved, this, changedIn);
        connect(collection, &VCCollection::pointAdded, this,
                [changedIn](const ColPoint& point) { changedIn(point.collectionId); });
        connect(collection, &VCCollection::pointsAdded, this, [this](const std::vector<ColPoint>& points) {
            if (std::any_of(points.begin(), points.end(),
                            [this](const ColPoint& point) { return isCopied(point.collectionId); })) {
                scheduleSave();
            }
        });
        connect(collection, &VCCollection::pointChanged, this,
                [changedIn](const ColPoint& point) { changedIn(point.collectionId); });
        connect(collection, &VCCollection::pointRemoved, this,
                [changedIn](vc::PointRef point) { changedIn(point.collectionId); });
        connect(collection, &VCCollection::pointsRemoved, this, [this](const std::vector<vc::PointRef>& points) {
            if (std::any_of(points.begin(), points.end(),
                            [this](const vc::PointRef& point) { return isCopied(point.collectionId); })) {
                scheduleSave();
            }
        });
    }
    if (auto* app = QCoreApplication::instance()) {
        connect(app, &QCoreApplication::aboutToQuit, this, &SessionRecovery::markCleanExit);
    }
    flush();
    pruneLeftovers();
    return true;
}

void SessionRecovery::setProject(const QString& path)
{
    if (path == _projectPath) {
        return;
    }
    _projectPath = path;
    _segmentId.clear();
    _volumeId.clear();
    _annotationVolume.clear();
    _annotationScale = 1.0;
    flush();
}

void SessionRecovery::setVolume(const QString& volumeId, const QString& annotationVolume, double scale)
{
    if (volumeId == _volumeId && annotationVolume == _annotationVolume && scale == _annotationScale) {
        return;
    }
    _volumeId = volumeId;
    _annotationVolume = annotationVolume;
    _annotationScale = scale;
    flush();
}

void SessionRecovery::setSegment(const QString& segmentId)
{
    if (segmentId == _segmentId) {
        return;
    }
    _segmentId = segmentId;
    flush();
}

bool SessionRecovery::isCopied(uint64_t collectionId) const
{
    if (!_collection) {
        return false;
    }
    // Recoverable now, or in the last copy: a collection moving out of the
    // copied set (or removed) changes the copy too.
    const auto& collections = _collection->getAllCollections();
    const auto found = collections.find(collectionId);
    return (found != collections.end() && isRecoverable(found->second)) || _copiedIds.contains(collectionId);
}

void SessionRecovery::scheduleSave()
{
    // Not restarted by later changes, so a steady stream of edits is still
    // saved every few seconds.
    if (!_sessionDir.isEmpty() && !_writeFailed && !_saveTimer->isActive()) {
        _saveTimer->start(kSaveDelayMs);
    }
}

void SessionRecovery::flush()
{
    _saveTimer->stop();
    collectWrite();
    if (_sessionDir.isEmpty() || _writeFailed) {
        _flushPending = false;
        return;
    }
    if (_write.isValid()) {
        _flushPending = true;  // Written when the running write finishes
        return;
    }
    _flushPending = false;

    // Copying the kept collections is cheap; serializing them is not, so
    // that happens on a worker thread.
    std::shared_ptr<const PointCollections> points;
    _collectionCount = 0;
    _pointCount = 0;
    _copiedIds.clear();
    if (_collection) {
        points = recoverablePoints(*_collection, &_collectionCount, &_pointCount, &_copiedIds);
    }

    QJsonObject record;
    record[QStringLiteral("version")] = kRecordVersion;
    record[QStringLiteral("pid")] = static_cast<qint64>(QCoreApplication::applicationPid());
    record[QStringLiteral("started")] = _started.toString(Qt::ISODateWithMs);
    record[QStringLiteral("updated")] = QDateTime::currentDateTimeUtc().toString(Qt::ISODateWithMs);
    record[QStringLiteral("project")] = _projectPath;
    record[QStringLiteral("segment")] = _segmentId;
    if (!_annotationVolume.isEmpty()) {
        QJsonObject volume;
        volume[QStringLiteral("id")] = _volumeId;
        volume[QStringLiteral("annotation_volume")] = _annotationVolume;
        volume[QStringLiteral("scale")] = _annotationScale;
        record[QStringLiteral("volume")] = volume;
    }
    record[QStringLiteral("collections")] = _collectionCount;
    record[QStringLiteral("points")] = _pointCount;
    // The same voxels go into the points copy; empty when none are recorded.
    nlohmann::json voxels = nlohmann::json::object();
    if (!_annotationVolume.isEmpty()) {
        voxels["id"] = _volumeId.toStdString();
        voxels["annotation_volume"] = _annotationVolume.toStdString();
        voxels["scale"] = _annotationScale;
    }

    _write = QtConcurrent::run(writeSession, SessionWrite{_sessionDir, std::move(points), std::move(voxels),
                                                          QJsonDocument(record).toJson()});
    _writeWatcher->setFuture(_write);
}

bool SessionRecovery::isWriting() const
{
    return _write.isValid() && !_write.isFinished();
}

bool SessionRecovery::waitForWrite()
{
    for (;;) {
        if (_write.isValid()) {
            _write.waitForFinished();
        }
        collectWrite();
        if (!_flushPending || _writeFailed) {
            return !_writeFailed;
        }
        flush();  // The write that was waiting for the one just finished
    }
}

bool SessionRecovery::writeNow()
{
    flush();
    return waitForWrite() && !_sessionDir.isEmpty() && _pointCount > 0 &&
           QFileInfo::exists(QDir(_sessionDir).filePath(kPointsFile));
}

// Takes the result of a finished write, once.
void SessionRecovery::collectWrite()
{
    if (!_write.isValid() || !_write.isFinished()) {
        return;
    }
    const bool written = _write.result();
    _write = QFuture<bool>();
    if (!written && !_writeFailed) {
        _writeFailed = true;
        _flushPending = false;
        emit writeFailed(tr("Could not write the crash recovery copy in %1. Crash recovery is off "
                            "until VC3D restarts.")
                             .arg(QDir::toNativeSeparators(_sessionDir)));
    }
}

void SessionRecovery::markCleanExit()
{
    _saveTimer->stop();
    _flushPending = false;
    if (_collection) {
        disconnect(_collection, nullptr, this, nullptr);
        _collection = nullptr;
    }
    waitForWrite();
    if (_sessionDir.isEmpty()) {
        return;
    }
    _lock.reset();  // Unlocks
    QDir(_sessionDir).removeRecursively();
    _sessionDir.clear();
}

std::vector<SessionRecovery::LeftoverSession> SessionRecovery::leftoverSessions() const
{
    std::vector<LeftoverSession> sessions;
    const QFileInfoList folders = sessionFolders(_directory);
    for (const QFileInfo& folder : folders) {
        const QString directory = folder.absoluteFilePath();
        if (directory == QFileInfo(_sessionDir).absoluteFilePath() || mayBeStarting(folder) ||
            heldByRunningSession(directory)) {
            continue;
        }
        LeftoverSession session = readLeftover(directory);
        if (session.hasPoints()) {
            sessions.push_back(std::move(session));
        }
    }
    std::sort(sessions.begin(), sessions.end(), [](const LeftoverSession& a, const LeftoverSession& b) {
        return a.updated > b.updated;
    });
    return sessions;
}

void SessionRecovery::pruneLeftovers()
{
    // Folders with nothing to recover go at once; otherwise keep the newest few.
    const QFileInfoList folders = sessionFolders(_directory);
    for (const QFileInfo& folder : folders) {
        const QString directory = folder.absoluteFilePath();
        if (directory == QFileInfo(_sessionDir).absoluteFilePath() || mayBeStarting(folder) ||
            heldByRunningSession(directory)) {
            continue;
        }
        const LeftoverSession session = readLeftover(directory);
        if (!session.hasPoints()) {
            discard(session);
        }
    }
    const auto sessions = leftoverSessions();
    for (std::size_t i = kMaxLeftoverSessions; i < sessions.size(); ++i) {
        discard(sessions[i]);
    }
}

std::shared_ptr<QLockFile> SessionRecovery::claim(const LeftoverSession& session)
{
    return session.directory.isEmpty() ? nullptr : takeLock(session.directory);
}

bool SessionRecovery::restorePoints(const LeftoverSession& session,
                                    VCCollection* collection,
                                    QString* error,
                                    double scale,
                                    QString* note)
{
    QString problem;
    PointCollections::MergeOutcome merged;
    if (!collection || !session.hasPoints()) {
        problem = tr("no saved points");
    } else if (merged = collection->mergeUnanchoredFromJSON(localPath(session.pointsFile()), scale); !merged.ok) {
        problem = tr("%1 could not be read: %2")
                      .arg(QDir::toNativeSeparators(session.pointsFile()), QString::fromStdString(merged.error));
    }
    if (error) {
        *error = problem;
    }
    if (note) {
        QStringList renamed;
        for (const auto& [from, to] : merged.renamed) {
            renamed << tr("%1 as %2").arg(QString::fromStdString(from), QString::fromStdString(to));
        }
        *note = renamed.isEmpty()
            ? QString()
            : tr("Collections that differ from their saved versions came back beside them: %1.").arg(renamed.join(", "));
    }
    return problem.isEmpty();
}

bool SessionRecovery::discard(const LeftoverSession& session)
{
    // Never through a symbolic link: removeRecursively would empty its target.
    return !session.directory.isEmpty() && !QFileInfo(session.directory).isSymLink() &&
           QDir(session.directory).removeRecursively();
}
