#pragma once

#include <QObject>
#include <QString>

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <vc_reader/native/reader_types.hpp>

class CWindow;
class Volume;

enum class VolumeAttachmentSelection {
    PreserveCurrent,
    SelectAttached,
};

enum class VolumeAttachmentPreparationFailure {
    None,
    NoProject,
    InvalidLocation,
    RemoteConfiguration,
};

namespace vcr::catalog { struct OpenDataManifest; }

struct VolumeAttachmentRequest {
    QString location;
    std::vector<std::string> tags;
    VolumeAttachmentSelection selection{VolumeAttachmentSelection::PreserveCurrent};
    // Names a location in the Open Data bucket; prepare() sets the project's
    // catalog, or the cached one when only that names it. When neither does, the
    // worker tries a refreshed cache, else a download when there is no catalog;
    // without one that names it such a location is not attached.
    std::shared_ptr<const vcr::catalog::OpenDataManifest> catalog;
};

struct VolumeAttachmentOutcome {
    bool success{false};
    bool alreadyAttached{false};
    QString error;
    QString volumeId;
    QString location;
    QString projectPath;
};

class VolumeAttachmentController final : public QObject
{
public:
    explicit VolumeAttachmentController(CWindow* window);

    bool prepare(
        const QString& location,
        std::vector<std::string> tags,
        VolumeAttachmentRequest* request,
        QString* errorMessage = nullptr,
        VolumeAttachmentPreparationFailure* failure = nullptr);
    bool start(
        VolumeAttachmentRequest request,
        std::function<void(const VolumeAttachmentOutcome&)> onFinished,
        QString* errorMessage = nullptr);
    bool inFlight() const;
private:
    struct TaskResult;

    CWindow* _window{nullptr};
    bool _inFlight{false};
};
