#pragma once

#include <QComboBox>
#include <QEvent>

namespace vc3d {

class VolumePathTooltipFilter final : public QObject
{
public:
    explicit VolumePathTooltipFilter(QComboBox* combo) : QObject(combo) {}
protected:
    bool eventFilter(QObject* watched, QEvent* event) override
    {
        if (event->type() == QEvent::ToolTip) {
            auto* combo = static_cast<QComboBox*>(watched);
            combo->setToolTip(combo->currentData(Qt::ToolTipRole).toString());
        }
        return false;
    }
};

// Add a volume to a selector. `placementIssue` - why no registration places
// the volume in the project's reference frame (CState::volumePlacement) -
// marks the item with "!" and leads its tooltip; empty for a placed volume.
inline void addVolumeComboItem(QComboBox* combo, const QString& label, const QString& id, const QString& sourcePath,
                               const QString& placementIssue)
{
    combo->addItem(placementIssue.isEmpty() ? label : QStringLiteral("! %1").arg(label), QVariant(id));
    combo->setItemData(combo->count() - 1,
                       placementIssue.isEmpty() ? sourcePath : QStringLiteral("%1\n\n%2").arg(placementIssue, sourcePath),
                       Qt::ToolTipRole);
}

inline void refreshVolumeComboTooltip(QComboBox* combo)
{
    if (!combo->property("vcVolumePathTooltip").toBool()) {
        combo->setProperty("vcVolumePathTooltip", true);
        combo->installEventFilter(new VolumePathTooltipFilter(combo));
        QObject::connect(combo, &QComboBox::currentIndexChanged, combo, [combo] {
            combo->setToolTip(combo->currentData(Qt::ToolTipRole).toString());
        });
    }
    // Population often blocks signals, so initialize explicitly as well.
    combo->setToolTip(combo->currentData(Qt::ToolTipRole).toString());
}

} // namespace vc3d
