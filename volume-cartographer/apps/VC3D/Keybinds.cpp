#include "Keybinds.hpp"

#include <QKeyEvent>
#include <QString>

#include <iterator>

namespace vc3d::keybinds {

namespace {
constexpr const char* kSectionFileMenu = "File";
constexpr const char* kSectionViewMenu = "View";
constexpr const char* kSectionHelpMenu = "Help";
constexpr const char* kSectionViewerControls = "Viewer Controls";
constexpr const char* kSectionNavigation = "Navigation";
constexpr const char* kSectionLasagnaWorkspace = "Lasagna Workspace";
constexpr const char* kSectionRangeSlider = "Range Slider (Focused)";
constexpr const char* kSectionWrapAnnotation = "Same-Wrap Annotation (when enabled)";
// SpiralWorkspace binds this key for its own panes.
constexpr const char* kSectionSpiralWorkspace = "Spiral Workspace";
constexpr const char* kSectionSegments = "Segments";
constexpr const char* kSectionSurfaceTags = "Surface Tags";
constexpr const char* kSectionSegEditing = "Segmentation Editing";
constexpr const char* kSectionSegGrowth = "Segmentation Growth";
constexpr const char* kSectionPushPull = "Push/Pull";
constexpr const char* kSectionPointCollection = "Point Collection";
constexpr const char* kSectionMouseControls = "Mouse Controls";
constexpr const char* kSectionSliceStep = "Z-Scroll Sensitivity";
constexpr const char* kSectionInkLabels = "Ink Labels";
// The line annotation workspace owns its panes' keyboard handling, so these
// keys shadow the global bindings above while that workspace has focus. They
// are listed as literals because the dialog binds them directly rather than
// through the ShortcutDef/KeyPressDef registry.
constexpr const char* kSectionLineAnnotation = "Line Annotation Workspace (overrides global keys)";

enum class HelpKeyType {
    Shortcut,
    KeyPress,
    Literal
};

struct HelpEntry {
    const char* section;
    const char* description;
    HelpKeyType keyType;
    const ShortcutDef* shortcut;
    const KeyPressDef* keypress;
    const char* literal;
};

QString formatSequence(const QKeySequence& sequence)
{
    return sequence.toString(QKeySequence::NativeText);
}
} // namespace

namespace shortcuts {
// Add new keybind definitions here and list them in helpRows(); test_keybinds_sheet fails when a
// definition is missing from the help.
const ShortcutDef CommandPalette{
    "command_palette",
    kSectionHelpMenu,
    "Search and run commands (command palette)",
    ShortcutKind::Text,
    "Ctrl+K",
    QKeySequence::Open
};
const ShortcutDef OpenLasagnaWorkspace{
    "open_lasagna_workspace",
    kSectionLasagnaWorkspace,
    "Open the Lasagna workspace",
    ShortcutKind::Text,
    "Ctrl+L",
    QKeySequence::Open
};
const ShortcutDef RepeatLasagnaAction{
    "repeat_lasagna_action",
    kSectionLasagnaWorkspace,
    "Repeat the last Lasagna action",
    ShortcutKind::Text,
    "Ctrl+Shift+L",
    QKeySequence::Open
};
const ShortcutDef OpenVolpkg{
    "open_volpkg",
    kSectionFileMenu,
    "Open Volume Package",
    ShortcutKind::Standard,
    nullptr,
    QKeySequence::Open
};
const ShortcutDef AxisAlignedSlices{
    "axis_aligned_slices",
    kSectionViewMenu,
    "Toggle axis-aligned slice planes",
    ShortcutKind::Text,
    "Ctrl+J",
    QKeySequence::Open
};
const ShortcutDef SurfaceNormals{
    "surface_normals",
    kSectionViewMenu,
    "Toggle surface normals visualization",
    ShortcutKind::Text,
    "Ctrl+N",
    QKeySequence::Open
};
const ShortcutDef CompositeView{
    "composite_view",
    kSectionViewMenu,
    "Toggle composite view",
    ShortcutKind::Text,
    "C",
    QKeySequence::Open
};
const ShortcutDef RawPointsOverlay{
    "raw_points_overlay",
    kSectionViewMenu,
    "Toggle raw points overlay",
    ShortcutKind::Text,
    "P",
    QKeySequence::Open
};
const ShortcutDef ZoomIn{
    "zoom_in",
    kSectionViewerControls,
    "Zoom in (active viewer)",
    ShortcutKind::Text,
    "Shift+=",
    QKeySequence::Open
};
const ShortcutDef ZoomOut{
    "zoom_out",
    kSectionViewerControls,
    "Zoom out (active viewer)",
    ShortcutKind::Text,
    "Shift+-",
    QKeySequence::Open
};
const ShortcutDef ResetView{
    "reset_view",
    kSectionViewerControls,
    "Reset view (fit surface and reset Z offset)",
    ShortcutKind::Text,
    "m",
    QKeySequence::Open
};
const ShortcutDef ZoomToFit{
    "zoom_to_fit",
    kSectionViewerControls,
    "Zoom to fit segment (flattened segmentation viewer)",
    ShortcutKind::Text,
    "Ctrl+0",
    QKeySequence::Open
};
const ShortcutDef WorldOffsetZPos{
    "world_offset_z_pos",
    kSectionViewerControls,
    "Z offset deeper (surface normal direction)",
    ShortcutKind::Text,
    "Ctrl+.",
    QKeySequence::Open
};
const ShortcutDef WorldOffsetZNeg{
    "world_offset_z_neg",
    kSectionViewerControls,
    "Z offset closer (surface normal direction)",
    ShortcutKind::Text,
    "Ctrl+,",
    QKeySequence::Open
};
const ShortcutDef CycleNextSegment{
    "cycle_next_segment",
    kSectionSegments,
    "Cycle to next visible segment",
    ShortcutKind::Text,
    "]",
    QKeySequence::Open
};
const ShortcutDef CyclePrevSegment{
    "cycle_prev_segment",
    kSectionSegments,
    "Cycle to previous visible segment",
    ShortcutKind::Text,
    "[",
    QKeySequence::Open
};
const ShortcutDef ApplyApprovedTag{
    "apply_approved_tag",
    kSectionSurfaceTags,
    "Apply Approved tag to selected segment",
    ShortcutKind::Text,
    "Shift+C",
    QKeySequence::Open
};
const ShortcutDef ApplyDefectiveTag{
    "apply_defective_tag",
    kSectionSurfaceTags,
    "Apply Defective tag to selected segment",
    ShortcutKind::Text,
    "Shift+V",
    QKeySequence::Open
};
const ShortcutDef FocusedView{
    "focused_view",
    kSectionViewMenu,
    "Toggle focused view",
    ShortcutKind::Text,
    "Shift+Ctrl+F",
    QKeySequence::Open
};
const ShortcutDef CycleViewers{
    "cycle_viewers",
    kSectionViewerControls,
    "Cycle between viewers",
    ShortcutKind::Text,
    "Ctrl+Tab",
    QKeySequence::Open
};
// Ink label keys are QShortcuts scoped to the segment workspace. Every key
// but I and H is enabled only in ink label mode.
const ShortcutDef InkLabelMode{
    "ink_label_mode",
    kSectionInkLabels,
    "Toggle ink label mode (segment view)",
    ShortcutKind::Text,
    "I",
    QKeySequence::Open
};
const ShortcutDef InkLabelInk{
    "ink_label_ink",
    kSectionInkLabels,
    "Paint ink",
    ShortcutKind::Text,
    "W",
    QKeySequence::Open
};
const ShortcutDef InkLabelBackground{
    "ink_label_background",
    kSectionInkLabels,
    "Paint background (supervised, not ink)",
    ShortcutKind::Text,
    "F",
    QKeySequence::Open
};
const ShortcutDef InkLabelValidation{
    "ink_label_validation",
    kSectionInkLabels,
    "Paint validation area",
    ShortcutKind::Text,
    "V",
    QKeySequence::Open
};
const ShortcutDef InkLabelEraser{
    "ink_label_eraser",
    kSectionInkLabels,
    "Toggle eraser (back to unknown)",
    ShortcutKind::Text,
    "Z",
    QKeySequence::Open
};
const ShortcutDef InkLabelTool{
    "ink_label_tool",
    kSectionInkLabels,
    "Switch brush, polygon and fill",
    ShortcutKind::Text,
    "L",
    QKeySequence::Open
};
const ShortcutDef InkLabelSuggest{
    "ink_label_suggest",
    kSectionInkLabels,
    "Suggest ink from the prediction (click to pick, Enter to accept)",
    ShortcutKind::Text,
    "U",
    QKeySequence::Open
};
const ShortcutDef InkLabelPickAll{
    "ink_label_pick_all",
    kSectionInkLabels,
    "Pick every ink suggestion (while suggestions are shown)",
    ShortcutKind::Text,
    "Shift+U",
    QKeySequence::Open
};
const ShortcutDef InkLabelShow{
    "ink_label_show",
    kSectionInkLabels,
    "Show or hide ink labels",
    ShortcutKind::Text,
    "H",
    QKeySequence::Open
};
const ShortcutDef InkLabelUndo{
    "ink_label_undo",
    kSectionInkLabels,
    "Undo last ink label edit (in label mode)",
    ShortcutKind::Standard,
    nullptr,
    QKeySequence::Undo
};
const ShortcutDef InkLabelRedo{
    "ink_label_redo",
    kSectionInkLabels,
    "Redo ink label edit (in label mode)",
    ShortcutKind::Standard,
    nullptr,
    QKeySequence::Redo
};
const ShortcutDef InkLabelSave{
    "ink_label_save",
    kSectionInkLabels,
    "Save ink labels as training TIFFs (in label mode)",
    ShortcutKind::Standard,
    nullptr,
    QKeySequence::Save
};
} // namespace shortcuts

namespace keypress {
const KeyPressDef ToggleVolumeOverlay{
    "toggle_volume_overlay",
    kSectionViewMenu,
    "Toggle volume overlay visibility",
    Qt::Key_Space,
    Qt::NoModifier,
    false
};
const KeyPressDef CenterFocusOnCursor{
    "center_focus_on_cursor",
    kSectionNavigation,
    "Center focus on cursor",
    Qt::Key_R,
    Qt::NoModifier,
    false
};
const KeyPressDef RecenterFocus{
    "recenter_focus",
    kSectionNavigation,
    "Recenter on current focus point",
    Qt::Key_X,
    Qt::NoModifier,
    false
};
const KeyPressDef SliceStepDecrease{
    "slice_step_decrease",
    kSectionSliceStep,
    "Decrease Z-scroll sensitivity",
    Qt::Key_G,
    Qt::ShiftModifier,
    false
};
const KeyPressDef SliceStepIncrease{
    "slice_step_increase",
    kSectionSliceStep,
    "Increase Z-scroll sensitivity",
    Qt::Key_H,
    Qt::ShiftModifier,
    false
};

const KeyPressDef SegmentationUndo{
    "segmentation_undo",
    kSectionSegEditing,
    "Undo last segmentation change",
    Qt::Key_Z,
    Qt::ControlModifier,
    true
};
const KeyPressDef SegmentationRedo{
    "segmentation_redo",
    kSectionSegEditing,
    "Redo last undone segmentation change",
    Qt::Key_Z,
    Qt::ControlModifier | Qt::ShiftModifier,
    true
};
const KeyPressDef ManualAddToggle{
    "manual_add_toggle",
    kSectionSegEditing,
    "Toggle Manual Add mode",
    Qt::Key_E,
    Qt::ShiftModifier,
    true
};
const KeyPressDef GrowSegmentation{
    "grow_segmentation",
    kSectionSegGrowth,
    "Grow segmentation (all directions)",
    Qt::Key_G,
    Qt::ControlModifier,
    true
};
const KeyPressDef CancelOperation{
    "cancel_operation",
    kSectionSegEditing,
    "Cancel current drag/operation",
    Qt::Key_Escape,
    Qt::NoModifier,
    false
};
const KeyPressDef PushPullIn{
    "push_pull_in",
    kSectionPushPull,
    "Push (move inward) (hold)",
    Qt::Key_A,
    Qt::NoModifier,
    false
};
const KeyPressDef PushPullOut{
    "push_pull_out",
    kSectionPushPull,
    "Pull (move outward) (hold)",
    Qt::Key_D,
    Qt::NoModifier,
    false
};
const KeyPressDef PushPullInAlpha{
    "push_pull_in_alpha",
    kSectionPushPull,
    "Push with alpha override",
    Qt::Key_A,
    Qt::ControlModifier,
    false
};
const KeyPressDef PushPullOutAlpha{
    "push_pull_out_alpha",
    kSectionPushPull,
    "Pull with alpha override",
    Qt::Key_D,
    Qt::ControlModifier,
    false
};
const KeyPressDef PushPullRadiusDown{
    "push_pull_radius_down",
    kSectionPushPull,
    "Decrease push/pull radius",
    Qt::Key_Q,
    Qt::NoModifier,
    false
};
const KeyPressDef PushPullRadiusUp{
    "push_pull_radius_up",
    kSectionPushPull,
    "Increase push/pull radius",
    Qt::Key_E,
    Qt::NoModifier,
    false
};
const KeyPressDef EnableEditing{
    "enable_editing",
    kSectionSegEditing,
    "Enable editing",
    Qt::Key_T,
    Qt::ShiftModifier,
    false
};
const KeyPressDef ToggleAnnotation{
    "toggle_annotation",
    kSectionSegEditing,
    "Toggle correction annotation mode",
    Qt::Key_T,
    Qt::NoModifier,
    false
};
const KeyPressDef GrowthLeft{
    "growth_left",
    kSectionSegGrowth,
    "Grow left",
    Qt::Key_1,
    Qt::NoModifier,
    true
};
const KeyPressDef GrowthUp{
    "growth_up",
    kSectionSegGrowth,
    "Grow up",
    Qt::Key_2,
    Qt::NoModifier,
    true
};
const KeyPressDef GrowthDown{
    "growth_down",
    kSectionSegGrowth,
    "Grow down",
    Qt::Key_3,
    Qt::NoModifier,
    true
};
const KeyPressDef GrowthRight{
    "growth_right",
    kSectionSegGrowth,
    "Grow right",
    Qt::Key_4,
    Qt::NoModifier,
    true
};
const KeyPressDef GrowthAll{
    "growth_all",
    kSectionSegGrowth,
    "Grow all directions",
    Qt::Key_5,
    Qt::NoModifier,
    true
};
const KeyPressDef GrowthStepAll{
    "growth_step_all",
    kSectionSegGrowth,
    "Grow one step (all directions)",
    Qt::Key_6,
    Qt::NoModifier,
    true
};
const KeyPressDef GrowthFill{
    "growth_fill",
    kSectionSegGrowth,
    "Fill growth without expanding the grid",
    Qt::Key_5,
    Qt::ShiftModifier,
    true
};

const KeyPressDef DeletePoint{
    "delete_point",
    kSectionPointCollection,
    "Remove selected point",
    Qt::Key_Delete,
    Qt::NoModifier,
    false
};
} // namespace keypress

namespace range_slider {
const KeyPressDef StepDownLeft{
    "range_slider_left",
    kSectionRangeSlider,
    "Step range down",
    Qt::Key_Left,
    Qt::NoModifier,
    false
};
const KeyPressDef StepDownDown{
    "range_slider_down",
    kSectionRangeSlider,
    "Step range down",
    Qt::Key_Down,
    Qt::NoModifier,
    false
};
const KeyPressDef StepUpRight{
    "range_slider_right",
    kSectionRangeSlider,
    "Step range up",
    Qt::Key_Right,
    Qt::NoModifier,
    false
};
const KeyPressDef StepUpUp{
    "range_slider_up",
    kSectionRangeSlider,
    "Step range up",
    Qt::Key_Up,
    Qt::NoModifier,
    false
};
const KeyPressDef PageDown{
    "range_slider_page_down",
    kSectionRangeSlider,
    "Step range down (page)",
    Qt::Key_PageDown,
    Qt::NoModifier,
    false
};
const KeyPressDef PageUp{
    "range_slider_page_up",
    kSectionRangeSlider,
    "Step range up (page)",
    Qt::Key_PageUp,
    Qt::NoModifier,
    false
};
} // namespace range_slider

QKeySequence sequenceFor(const ShortcutDef& def)
{
    if (def.kind == ShortcutKind::Standard) {
        return QKeySequence(def.standardKey);
    }
    return QKeySequence(QString::fromUtf8(def.sequenceText));
}

QList<QKeySequence> sequencesFor(const ShortcutDef& def)
{
    if (def.kind == ShortcutKind::Standard) {
        return QKeySequence::keyBindings(def.standardKey);
    }
    return {sequenceFor(def)};
}

QKeySequence sequenceFor(const KeyPressDef& def)
{
    return QKeySequence(def.key | def.modifiers);
}

HistoryRequest historyRequestFor(const QKeyEvent& event)
{
    const Qt::KeyboardModifiers modifiers = event.modifiers() & ~Qt::KeypadModifier;
    if (event.matches(standard::Redo) ||
        (event.key() == keypress::SegmentationRedo.key &&
         modifiers == keypress::SegmentationRedo.modifiers)) {
        return HistoryRequest::Redo;
    }
    if (event.matches(standard::Undo) ||
        (event.key() == keypress::SegmentationUndo.key &&
         (modifiers & keypress::SegmentationUndo.modifiers) == keypress::SegmentationUndo.modifiers)) {
        return HistoryRequest::Undo;
    }
    return HistoryRequest::None;
}

std::vector<HelpRow> helpRows()
{
    const HelpEntry kHelpEntries[] = {
        { kSectionHelpMenu, shortcuts::CommandPalette.description, HelpKeyType::Shortcut, &shortcuts::CommandPalette, nullptr, nullptr },

        { kSectionFileMenu, shortcuts::OpenVolpkg.description, HelpKeyType::Shortcut, &shortcuts::OpenVolpkg, nullptr, nullptr },
        { kSectionViewMenu, shortcuts::AxisAlignedSlices.description, HelpKeyType::Shortcut, &shortcuts::AxisAlignedSlices, nullptr, nullptr },
        { kSectionViewMenu, shortcuts::SurfaceNormals.description, HelpKeyType::Shortcut, &shortcuts::SurfaceNormals, nullptr, nullptr },
        { kSectionViewMenu, shortcuts::CompositeView.description, HelpKeyType::Shortcut, &shortcuts::CompositeView, nullptr, nullptr },
        { kSectionViewMenu, shortcuts::RawPointsOverlay.description, HelpKeyType::Shortcut, &shortcuts::RawPointsOverlay, nullptr, nullptr },
        { kSectionViewMenu, keypress::ToggleVolumeOverlay.description, HelpKeyType::KeyPress, nullptr, &keypress::ToggleVolumeOverlay, nullptr },
        { kSectionViewMenu, shortcuts::FocusedView.description, HelpKeyType::Shortcut, &shortcuts::FocusedView, nullptr, nullptr },

        { kSectionViewerControls, shortcuts::CycleViewers.description, HelpKeyType::Shortcut, &shortcuts::CycleViewers, nullptr, nullptr },
        { kSectionViewerControls, shortcuts::ZoomIn.description, HelpKeyType::Shortcut, &shortcuts::ZoomIn, nullptr, nullptr },
        { kSectionViewerControls, shortcuts::ZoomOut.description, HelpKeyType::Shortcut, &shortcuts::ZoomOut, nullptr, nullptr },
        { kSectionViewerControls, shortcuts::ResetView.description, HelpKeyType::Shortcut, &shortcuts::ResetView, nullptr, nullptr },
        { kSectionViewerControls, shortcuts::ZoomToFit.description, HelpKeyType::Shortcut, &shortcuts::ZoomToFit, nullptr, nullptr },
        { kSectionViewerControls, shortcuts::WorldOffsetZPos.description, HelpKeyType::Shortcut, &shortcuts::WorldOffsetZPos, nullptr, nullptr },
        { kSectionViewerControls, shortcuts::WorldOffsetZNeg.description, HelpKeyType::Shortcut, &shortcuts::WorldOffsetZNeg, nullptr, nullptr },
        { kSectionViewerControls, "Pan view", HelpKeyType::Literal, nullptr, nullptr, "Arrow Keys" },

        { kSectionNavigation, keypress::CenterFocusOnCursor.description, HelpKeyType::KeyPress, nullptr, &keypress::CenterFocusOnCursor, nullptr },
        { kSectionNavigation, keypress::RecenterFocus.description, HelpKeyType::KeyPress, nullptr, &keypress::RecenterFocus, nullptr },

        { kSectionLasagnaWorkspace, shortcuts::OpenLasagnaWorkspace.description, HelpKeyType::Shortcut, &shortcuts::OpenLasagnaWorkspace, nullptr, nullptr },
        { kSectionLasagnaWorkspace, shortcuts::RepeatLasagnaAction.description, HelpKeyType::Shortcut, &shortcuts::RepeatLasagnaAction, nullptr, nullptr },
        { kSectionLasagnaWorkspace, "Return to the main workspace", HelpKeyType::Literal, nullptr, nullptr, "Esc" },

        { kSectionRangeSlider, range_slider::StepDownLeft.description, HelpKeyType::KeyPress, nullptr, &range_slider::StepDownLeft, nullptr },
        { kSectionRangeSlider, range_slider::StepDownDown.description, HelpKeyType::KeyPress, nullptr, &range_slider::StepDownDown, nullptr },
        { kSectionRangeSlider, range_slider::StepUpRight.description, HelpKeyType::KeyPress, nullptr, &range_slider::StepUpRight, nullptr },
        { kSectionRangeSlider, range_slider::StepUpUp.description, HelpKeyType::KeyPress, nullptr, &range_slider::StepUpUp, nullptr },
        { kSectionRangeSlider, range_slider::PageDown.description, HelpKeyType::KeyPress, nullptr, &range_slider::PageDown, nullptr },
        { kSectionRangeSlider, range_slider::PageUp.description, HelpKeyType::KeyPress, nullptr, &range_slider::PageUp, nullptr },

        { kSectionWrapAnnotation, "Commit the same-wrap preview to the point collection", HelpKeyType::Literal, nullptr, nullptr, "Shift+E" },
        { kSectionWrapAnnotation, "Clear the preview, or undo the last same-wrap commit", HelpKeyType::Literal, nullptr, nullptr, "Ctrl+Z" },

        { kSectionSpiralWorkspace, "Finish the line draft, or mark drawn inputs ready to add to the fit", HelpKeyType::Literal, nullptr, nullptr, "Shift+E" },

        { kSectionSegments, shortcuts::CycleNextSegment.description, HelpKeyType::Shortcut, &shortcuts::CycleNextSegment, nullptr, nullptr },
        { kSectionSegments, shortcuts::CyclePrevSegment.description, HelpKeyType::Shortcut, &shortcuts::CyclePrevSegment, nullptr, nullptr },

        { kSectionSurfaceTags, shortcuts::ApplyApprovedTag.description, HelpKeyType::Shortcut, &shortcuts::ApplyApprovedTag, nullptr, nullptr },
        { kSectionSurfaceTags, shortcuts::ApplyDefectiveTag.description, HelpKeyType::Shortcut, &shortcuts::ApplyDefectiveTag, nullptr, nullptr },

        { kSectionSegEditing, keypress::SegmentationUndo.description, HelpKeyType::KeyPress, nullptr, &keypress::SegmentationUndo, nullptr },
        { kSectionSegEditing, keypress::SegmentationRedo.description, HelpKeyType::KeyPress, nullptr, &keypress::SegmentationRedo, nullptr },
        { kSectionSegEditing, keypress::ManualAddToggle.description, HelpKeyType::KeyPress, nullptr, &keypress::ManualAddToggle, nullptr },
        { kSectionSegEditing, "Manual Add: extend left / up / down / right (again: apply and continue)", HelpKeyType::Literal, nullptr, nullptr, "  1 / 2 / 3 / 4" },
        { kSectionSegEditing, "Manual Add: extend only part of an edge", HelpKeyType::Literal, nullptr, nullptr, "  Shift+Drag along it" },
        { kSectionSegEditing, keypress::ToggleAnnotation.description, HelpKeyType::KeyPress, nullptr, &keypress::ToggleAnnotation, nullptr },
        { kSectionSegEditing, "Anchor correction drag", HelpKeyType::Literal, nullptr, nullptr, "Hold G + Drag" },
        { kSectionSegEditing, "Add correction point", HelpKeyType::Literal, nullptr, nullptr, "  Click" },
        { kSectionSegEditing, "Move existing correction point", HelpKeyType::Literal, nullptr, nullptr, "  Shift+Drag" },
        { kSectionSegEditing, "Remove correction point", HelpKeyType::Literal, nullptr, nullptr, "  Right-click" },
        { kSectionSegEditing, keypress::EnableEditing.description, HelpKeyType::KeyPress, nullptr, &keypress::EnableEditing, nullptr },
        { kSectionSegEditing, keypress::CancelOperation.description, HelpKeyType::KeyPress, nullptr, &keypress::CancelOperation, nullptr },


        { kSectionSegGrowth, keypress::GrowSegmentation.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowSegmentation, nullptr },
        { kSectionSegGrowth, keypress::GrowthLeft.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthLeft, nullptr },
        { kSectionSegGrowth, keypress::GrowthUp.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthUp, nullptr },
        { kSectionSegGrowth, keypress::GrowthDown.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthDown, nullptr },
        { kSectionSegGrowth, keypress::GrowthRight.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthRight, nullptr },
        { kSectionSegGrowth, keypress::GrowthAll.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthAll, nullptr },
        { kSectionSegGrowth, keypress::GrowthStepAll.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthStepAll, nullptr },
        { kSectionSegGrowth, keypress::GrowthFill.description, HelpKeyType::KeyPress, nullptr, &keypress::GrowthFill, nullptr },

        { kSectionPushPull, keypress::PushPullIn.description, HelpKeyType::KeyPress, nullptr, &keypress::PushPullIn, nullptr },
        { kSectionPushPull, keypress::PushPullOut.description, HelpKeyType::KeyPress, nullptr, &keypress::PushPullOut, nullptr },
        { kSectionPushPull, keypress::PushPullInAlpha.description, HelpKeyType::KeyPress, nullptr, &keypress::PushPullInAlpha, nullptr },
        { kSectionPushPull, keypress::PushPullOutAlpha.description, HelpKeyType::KeyPress, nullptr, &keypress::PushPullOutAlpha, nullptr },
        { kSectionPushPull, keypress::PushPullRadiusDown.description, HelpKeyType::KeyPress, nullptr, &keypress::PushPullRadiusDown, nullptr },
        { kSectionPushPull, keypress::PushPullRadiusUp.description, HelpKeyType::KeyPress, nullptr, &keypress::PushPullRadiusUp, nullptr },

        { kSectionPointCollection, keypress::DeletePoint.description, HelpKeyType::KeyPress, nullptr, &keypress::DeletePoint, nullptr },

        { kSectionMouseControls, "Select/Add point or drag surface", HelpKeyType::Literal, nullptr, nullptr, "Left Click" },
        { kSectionMouseControls, "Drag surface point or draw with active tool", HelpKeyType::Literal, nullptr, nullptr, "Left Drag" },
        { kSectionMouseControls, "Pan slice image", HelpKeyType::Literal, nullptr, nullptr, "Right Drag" },
        { kSectionMouseControls, "Pan (if enabled)", HelpKeyType::Literal, nullptr, nullptr, "Middle Drag" },
        { kSectionMouseControls, "Zoom in/out (when editing: adjust tool radius)", HelpKeyType::Literal, nullptr, nullptr, "Mouse Wheel" },
        { kSectionMouseControls, "Pan through slices", HelpKeyType::Literal, nullptr, nullptr, "Shift+Scroll Wheel" },

        { kSectionSliceStep, keypress::SliceStepDecrease.description, HelpKeyType::KeyPress, nullptr, &keypress::SliceStepDecrease, nullptr },
        { kSectionSliceStep, keypress::SliceStepIncrease.description, HelpKeyType::KeyPress, nullptr, &keypress::SliceStepIncrease, nullptr },

        { kSectionInkLabels, shortcuts::InkLabelMode.description, HelpKeyType::Shortcut, &shortcuts::InkLabelMode, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelInk.description, HelpKeyType::Shortcut, &shortcuts::InkLabelInk, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelBackground.description, HelpKeyType::Shortcut, &shortcuts::InkLabelBackground, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelValidation.description, HelpKeyType::Shortcut, &shortcuts::InkLabelValidation, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelEraser.description, HelpKeyType::Shortcut, &shortcuts::InkLabelEraser, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelTool.description, HelpKeyType::Shortcut, &shortcuts::InkLabelTool, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelSuggest.description, HelpKeyType::Shortcut, &shortcuts::InkLabelSuggest, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelPickAll.description, HelpKeyType::Shortcut, &shortcuts::InkLabelPickAll, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelShow.description, HelpKeyType::Shortcut, &shortcuts::InkLabelShow, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelUndo.description, HelpKeyType::Shortcut, &shortcuts::InkLabelUndo, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelRedo.description, HelpKeyType::Shortcut, &shortcuts::InkLabelRedo, nullptr, nullptr },
        { kSectionInkLabels, shortcuts::InkLabelSave.description, HelpKeyType::Shortcut, &shortcuts::InkLabelSave, nullptr, nullptr },
        { kSectionInkLabels, "Paint, or add a polygon point", HelpKeyType::Literal, nullptr, nullptr, "Left Click / Left Drag" },
        { kSectionInkLabels, "Straight stroke from the last point", HelpKeyType::Literal, nullptr, nullptr, "Shift+Click" },
        { kSectionInkLabels, "Brush radius", HelpKeyType::Literal, nullptr, nullptr, "Ctrl+Mouse Wheel" },
        { kSectionInkLabels, "Close polygon", HelpKeyType::Literal, nullptr, nullptr, "Enter or Double-click" },
        { kSectionInkLabels, "Remove last polygon point", HelpKeyType::Literal, nullptr, nullptr, "Backspace" },
        { kSectionInkLabels, "Cancel polygon, fill or suggestions", HelpKeyType::Literal, nullptr, nullptr, "Esc" },
        { kSectionInkLabels, "Accept the picked suggestions", HelpKeyType::Literal, nullptr, nullptr, "Enter" },

        { kSectionLineAnnotation, "Rotate the current cut about the horizontal axis", HelpKeyType::Literal, nullptr, nullptr, "W / S" },
        { kSectionLineAnnotation, "Rotate the current cut about the vertical axis", HelpKeyType::Literal, nullptr, nullptr, "A / D" },
        { kSectionLineAnnotation, "Jump to the previous control point", HelpKeyType::Literal, nullptr, nullptr, "E" },
        { kSectionLineAnnotation, "Jump to the next control point", HelpKeyType::Literal, nullptr, nullptr, "T" },
        { kSectionLineAnnotation, "Pan to the previous/next control point (hold to cruise through)", HelpKeyType::Literal, nullptr, nullptr, "Left / Right" },
        { kSectionLineAnnotation, "Adjust the arrow-pan cruise speed", HelpKeyType::Literal, nullptr, nullptr, "Up / Down" },
        { kSectionLineAnnotation, "Place a control point at the current-position dot", HelpKeyType::Literal, nullptr, nullptr, "/ or 0" },
        { kSectionLineAnnotation, "Snap the panes to the overview-bar cursor", HelpKeyType::Literal, nullptr, nullptr, "R" },
        { kSectionLineAnnotation, "Reset the side cut and strip normal offsets", HelpKeyType::Literal, nullptr, nullptr, "B" },
        { kSectionLineAnnotation, "Toggle the current cut following the strip mouse", HelpKeyType::Literal, nullptr, nullptr, "Space" },
        { kSectionLineAnnotation, "Toggle the volume overlay", HelpKeyType::Literal, nullptr, nullptr, "Ctrl+Space" },
        { kSectionLineAnnotation, "Close the workspace", HelpKeyType::Literal, nullptr, nullptr, "Esc" },
        { kSectionLineAnnotation, "Step along the line (current cut) or the normal offset (side cut, strips)", HelpKeyType::Literal, nullptr, nullptr, "Shift+Scroll Wheel" },
    };

    std::vector<HelpRow> rows;
    rows.reserve(std::size(kHelpEntries));
    for (const auto& entry : kHelpEntries) {
        HelpRow row;
        row.section = QString::fromUtf8(entry.section);
        row.description = QString::fromUtf8(entry.description);
        if (entry.keyType == HelpKeyType::Shortcut && entry.shortcut) {
            row.id = QString::fromUtf8(entry.shortcut->id);
            row.sequence = sequenceFor(*entry.shortcut);
            row.keys = formatSequence(row.sequence);
        } else if (entry.keyType == HelpKeyType::KeyPress && entry.keypress) {
            row.id = QString::fromUtf8(entry.keypress->id);
            row.sequence = sequenceFor(*entry.keypress);
            row.keys = formatSequence(row.sequence);
        } else if (entry.keyType == HelpKeyType::Literal && entry.literal) {
            row.keys = QString::fromUtf8(entry.literal);
        }
        if (row.keys.isEmpty()) {
            continue;
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

} // namespace vc3d::keybinds
