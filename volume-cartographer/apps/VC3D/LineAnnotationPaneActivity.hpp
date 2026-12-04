#pragma once

// Whether a Line Annotation tab's pane frames show "optimizing". Three
// independent sources, each balanced by its owner:
//   - the line solve, as the controller reports it (setSolveRunning). A solve
//     that just ended may be noted early (noteSolveStopped) when a dialog or
//     other event processing precedes the controller's report; the report
//     then confirms it.
//   - Fiber-follow model preparation for a requested solve (not a warm-up).
//   - synchronous solves on the GUI thread, which never pass through the
//     controller's running state (enter/leave, nestable).
namespace vc3d::line_annotation
{

class PaneActivity
{
public:
    void setSolveRunning(bool running) { _solveRunning = running; }
    void noteSolveStopped() { _solveRunning = false; }
    void setModelPreparing(bool preparing) { _modelPreparing = preparing; }
    void enterSynchronousSolve() { ++_synchronousSolves; }
    void leaveSynchronousSolve()
    {
        if (_synchronousSolves > 0) {
            --_synchronousSolves;
        }
    }

    bool active() const { return _solveRunning || _modelPreparing || _synchronousSolves > 0; }

private:
    bool _solveRunning = false;
    bool _modelPreparing = false;
    int _synchronousSolves = 0;
};

}  // namespace vc3d::line_annotation
