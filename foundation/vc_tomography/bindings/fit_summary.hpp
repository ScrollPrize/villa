#pragma once
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include "vc_tomography/calibration/refill.hpp"
inline nanobind::dict fit_summary_dict(const vc_tomography::calibration::FitSummary& s) {
    nanobind::dict d;
    d["cost"] = s.cost;
    d["iterations"] = s.iterations;
    d["evaluations"] = s.evaluations;
    d["usable"] = s.usable;
    d["termination"] = s.termination;
    d["message"] = s.message;
    d["solver_version"] = s.solver_version;
    return d;
}
inline nanobind::dict beam_phase_dict(const vc_tomography::calibration::BeamPhase& fit) {
    nanobind::dict d;
    d["delay_s"] = fit.delay_s;
    d["early_s"] = fit.early_s;
    d["late_s"] = fit.late_s;
    d["disagreement_frames"] = fit.disagreement_frames;
    d["usable"] = fit.usable;
    d["coherence"] = fit.coherence;
    d["power_ratio"] = fit.power_ratio;
    d["frequency_hz"] = nanobind::cast(fit.frequency_hz);
    d["harmonic_delay_s"] = nanobind::cast(fit.harmonic_delay_s);
    return d;
}
