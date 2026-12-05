#pragma once

#include <QDoubleSpinBox>
#include <QSpinBox>

// Fix a spin box's width to what Qt itself would give it for the range
// [realisticMinimum, realisticMaximum]. Qt sizes a spin box for the extremes
// of its range, so one whose range is far wider than the values it holds in
// practice wastes that width. The range, value and signals are untouched; a
// value beyond the realistic range still works (its text scrolls).
// The measurement comes from a throwaway spin box of the same class, parent,
// font and locale carrying the same texts, so prefix, suffix, special value
// text, frame and buttons are all accounted for by Qt's own sizeHint.
namespace vc3d::spin_box_fit
{

template <typename Spin, typename Value>
int widthForRange(const Spin& spin, Value realisticMinimum, Value realisticMaximum)
{
    Spin probe(spin.parentWidget());
    probe.setFont(spin.font());
    probe.setLocale(spin.locale());
    probe.setButtonSymbols(spin.buttonSymbols());
    probe.setFrame(spin.hasFrame());
    probe.setPrefix(spin.prefix());
    probe.setSuffix(spin.suffix());
    probe.setSpecialValueText(spin.specialValueText());
    if constexpr (requires { probe.setDecimals(spin.decimals()); }) {
        probe.setDecimals(spin.decimals());
    }
    probe.setRange(realisticMinimum, realisticMaximum);
    return probe.sizeHint().width();
}

template <typename Spin, typename Value>
void fitWidth(Spin* spin, Value realisticMinimum, Value realisticMaximum)
{
    if (spin) {
        spin->setFixedWidth(widthForRange(*spin, realisticMinimum, realisticMaximum));
    }
}

}  // namespace vc3d::spin_box_fit
