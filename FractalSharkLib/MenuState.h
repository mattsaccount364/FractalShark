#pragma once

#include "MenuTree.h"

namespace FractalShark {

class Fractal;

} // namespace FractalShark

namespace FractalShark {

class MenuState final : public IMenuState {
public:
    explicit MenuState(const Fractal &fractal) noexcept;

    bool IsEnabled(Rule rule) const noexcept override;
    bool CommandEnabled(uint32_t command) const noexcept override;
    CommandEffect GetCommandEffect(FractalCommand command) const noexcept override;
    bool IsChecked(uint32_t commandId) const noexcept override;
    uint32_t GetRadioSelection(RadioGroup group) const override;
    std::wstring GetCommandLabel(uint32_t commandId) const override;

private:
    const Fractal &m_Fractal;
};

} // namespace FractalShark
