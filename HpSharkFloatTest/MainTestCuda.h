#pragma once

#include "TestParams.h"

namespace HpShark::Tests {

enum class BasicCorrectnessMode : int;

bool RunCorrectnessTest(BasicCorrectnessMode mode, const HpShark::TestParams &testParams);

} // namespace HpShark::Tests
