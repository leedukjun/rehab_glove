#pragma once
// Therapist commands received over Wi-Fi, one text command per UDP packet:
//   FMAX <N> | ANGLE <deg> | CAL | RUN | STOP | REP <1 success, 0 fail>
// The glove boots stopped. RUN needs a finished calibration and a released E-STOP button.

#include <cstdint>
#include "shared_control.h"

namespace rehab_glove {

enum class CommandType : uint8_t { NONE, FMAX, ANGLE, CAL, RUN, STOP, REP };

struct Command {
    CommandType type = CommandType::NONE;
    float value = 0.0f;
};

Command parseCommand(const char* text);  // type == NONE when the text is not a valid command

void applyCommand(const Command& cmd, BoundedSharedController& ctrl, bool calibrated, bool kill_switch_triggered);

}  // namespace rehab_glove
