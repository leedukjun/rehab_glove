#include "command.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace rehab_glove {

Command parseCommand(const char* text) {
    struct Entry { const char* name; CommandType type; bool has_value; };
    static constexpr Entry kCommands[] = {
        {"FMAX", CommandType::FMAX, true}, {"ANGLE", CommandType::ANGLE, true}, {"REP", CommandType::REP, true},
        {"CAL", CommandType::CAL, false},  {"RUN", CommandType::RUN, false},    {"STOP", CommandType::STOP, false},
    };
    char name[8] = "";
    char extra = 0;
    float value = 0.0f;
    const int n = std::sscanf(text, "%7s %f %c", name, &value, &extra);
    for (const Entry& e : kCommands) {
        if (std::strcmp(name, e.name) == 0 && n == (e.has_value ? 2 : 1) && std::isfinite(value)) {
            return {e.type, value};
        }
    }
    return {};
}

void applyCommand(const Command& cmd, BoundedSharedController& ctrl, bool calibrated, bool kill_switch_triggered) {
    switch (cmd.type) {
        case CommandType::FMAX: ctrl.setUserForceCeiling(cmd.value); break;
        case CommandType::ANGLE: ctrl.setUserAngleCeiling(cmd.value); break;
        case CommandType::REP: ctrl.recordRepetitionOutcome(cmd.value > 0.5f); break;
        case CommandType::RUN:
            if (calibrated) {
                ctrl.resetEstop(kill_switch_triggered);
            }
            break;
        case CommandType::CAL:  // the patient contracts on cue: the servo must stay slack
        case CommandType::STOP: ctrl.stop(); break;
        case CommandType::NONE: break;
    }
}

}  // namespace rehab_glove
