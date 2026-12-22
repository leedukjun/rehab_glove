#pragma once
// Selects the exported LDA that matches the number of EMG channels.
#include "config.h"

#if GLOVE_EMG_CHANNELS == 2
#include "lda_weights_2ch.h"
#elif GLOVE_EMG_CHANNELS == 4
#include "lda_weights_4ch.h"
#else
#error "No trained LDA for this GLOVE_EMG_CHANNELS (use 2 or 4)"
#endif

static_assert(rehab_glove::kLdaNumFeatures == rehab_glove::kNumFeatures, "LDA does not match EMG channels");
static_assert(rehab_glove::kLdaNumClasses == rehab_glove::kNumClasses, "LDA does not match classes");
