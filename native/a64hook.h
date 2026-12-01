#pragma once
#include <stdint.h>

// Inline-hooks an arm64 function. On success *orig receives a callable trampoline
// that behaves like the original function. Safe against concurrent callers: only
// one aligned 32-bit word of the target is rewritten (a B to a nearby island);
// when no island can be placed within +-128MB a 16-byte absolute patch is used
// if the first four instructions are straight-line code.
bool a64_hook(void *target, void *replacement, void **orig);

// Resolves leading tail-call stubs ("b func", "bti c; b func") so that very short
// exported wrappers are hooked at their real body instead of being overwritten.
void *a64_resolve_tailcalls(void *fn);
