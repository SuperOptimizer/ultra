#pragma once
#include <stdint.h>

/* Whole object of an https:// / http:// URL or a local path into *out (malloc'd, caller frees).
   Returns its length; -2 absent (404/403, no such file); -1 error (an HTML body counts as an error). */
int64_t http_get(const char *url_or_path, uint8_t **out);
