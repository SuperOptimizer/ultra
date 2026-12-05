#pragma once
#include <stdint.h>

/* Whole object of an https:// / http:// URL or a local path into *out (malloc'd, caller frees).
   Returns its length; -2 absent (HTTP 404, or no such local file: ENOENT / ENOTDIR, which a caller reading under a root it opened
   must tell apart from that root having gone); -1 error (403 after two retries, an empty or HTML body, 5xx / 408 / 429 / transport errors after six; a malformed URL, refused login or certificate at once). */
int64_t http_get(const char *url_or_path, uint8_t **out);
extern _Thread_local int http_attempts;   /* tests: the requests the calling thread's last http_get (of a URL) made */
