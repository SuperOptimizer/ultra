#include "http.h"
#include <curl/curl.h>
#include <ctype.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

static int64_t read_file(const char *path, uint8_t **out)
{
    FILE *f = fopen(path, "rb");
    if (!f) return errno == ENOENT || errno == ENOTDIR ? -2 : -1;
    int64_t n = fseek(f, 0, SEEK_END) ? -1 : ftell(f);
    uint8_t *b = n >= 0 ? malloc((size_t)n + 1) : nullptr;
    if (b && (fseek(f, 0, SEEK_SET) || fread(b, 1, (size_t)n, f) != (size_t)n)) { free(b); b = nullptr; }
    fclose(f);
    if (!b) return -1;
    *out = b;
    return n;
}

typedef struct { uint8_t *b; size_t n, cap; } buf;

static size_t sink(char *p, size_t sz, size_t nm, void *u)
{
    buf *o = u;
    size_t k = sz * nm;
    if (o->n + k + 1 > o->cap) {
        size_t c = (o->n + k + 1) * 2;
        uint8_t *nb = realloc(o->b, c);
        if (!nb) return 0;
        o->b = nb;
        o->cap = c;
    }
    memcpy(o->b + o->n, p, k);
    o->n += k;
    return k;
}

static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_key_t key;
static void drop(void *c) { curl_easy_cleanup(c); }
static void init(void) { curl_global_init(CURL_GLOBAL_DEFAULT); pthread_key_create(&key, drop); }

int64_t http_get(const char *url, uint8_t **out)
{
    *out = nullptr;
    if (strncmp(url, "https://", 8) && strncmp(url, "http://", 7)) return read_file(url, out);
    pthread_once(&once, init);
    CURL *c = pthread_getspecific(key);
    if (!c) {
        if (!(c = curl_easy_init())) return -1;
        pthread_setspecific(key, c);
    }
    for (int attempt = 0;; attempt++) {
        buf o = {};
        curl_easy_reset(c);
        curl_easy_setopt(c, CURLOPT_URL, url);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, sink);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &o);
        curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "curl");
        curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 30L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 60L);
        curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 16384L);
        curl_easy_setopt(c, CURLOPT_TCP_KEEPALIVE, 1L);
        curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
        CURLcode r = curl_easy_perform(c);
        long st = 0;
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &st);
        if (r == CURLE_OK && st == 200 && o.n) {
            size_t i = 0;
            while (i < o.n && isspace(o.b[i])) i++;
            /* an error page, not data: a raw u8 chunk may well begin with grey value 60 ('<'), so the tag itself is required */
            if (i + 5 < o.n && o.b[i] == '<' && (!strncasecmp(o.b + i, "<!doct", 6) || !strncasecmp(o.b + i, "<html", 5) || !strncasecmp(o.b + i, "<?xml", 5))) {
                fprintf(stderr, "http: %s: HTML body\n", url);
                free(o.b);
                return -1;
            }
            *out = o.b;
            return (int64_t)o.n;
        }
        free(o.b);
        /* Absent only on 404: every store read (the open-data S3 bucket, which grants listing, and dl.ash2txt.org) answers 404 for a key
           it lacks (checked 2026-12-04). A 403 is a refusal, not absence (S3 answers 403 for a missing key only to a client that may not
           list, and a CDN or rate limit can refuse for a while): retried like a 5xx, then an error. So is an empty 200 body (no zarr
           object is empty). Absence that was a refusal would read as zeros and be cached as absent. */
        if (r == CURLE_OK && st == 404) return -2;
        const int retry = r != CURLE_OK || st >= 500 || st == 429 || st == 403 || st == 200;
        if (attempt == 6 || !retry) {
            fprintf(stderr, "http: %s: %s (HTTP %ld%s)\n", url, curl_easy_strerror(r), st, r == CURLE_OK && st == 200 ? ", empty body" : "");
            return -1;
        }
        nanosleep(&(struct timespec){.tv_sec = 1 << attempt >> 1, .tv_nsec = 500000000L * (attempt == 0)}, nullptr);
    }
}
