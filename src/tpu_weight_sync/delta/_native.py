# SPDX-License-Identifier: Apache-2.0
"""Optional CPU kernels shared by the sender and receiver. Compile on first use."""

import ctypes
import hashlib
import logging
import os
import stat
import subprocess
import tempfile
import threading
from typing import Any

logger = logging.getLogger(__name__)

_C_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || defined(__AVX2__)
#include <immintrin.h>
#endif

typedef struct {
    uint32_t *gaps;
    uint16_t *vals;
    size_t elem_cap;
    uint8_t *raw;
    size_t raw_cap;
} FusedScratch;

FusedScratch *fused_scratch_new(void) {
    return (FusedScratch *)calloc(1, sizeof(FusedScratch));
}

void fused_scratch_free(FusedScratch *s) {
    if (!s) return;
    free(s->gaps);
    free(s->vals);
    free(s->raw);
    free(s);
}

static int scratch_grow_elems(FusedScratch *s, size_t need, size_t total_elems) {
    if (need <= s->elem_cap) return 0;
    size_t new_cap = s->elem_cap;
    if (new_cap == 0) {
        /* Start compact (<= 2M elems = 12 MiB/thread) and double only for dense tensors. */
        size_t init = total_elems < 2097152u ? total_elems : 2097152u;
        new_cap = init < 4096u ? 4096u : init;
    }
    while (new_cap < need) {
        if (new_cap > ((size_t)-1) / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap > ((size_t)-1) / sizeof(uint32_t)) return -1;
    uint32_t *ng = (uint32_t *)realloc(s->gaps, new_cap * sizeof(uint32_t));
    if (!ng) return -1;
    s->gaps = ng;
    uint16_t *nv = (uint16_t *)realloc(s->vals, new_cap * sizeof(uint16_t));
    if (!nv) return -1;
    s->vals = nv;
    s->elem_cap = new_cap;
    return 0;
}

static int scratch_grow_raw(FusedScratch *s, size_t need) {
    if (need <= s->raw_cap) return 0;
    size_t new_cap = s->raw_cap ? s->raw_cap : (need < 8388608u ? 8388608u : need);
    while (new_cap < need) {
        if (new_cap > ((size_t)-1) / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    uint8_t *nr = (uint8_t *)realloc(s->raw, new_cap);
    if (!nr) return -1;
    s->raw = nr;
    s->raw_cap = new_cap;
    return 0;
}

static inline size_t write_gap_bytes(
    uint8_t *out_bytes,
    uint32_t count,
    uint8_t gb,
    const uint32_t *out_gaps,
    const uint16_t *out_vals
) {
    out_bytes[0] = (uint8_t)(count & 0xffu);
    out_bytes[1] = (uint8_t)((count >> 8) & 0xffu);
    out_bytes[2] = (uint8_t)((count >> 16) & 0xffu);
    out_bytes[3] = (uint8_t)((count >> 24) & 0xffu);
    out_bytes[4] = gb;
    uint8_t *p0 = out_bytes + 5;
    if (gb == 1) {
        for (uint32_t k = 0; k < count; ++k) p0[k] = (uint8_t)out_gaps[k];
    } else if (gb == 2) {
        uint8_t *p1 = p0 + count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = out_gaps[k];
            p0[k] = (uint8_t)g;
            p1[k] = (uint8_t)(g >> 8);
        }
    } else if (gb == 3) {
        uint8_t *p1 = p0 + count;
        uint8_t *p2 = p1 + count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = out_gaps[k];
            p0[k] = (uint8_t)g;
            p1[k] = (uint8_t)(g >> 8);
            p2[k] = (uint8_t)(g >> 16);
        }
    } else {
        uint8_t *p1 = p0 + count;
        uint8_t *p2 = p1 + count;
        uint8_t *p3 = p2 + count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = out_gaps[k];
            p0[k] = (uint8_t)g;
            p1[k] = (uint8_t)(g >> 8);
            p2[k] = (uint8_t)(g >> 16);
            p3[k] = (uint8_t)(g >> 24);
        }
    }
    memcpy(p0 + (size_t)count * gb, out_vals, (size_t)count * sizeof(uint16_t));
    return 5 + (size_t)count * ((size_t)gb + 2);
}

size_t pack_gap_bp_1pass(
    const uint8_t *old_u8,
    const uint8_t *new_u8,
    size_t n,
    uint32_t *out_gaps,
    uint16_t *out_vals,
    uint8_t *out_bytes,
    uint32_t *out_count,
    uint8_t *out_gap_bytes
) {
    uint32_t count = 0;
    uint32_t prev = 0;
    uint32_t max_gap = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t o, nv;
        memcpy(&o, old_u8 + i * 2, 2);
        memcpy(&nv, new_u8 + i * 2, 2);
        if (nv != o) {
            uint32_t g = (count == 0) ? (uint32_t)i : ((uint32_t)i - prev);
            prev = (uint32_t)i;
            if (g > max_gap) max_gap = g;
            out_gaps[count] = g;
            out_vals[count] = nv;
            count++;
        }
    }
    *out_count = count;
    if (count == 0) {
        *out_gap_bytes = 0;
        return 0;
    }
    uint8_t gb = (max_gap < 256u) ? 1 : ((max_gap < 65536u) ? 2 : ((max_gap < (1u << 24)) ? 3 : 4));
    *out_gap_bytes = gb;
    return write_gap_bytes(out_bytes, count, gb, out_gaps, out_vals);
}

/* Single-pass BF16 diff + gap-byteplane emit + optional in-place update of changed lanes in old_u8.
 * Returns 0 on success, -1 on OOM, -2 on invalid arguments.
 * Output buffer pointer (*out_raw_ptr) aliases s->raw until the next call on the same scratch.
 */
int pack_gap_bp_fused(
    FusedScratch *s,
    uint8_t *old_u8,
    const uint8_t *new_base,
    size_t n_rows,
    size_t row_elems,
    ptrdiff_t new_row_stride_bytes,
    int update_old,
    const uint8_t **out_raw_ptr,
    size_t *out_raw_len,
    uint32_t *out_count,
    uint8_t *out_gap_bytes
) {
    if (!s || !out_raw_ptr || !out_raw_len || !out_count || !out_gap_bytes) return -2;
    *out_raw_ptr = NULL;
    *out_raw_len = 0;
    *out_count = 0;
    *out_gap_bytes = 0;
    if (n_rows == 0 || row_elems == 0) return 0;
    if (!old_u8 || !new_base) return -2;
    if (row_elems > (size_t)UINT32_MAX / n_rows) return -2;
    if (new_row_stride_bytes < 0 || (size_t)new_row_stride_bytes < row_elems * 2u) return -2;

    size_t total_elems = n_rows * row_elems;
    uint32_t count = 0;
    uint32_t prev = 0;
    uint32_t max_gap = 0;
    uint32_t base_idx = 0;

    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t *old_p = old_u8 + r * row_elems * 2u;
        const uint8_t *new_p = new_base + (size_t)r * (size_t)new_row_stride_bytes;
        size_t i = 0;

#if defined(__AVX512F__) && defined(__AVX512BW__)
        for (; i + 32u <= row_elems; i += 32u) {
            __m512i vo = _mm512_loadu_si512((const void *)(old_p + i * 2u));
            __m512i vn = _mm512_loadu_si512((const void *)(new_p + i * 2u));
            __mmask32 m = _mm512_cmpneq_epi16_mask(vo, vn);
            if (m == 0) continue;
            if (s->elem_cap - (size_t)count < 32u) {
                if (scratch_grow_elems(s, (size_t)count + 32u, total_elems) != 0) return -1;
            }
            if (update_old) {
                _mm512_mask_storeu_epi16((void *)(old_p + i * 2u), m, vn);
            }
            uint32_t *gp = s->gaps + count;
            uint16_t *vp = s->vals + count;
            uint32_t chunk_base = base_idx + (uint32_t)i;
            uint32_t local_cnt = 0;
            uint32_t mm = (uint32_t)m;
            do {
                unsigned bit = (unsigned)__builtin_ctz(mm);
                mm &= mm - 1u;
                uint32_t idx = chunk_base + bit;
                uint32_t g = (count + local_cnt == 0u) ? idx : (idx - prev);
                prev = idx;
                if (g > max_gap) max_gap = g;
                gp[local_cnt] = g;
                uint16_t nv;
                memcpy(&nv, new_p + (i + (size_t)bit) * 2u, 2u);
                vp[local_cnt] = nv;
                local_cnt++;
            } while (mm != 0u);
            count += local_cnt;
        }
#elif defined(__AVX2__)
        for (; i + 16u <= row_elems; i += 16u) {
            __m256i vo = _mm256_loadu_si256((const void *)(old_p + i * 2u));
            __m256i vn = _mm256_loadu_si256((const void *)(new_p + i * 2u));
            __m256i eq = _mm256_cmpeq_epi16(vo, vn);
            uint32_t neq = ~(uint32_t)_mm256_movemask_epi8(eq);
            if (neq == 0u) continue;
            if (s->elem_cap - (size_t)count < 16u) {
                if (scratch_grow_elems(s, (size_t)count + 16u, total_elems) != 0) return -1;
            }
            uint32_t m = (neq | (neq >> 1)) & 0x55555555u;
            uint32_t *gp = s->gaps + count;
            uint16_t *vp = s->vals + count;
            uint32_t chunk_base = base_idx + (uint32_t)i;
            uint32_t local_cnt = 0;
            do {
                unsigned bit = (unsigned)__builtin_ctz(m) >> 1;
                m &= m - 1u;
                uint32_t idx = chunk_base + bit;
                uint32_t g = (count + local_cnt == 0u) ? idx : (idx - prev);
                prev = idx;
                if (g > max_gap) max_gap = g;
                gp[local_cnt] = g;
                uint16_t nv;
                memcpy(&nv, new_p + (i + (size_t)bit) * 2u, 2u);
                vp[local_cnt] = nv;
                if (update_old) {
                    memcpy(old_p + (i + (size_t)bit) * 2u, &nv, 2u);
                }
                local_cnt++;
            } while (m != 0u);
            count += local_cnt;
        }
#else
        for (; i + 4u <= row_elems; i += 4u) {
            uint64_t o64, n64;
            memcpy(&o64, old_p + i * 2u, 8u);
            memcpy(&n64, new_p + i * 2u, 8u);
            if (o64 == n64) continue;
            if (s->elem_cap - (size_t)count < 4u) {
                if (scratch_grow_elems(s, (size_t)count + 4u, total_elems) != 0) return -1;
            }
            for (size_t k = 0; k < 4u; ++k) {
                uint16_t o, nv;
                memcpy(&o, old_p + (i + k) * 2u, 2u);
                memcpy(&nv, new_p + (i + k) * 2u, 2u);
                if (nv != o) {
                    uint32_t idx = base_idx + (uint32_t)(i + k);
                    uint32_t g = (count == 0u) ? idx : (idx - prev);
                    prev = idx;
                    if (g > max_gap) max_gap = g;
                    s->gaps[count] = g;
                    s->vals[count] = nv;
                    if (update_old) {
                        memcpy(old_p + (i + k) * 2u, &nv, 2u);
                    }
                    count++;
                }
            }
        }
#endif
        if (i < row_elems) {
            size_t rem = row_elems - i;
            if (s->elem_cap - (size_t)count < rem) {
                if (scratch_grow_elems(s, (size_t)count + rem, total_elems) != 0) return -1;
            }
            for (; i < row_elems; ++i) {
                uint16_t o, nv;
                memcpy(&o, old_p + i * 2u, 2u);
                memcpy(&nv, new_p + i * 2u, 2u);
                if (nv != o) {
                    uint32_t idx = base_idx + (uint32_t)i;
                    uint32_t g = (count == 0u) ? idx : (idx - prev);
                    prev = idx;
                    if (g > max_gap) max_gap = g;
                    s->gaps[count] = g;
                    s->vals[count] = nv;
                    if (update_old) {
                        memcpy(old_p + i * 2u, &nv, 2u);
                    }
                    count++;
                }
            }
        }
        base_idx += (uint32_t)row_elems;
    }

    *out_count = count;
    if (count == 0u) {
        return 0;
    }
    uint8_t gb = (max_gap < 256u) ? 1u : ((max_gap < 65536u) ? 2u : ((max_gap < (1u << 24)) ? 3u : 4u));
    size_t raw_len = 5u + (size_t)count * ((size_t)gb + 2u);
    if (scratch_grow_raw(s, raw_len) != 0) return -1;
    *out_gap_bytes = gb;
    *out_raw_len = write_gap_bytes(s->raw, count, gb, s->gaps, s->vals);
    *out_raw_ptr = s->raw;
    return 0;
}

int64_t apply_gap_bp(uint8_t *dst_u8, size_t nelems, const uint8_t *raw, size_t raw_len) {
    if (raw_len < 5) return -1;
    uint32_t count = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8) | ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24);
    uint8_t gb = raw[4];
    if (count == 0 || gb < 1 || gb > 4) return -2;
    size_t expected = 5 + (size_t)count * ((size_t)gb + 2);
    if (raw_len != expected) return -3;
    const uint8_t *p0 = raw + 5;
    const uint8_t *vp = p0 + (size_t)count * gb;
    uint64_t pos = 0;
    if (gb == 1) {
        pos = p0[0];
        if (pos >= nelems) return -4;
        memcpy(dst_u8 + pos * 2, vp, 2);
        uint32_t k = 1;
        for (; k + 4 <= count; k += 4) {
            uint32_t g0 = p0[k], g1 = p0[k + 1], g2 = p0[k + 2], g3 = p0[k + 3];
            if ((g0 == 0) | (g1 == 0) | (g2 == 0) | (g3 == 0)) return -5;
            uint64_t q0 = pos + g0;
            uint64_t q1 = q0 + g1;
            uint64_t q2 = q1 + g2;
            uint64_t q3 = q2 + g3;
            if (q3 >= nelems) return -4;
            memcpy(dst_u8 + q0 * 2, vp + (size_t)k * 2, 2);
            memcpy(dst_u8 + q1 * 2, vp + (size_t)(k + 1) * 2, 2);
            memcpy(dst_u8 + q2 * 2, vp + (size_t)(k + 2) * 2, 2);
            memcpy(dst_u8 + q3 * 2, vp + (size_t)(k + 3) * 2, 2);
            pos = q3;
        }
        for (; k < count; ++k) {
            uint32_t g = p0[k];
            if (g == 0) return -5;
            pos += g;
            if (pos >= nelems) return -4;
            memcpy(dst_u8 + pos * 2, vp + (size_t)k * 2, 2);
        }
    } else if (gb == 2) {
        const uint8_t *p1 = p0 + count;
        pos = (uint32_t)p0[0] | ((uint32_t)p1[0] << 8);
        if (pos >= nelems) return -4;
        memcpy(dst_u8 + pos * 2, vp, 2);
        uint32_t k = 1;
        for (; k + 4 <= count; k += 4) {
            uint32_t g0 = (uint32_t)p0[k] | ((uint32_t)p1[k] << 8);
            uint32_t g1 = (uint32_t)p0[k + 1] | ((uint32_t)p1[k + 1] << 8);
            uint32_t g2 = (uint32_t)p0[k + 2] | ((uint32_t)p1[k + 2] << 8);
            uint32_t g3 = (uint32_t)p0[k + 3] | ((uint32_t)p1[k + 3] << 8);
            if ((g0 == 0) | (g1 == 0) | (g2 == 0) | (g3 == 0)) return -5;
            uint64_t q0 = pos + g0;
            uint64_t q1 = q0 + g1;
            uint64_t q2 = q1 + g2;
            uint64_t q3 = q2 + g3;
            if (q3 >= nelems) return -4;
            memcpy(dst_u8 + q0 * 2, vp + (size_t)k * 2, 2);
            memcpy(dst_u8 + q1 * 2, vp + (size_t)(k + 1) * 2, 2);
            memcpy(dst_u8 + q2 * 2, vp + (size_t)(k + 2) * 2, 2);
            memcpy(dst_u8 + q3 * 2, vp + (size_t)(k + 3) * 2, 2);
            pos = q3;
        }
        for (; k < count; ++k) {
            uint32_t g = (uint32_t)p0[k] | ((uint32_t)p1[k] << 8);
            if (g == 0) return -5;
            pos += g;
            if (pos >= nelems) return -4;
            memcpy(dst_u8 + pos * 2, vp + (size_t)k * 2, 2);
        }
    } else {
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = 0;
            for (uint8_t b = 0; b < gb; ++b) g |= ((uint32_t)p0[(size_t)b * count + k] << (8 * b));
            if (k > 0 && g == 0) return -5;
            pos += g;
            if (pos >= nelems) return -4;
            memcpy(dst_u8 + pos * 2, vp + (size_t)k * 2, 2);
        }
    }
    return (int64_t)count;
}

int64_t apply_gap_bp_strided(
    uint8_t *dst_u8,
    size_t n_rows,
    size_t row_elems,
    size_t row_stride_bytes,
    const uint8_t *raw,
    size_t raw_len
) {
    if (n_rows == 0 || row_elems == 0) {
        if (raw_len < 5) return -1;
        uint32_t count = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8) | ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24);
        uint8_t gb = raw[4];
        if (count == 0 || gb < 1 || gb > 4) return -2;
        if (raw_len != 5 + (size_t)count * ((size_t)gb + 2)) return -3;
        return -4;
    }
    if (n_rows == 1 || row_stride_bytes == row_elems * 2) {
        return apply_gap_bp(dst_u8, n_rows * row_elems, raw, raw_len);
    }
    if (raw_len < 5) return -1;
    uint32_t count = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8) | ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24);
    uint8_t gb = raw[4];
    if (count == 0 || gb < 1 || gb > 4) return -2;
    size_t expected = 5 + (size_t)count * ((size_t)gb + 2);
    if (raw_len != expected) return -3;
    const uint8_t *p0 = raw + 5;
    const uint8_t *vp = p0 + (size_t)count * gb;
    uint64_t row = 0;
    size_t col = 0;
    uint8_t *row_ptr = dst_u8;
    size_t rem = row_elems;
    for (uint32_t k = 0; k < count; ++k) {
        uint32_t g;
        if (gb == 1) {
            g = p0[k];
        } else if (gb == 2) {
            g = (uint32_t)p0[k] | ((uint32_t)p0[count + k] << 8);
        } else if (gb == 3) {
            g = (uint32_t)p0[k] | ((uint32_t)p0[count + k] << 8) | ((uint32_t)p0[(size_t)2 * count + k] << 16);
        } else {
            g = (uint32_t)p0[k] | ((uint32_t)p0[count + k] << 8) | ((uint32_t)p0[(size_t)2 * count + k] << 16) | ((uint32_t)p0[(size_t)3 * count + k] << 24);
        }
        if (k > 0 && g == 0) return -5;
        uint64_t step = g;
        if (step < rem) {
            col += (size_t)step;
            rem -= (size_t)step;
        } else {
            step -= rem;
            row += 1 + step / row_elems;
            if (row >= n_rows) return -4;
            col = (size_t)(step % row_elems);
            rem = row_elems - col;
            row_ptr = dst_u8 + row * row_stride_bytes;
        }
        memcpy(row_ptr + col * 2, vp + (size_t)k * 2, 2);
    }
    return (int64_t)count;
}

int is_equal_bytes(const uint8_t *a, const uint8_t *b, size_t n) {
    return memcmp(a, b, n) == 0 ? 1 : 0;
}

uint32_t crc32c_u32(uint32_t init, const uint8_t *data, size_t len) {
    uint32_t crc = ~init;
    size_t i = 0;
#if defined(__x86_64__) && defined(__SSE4_2__)
    uint64_t crc64 = (uint64_t)crc;
    for (; i + 8u <= len; i += 8u) {
        uint64_t v;
        memcpy(&v, data + i, 8u);
        crc64 = __builtin_ia32_crc32di(crc64, v);
    }
    crc = (uint32_t)crc64;
    for (; i < len; ++i) {
        crc = __builtin_ia32_crc32qi(crc, data[i]);
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    for (; i + 8u <= len; i += 8u) {
        uint64_t v;
        memcpy(&v, data + i, 8u);
        crc = __crc32cd(crc, v);
    }
    for (; i < len; ++i) {
        crc = __crc32cb(crc, data[i]);
    }
#else
    for (; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
#endif
    return ~crc;
}
"""

_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: Any = None


def _load_library() -> ctypes.CDLL:
    # Cache across local ranks without loading code from a shared writable directory.
    base = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    directory = os.path.join(base, f"tpu_delta_gap_{os.geteuid()}")
    os.makedirs(directory, mode=0o700, exist_ok=True)
    info = os.lstat(directory)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError(f"Unsafe native codec cache directory: {directory}")
    digest = hashlib.sha256(_C_SRC.encode()).hexdigest()
    path = os.path.join(directory, f"{digest}.so")
    if not os.path.exists(path):
        with tempfile.TemporaryDirectory(dir=directory) as build:
            output = os.path.join(build, "codec.so")
            subprocess.run(
                ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-x", "c", "-", "-o", output],
                input=_C_SRC.encode(),
                check=True,
                capture_output=True,
            )
            os.replace(output, path)
    return ctypes.CDLL(path)


def _get_c_lib():
    global _LIB_LOADED, _LIB
    if os.environ.get("TPU_DELTA_DISABLE_C_CODEC", "0") == "1":
        return None
    if _LIB_LOADED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _LIB
        try:
            lib = _load_library()
            lib.pack_gap_bp_1pass.restype = ctypes.c_size_t
            lib.pack_gap_bp_1pass.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.fused_scratch_new.restype = ctypes.c_void_p
            lib.fused_scratch_new.argtypes = []
            lib.fused_scratch_free.restype = None
            lib.fused_scratch_free.argtypes = [ctypes.c_void_p]
            lib.pack_gap_bp_fused.restype = ctypes.c_int
            lib.pack_gap_bp_fused.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.apply_gap_bp.restype = ctypes.c_int64
            lib.apply_gap_bp.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            lib.apply_gap_bp_strided.restype = ctypes.c_int64
            lib.apply_gap_bp_strided.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.is_equal_bytes.restype = ctypes.c_int
            lib.is_equal_bytes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.crc32c_u32.restype = ctypes.c_uint32
            lib.crc32c_u32.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
            _LIB = lib
            logger.info("[tpu-delta] loaded C gap codec %s", lib._name)
        except (OSError, subprocess.CalledProcessError, AttributeError) as exc:
            logger.warning("[tpu-delta] C gap codec unavailable (%s); falling back to pure NumPy", exc)
            _LIB = None
        _LIB_LOADED = True
        return _LIB
